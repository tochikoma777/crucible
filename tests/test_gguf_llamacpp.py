"""GGUF black-box intake: container header, adapter, validator hook, server client, evaluator."""

from __future__ import annotations

import contextlib
import json
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from backends.gguf_llamacpp import (
    FTYPE_NAMES,
    GgufBackendValidator,
    GgufLlamaCppAdapter,
    LlamaCppServer,
    LlamaCppServerError,
    library_path_env,
    quant_label,
    read_gguf_header,
    reference_gguf_file,
)
from ci.m5_gguf import import_baseline, protocol_mismatches
from core.errors import SchemaError
from core.records import Metrics
from core.store import RunStore
from eval.gguf_eval import GgufPerplexityEvaluator
from eval import llamacpp_engine
from methods.base import ArtifactRef, MethodAdapter
from runners.pipeline import Pipeline, StageError, build_context
from tests.support import sample_context, sample_provenance, sample_record


def _string(text: str) -> bytes:
    data = text.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _kv(key: str, type_code: int, value: bytes) -> bytes:
    return _string(key) + struct.pack("<I", type_code) + value


def gguf_bytes(*, magic: bytes = b"GGUF", file_type: int = 15, trailing: int = 16) -> bytes:
    """A minimal GGUF container: header, a few metadata keys, then tensor bytes."""
    out = bytearray(magic)
    out += struct.pack("<I", 3)  # version
    out += struct.pack("<Q", 2)  # tensor_count
    out += struct.pack("<Q", 4)  # kv_count
    out += _kv("general.architecture", 8, _string("qwen2"))
    out += _kv("general.file_type", 4, struct.pack("<I", file_type))
    out += _kv("qwen2.block_count_array", 9, struct.pack("<IQ", 5, 2) + struct.pack("<ii", 3, 4))
    out += _kv("split.flag", 7, struct.pack("<?", True))
    out += bytes(trailing)
    return bytes(out)


FAKE_SERVER = r'''
import json, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
port = int(sys.argv[sys.argv.index("--port") + 1])
class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        routes = {
            "/health": ({"status": "ok"}, 200),
            "/v1/models": ({"object": "list", "data": [{"id": "fake.gguf", "meta": {"n_vocab": 4}}]}, 200),
            "/props": ({"build_info": "b000-fake", "model_ftype": "Q4_K - Medium"}, 200),
        }
        body, code = routes.get(self.path, ({"error": "not found"}, 404))
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        json.loads(self.rfile.read(length) or b"{}")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for piece in [" Par", "is", "!"]:
            chunk = json.dumps({"choices": [{"text": piece}]}).encode()
            self.wfile.write(b"data: " + chunk + b"\n\n")
            self.wfile.flush()
            time.sleep(0.02)
        last = json.dumps({"choices": [], "timings": {"cache_n": 0, "prompt_n": 5}}).encode()
        self.wfile.write(b"data: " + last + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
HTTPServer(("127.0.0.1", port), H).serve_forever()
'''


class FakeServer(LlamaCppServer):
    """LlamaCppServer driving any command instead of llama-server."""

    def __init__(self, command_builder) -> None:
        super().__init__(server_bin="unused", lib_dir=".", n_gpu_layers=0)
        self._command_builder = command_builder

    def command(self, gguf):
        return self._command_builder(str(self.port))


def fake_server_script(tmp: Path) -> Path:
    script = tmp / "fake_llama_server.py"
    script.write_text(FAKE_SERVER, encoding="utf-8")
    return script


class GgufHeaderTest(unittest.TestCase):
    def test_parses_real_shape_of_the_container_header(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.gguf"
            path.write_bytes(gguf_bytes())
            header = read_gguf_header(path)
        self.assertEqual(header["version"], 3)
        self.assertEqual(header["tensor_count"], 2)
        self.assertEqual(header["kv_count"], 4)
        self.assertEqual(header["architecture"], "qwen2")
        self.assertEqual(header["file_type"], 15)
        self.assertEqual(header["quant"], "q4_k_m")

    def test_every_named_file_type_round_trips_to_its_label(self) -> None:
        for file_type, label in FTYPE_NAMES.items():
            with self.subTest(file_type=file_type), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "m.gguf"
                path.write_bytes(gguf_bytes(file_type=file_type))
                self.assertEqual(quant_label(path), label)

    def test_rejects_bad_magic_version_and_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.gguf"
            path.write_bytes(gguf_bytes(magic=b"GGMF"))
            with self.assertRaisesRegex(SchemaError, "bad magic"):
                read_gguf_header(path)
            path.write_bytes(gguf_bytes()[:12])
            with self.assertRaisesRegex(SchemaError, "truncated"):
                read_gguf_header(path)
            broken = bytearray(gguf_bytes())
            struct.pack_into("<I", broken, 4, 99)
            path.write_bytes(bytes(broken))
            with self.assertRaisesRegex(SchemaError, "unsupported GGUF version"):
                read_gguf_header(path)

    def test_unnamed_file_type_has_no_quant_label(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.gguf"
            path.write_bytes(gguf_bytes(file_type=999))
            self.assertIsNone(read_gguf_header(path)["quant"])
            with self.assertRaisesRegex(SchemaError, "not a quantization"):
                quant_label(path)


class GgufAdapterTest(unittest.TestCase):
    def test_adapter_satisfies_the_contract_and_never_produces(self) -> None:
        adapter = GgufLlamaCppAdapter("q4_k_m")
        self.assertIsInstance(adapter, MethodAdapter)
        with tempfile.TemporaryDirectory() as tmp:
            meta = adapter.describe(sample_context(Path(tmp)))
        meta.validate()
        self.assertEqual((meta.name, meta.visibility, meta.backend), ("gguf-llamacpp-q4_k_m", "blackbox", "gguf_llamacpp"))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(AssertionError):
                adapter.produce(sample_context(Path(tmp)))

    def test_cpu_runs_get_their_own_backend_id(self) -> None:
        self.assertEqual(GgufLlamaCppAdapter("q8_0", device="cpu").backend, "gguf_llamacpp_cpu")
        self.assertEqual(GgufLlamaCppAdapter("q8_0", device="gpu").backend, "gguf_llamacpp")
        self.assertEqual(GgufLlamaCppAdapter("q8_0", device="cpu").name, "gguf-llamacpp-q8_0")

    def test_rejects_bad_quant_or_device(self) -> None:
        for quant in ("", "q4/k", "a b"):
            with self.subTest(quant=quant), self.assertRaises(SchemaError):
                GgufLlamaCppAdapter(quant)
        with self.assertRaises(SchemaError):
            GgufLlamaCppAdapter("q4_k_m", device="tpu")

    def test_quantize_stage_refuses_a_blackbox_gguf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = RunStore(Path(tmp) / "crucible.db")
            self.addCleanup(store.close)
            pipeline = Pipeline(
                store,
                GgufLlamaCppAdapter("q4_k_m"),
                build_context(
                    workdir=tmp,
                    recipe={"name": "gguf-llamacpp-q4_k_m"},
                    seed=0,
                    model_id="org/repo-GGUF",
                    model_revision="commit-abc123",
                    backend="gguf_llamacpp",
                ),
            )
            with self.assertRaises(StageError):
                pipeline.quantize()
            self.assertEqual(store.count(), 0)

    def test_reference_gguf_file_is_in_place_and_passes_generic_validate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.gguf"
            path.write_bytes(gguf_bytes())
            ref = reference_gguf_file(path, produced_by="org/repo-GGUF@abc")
            self.assertEqual((ref.format, ref.kind, ref.visibility), ("gguf", "file", "blackbox"))
            self.assertEqual(ref.path, path.resolve())
            self.assertEqual(ref.size_bytes, len(gguf_bytes()))
            self.assertFalse(path.with_name(f"{ref.sha256}.gguf").exists())  # never copied
            (Path(tmp) / "db").mkdir()
            store = RunStore(Path(tmp) / "db" / "crucible.db")
            self.addCleanup(store.close)
            ctx = sample_context(Path(tmp) / "wd")
            outcome = Pipeline(store, GgufLlamaCppAdapter("q4_k_m"), ctx).validate(ref)
            self.assertEqual(
                sorted(outcome.record.metrics.diagnostic["validate"]),
                ["format_supported", "readable", "sha256_match", "size_match"],
            )
            with self.assertRaises(SchemaError):
                reference_gguf_file(Path(tmp) / "missing.gguf")


class ValidatorHookTest(unittest.TestCase):
    def _pipeline(self, tmp: Path, validator) -> tuple[Pipeline, ArtifactRef]:
        path = tmp / "m.gguf"
        path.write_bytes(gguf_bytes())
        ref = reference_gguf_file(path)
        store = RunStore(tmp / "db.sqlite")
        self.addCleanup(store.close)
        pipeline = Pipeline(
            store,
            GgufLlamaCppAdapter("q4_k_m"),
            sample_context(tmp / "wd"),
            validator=validator,
        )
        return pipeline, ref

    def test_backend_checks_merge_into_the_validate_record(self) -> None:
        seen: list[str] = []

        def validator(artifact: ArtifactRef, ctx) -> dict[str, bool]:
            seen.append(artifact.uri)
            return {"gguf_header": True, "backend_loadable": True}

        with tempfile.TemporaryDirectory() as tmp:
            pipeline, ref = self._pipeline(Path(tmp), validator)
            outcome = pipeline.validate(ref)
        self.assertEqual(seen, [ref.uri])
        self.assertEqual(
            outcome.record.metrics.diagnostic["validate"],
            {
                "format_supported": True,
                "readable": True,
                "sha256_match": True,
                "size_match": True,
                "gguf_header": True,
                "backend_loadable": True,
            },
        )

    def test_refusing_backend_is_a_failed_record_not_a_crash(self) -> None:
        def validator(artifact, ctx):
            raise RuntimeError("llama-server exited with code 1")

        with tempfile.TemporaryDirectory() as tmp:
            pipeline, ref = self._pipeline(Path(tmp), validator)
            with self.assertRaisesRegex(Exception, "backend_loadable"):
                pipeline.validate(ref)
            failed = pipeline.store.list_runs(stage="validate", status="failed")
            self.assertEqual(len(failed), 1)
            checks = failed[0].metrics.diagnostic["validate"]
            self.assertFalse(checks["backend_loadable"])
            self.assertTrue(checks["sha256_match"])
            self.assertEqual(
                failed[0].metrics.diagnostic["validate_error"],
                {"type": "RuntimeError", "message": "llama-server exited with code 1"},
            )

    def test_backend_is_not_consulted_for_an_unreadable_artifact(self) -> None:
        calls: list[int] = []

        def validator(artifact, ctx):
            calls.append(1)
            return {"backend_loadable": True}

        with tempfile.TemporaryDirectory() as tmp:
            pipeline, ref = self._pipeline(Path(tmp), validator)
            ref.path.write_bytes(gguf_bytes(file_type=7))  # digest no longer matches
            with self.assertRaises(Exception):
                pipeline.validate(ref)
        self.assertEqual(calls, [])

    def test_gguf_backend_validator_reports_header_and_build(self) -> None:
        class StubServer:
            load_seconds = 1.25
            build_info = "b12359-abc"
            gguf = None

            def start(self, gguf):
                self.gguf = gguf
                return {}

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.gguf"
            path.write_bytes(gguf_bytes())
            ref = reference_gguf_file(path)
            stub = StubServer()
            report = GgufBackendValidator(stub)  # type: ignore[arg-type]
            checks = report(ref, sample_context(Path(tmp)))
        self.assertEqual(checks, {"gguf_header": True, "backend_loadable": True})
        self.assertEqual(stub.gguf, path.resolve())
        self.assertEqual(report.last_report["build_info"], "b12359-abc")
        self.assertEqual(report.last_report["gguf_header"]["quant"], "q4_k_m")


class LlamaCppServerTest(unittest.TestCase):
    def test_command_pins_host_port_and_cpu_devices(self) -> None:
        server = LlamaCppServer(server_bin="/bin/llama-server", lib_dir="/libs", n_gpu_layers=0, ctx_size=512, threads=3)
        command = server.command("/models/a.gguf")
        self.assertEqual(command[:2], ["/bin/llama-server", "-m"])
        self.assertEqual(command[command.index("--host") + 1], "127.0.0.1")
        self.assertEqual(command[command.index("--n-gpu-layers") + 1], "0")
        self.assertEqual(command[command.index("--device") + 1], "none")
        gpu = LlamaCppServer(server_bin="/bin/llama-server", lib_dir="/libs", n_gpu_layers=99)
        self.assertNotIn("--device", gpu.command("/models/a.gguf"))
        self.assertEqual(gpu.command("/models/a.gguf")[gpu.command("/models/a.gguf").index("--n-gpu-layers") + 1], "99")

    def test_library_path_puts_the_release_dirs_first(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "llama-b1").mkdir()
            (base / "cudart-llama-b1").mkdir()
            env = library_path_env(base / "llama-b1")
        self.assertEqual(env["LD_LIBRARY_PATH"].split(":")[:2], [str(base / "llama-b1"), str(base / "cudart-llama-b1")])

    def test_start_waits_for_health_and_reads_build_info(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            server = FakeServer(lambda port: [sys.executable, str(fake_server_script(Path(tmp))), "--port", port])
            server.startup_timeout = 30
            try:
                models = server.start("/models/a.gguf")
                self.assertEqual(models["data"][0]["id"], "fake.gguf")
                self.assertEqual(server.build_info, "b000-fake")
                self.assertIsNotNone(server.load_seconds)
                self.assertEqual(server.start("/models/a.gguf"), models)  # idempotent
            finally:
                server.stop()
            time.sleep(0.2)
            self.assertIsNone(server._process)

    def test_early_exit_is_reported_with_the_exit_code(self) -> None:
        server = FakeServer(
            lambda port: [sys.executable, "-c", "import sys; sys.stderr.write('boom'); sys.exit(3)"]
        )
        server.startup_timeout = 30
        with self.assertRaisesRegex(LlamaCppServerError, "code 3"):
            server.start("/models/a.gguf")
        self.assertIsNone(server._process)

    def test_unreachable_server_comes_back_as_status_zero(self) -> None:
        server = LlamaCppServer(server_bin="unused", lib_dir=".", n_gpu_layers=0)
        status, body = server._request("/v1/models", timeout=5)
        self.assertEqual(status, 0)
        self.assertIsInstance(body, str)

    def test_complete_stream_measures_decode_at_the_client(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            server = FakeServer(lambda port: [sys.executable, str(fake_server_script(Path(tmp))), "--port", port])
            server.startup_timeout = 30
            try:
                server.start("/models/a.gguf")
                probe = server.complete_stream("The capital of France is", max_tokens=16)
            finally:
                server.stop()
        self.assertEqual(probe["generated_text"], " Paris!")
        self.assertEqual(probe["generated_tokens"], 3)
        self.assertGreaterEqual(probe["ttft_seconds"], 0)
        self.assertGreater(probe["tokens_per_second"], 0)
        self.assertEqual(probe["server_timings"], {"cache_n": 0, "prompt_n": 5})


SCORED = {
    "quality": {"ppl": 12.5, "ppl_tokens": 512, "ppl_windows": 1},
    "efficiency": {"load_seconds": 1.0, "ppl_seconds": 2.0, "peak_rss_bytes": 3000},
    "diagnostic": {"eval": {"device": "cpu"}},
}


class GgufEvaluatorTest(unittest.TestCase):
    class StubEvaluator(GgufPerplexityEvaluator):
        def __init__(self, server, **kwargs):
            super().__init__(tokenizer_path="/tok", lib_dir="/libs", **kwargs)
            self.server = server

        def _score(self, artifact):
            return json.loads(json.dumps(SCORED))

    def test_generation_probe_rides_on_the_validate_stage_server(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            server = FakeServer(lambda port: [sys.executable, str(fake_server_script(Path(tmp))), "--port", port])
            server.startup_timeout = 30
            try:
                server.start("/models/a.gguf")  # what the validate stage leaves behind
                evaluator = self.StubEvaluator(server)
                metrics = evaluator.evaluate(ArtifactRef("file:///x/a.gguf", "gguf", "a" * 64, 1, "user", "blackbox"), None)
            finally:
                server.stop()
        self.assertEqual(metrics.quality, SCORED["quality"])
        self.assertEqual(metrics.efficiency["generated_text"], " Paris!")
        self.assertEqual(metrics.efficiency["generated_tokens"], 3)
        self.assertGreaterEqual(metrics.efficiency["ttft_seconds"], 0)
        self.assertIn("probe_seconds", metrics.efficiency)
        self.assertNotIn("server_timings", metrics.efficiency)
        self.assertEqual(evaluator.build, "b000-fake")
        probe = metrics.diagnostic["generation_probe"]
        self.assertEqual(probe["prompt_cache_hit_tokens"], 0)
        self.assertEqual(probe["server_timings"]["prompt_n"], 5)

    def test_failed_probe_is_recorded_and_ppl_is_kept(self) -> None:
        class Broken:
            build_info = None

            def complete_stream(self, prompt, max_tokens):
                raise LlamaCppServerError("connection refused")

        metrics = self.StubEvaluator(Broken()).evaluate(
            ArtifactRef("file:///x/a.gguf", "gguf", "a" * 64, 1, "user", "blackbox"), None
        )
        self.assertEqual(metrics.quality["ppl"], 12.5)
        self.assertNotIn("ttft_seconds", metrics.efficiency)
        self.assertEqual(metrics.diagnostic["generation_error"]["type"], "LlamaCppServerError")

    def test_without_a_server_only_ppl_is_reported(self) -> None:
        metrics = self.StubEvaluator(None).evaluate(
            ArtifactRef("file:///x/a.gguf", "gguf", "a" * 64, 1, "user", "blackbox"), None
        )
        self.assertEqual(sorted(metrics.efficiency), ["load_seconds", "peak_rss_bytes", "ppl_seconds"])

    def test_worker_command_carries_the_protocol_and_library_env(self) -> None:
        captured: dict[str, object] = {}

        def fake_run(command, **kwargs):
            captured["command"] = command
            captured["env"] = kwargs["env"]
            return subprocess.CompletedProcess(command, 0, stdout=llamacpp_marker(), stderr="")

        evaluator = GgufPerplexityEvaluator(tokenizer_path="/tok", lib_dir="/libs", n_gpu_layers=7, threads=3)
        real_run = subprocess.run
        subprocess.run = fake_run  # type: ignore[assignment]
        try:
            with contextlib.redirect_stdout(None):
                scored = evaluator._score(ArtifactRef("file:///x/a.gguf", "gguf", "a" * 64, 1, "user", "blackbox"))
        finally:
            subprocess.run = real_run  # type: ignore[assignment]
        command = captured["command"]
        assert isinstance(command, list)
        self.assertEqual(command[:3], [sys.executable, "-m", "eval.gguf_worker"])
        self.assertEqual(command[command.index("--n-gpu-layers") + 1], "7")
        self.assertEqual(command[command.index("--max-windows") + 1], "64")
        env = captured["env"]
        assert isinstance(env, dict)
        self.assertTrue(env["LD_LIBRARY_PATH"].startswith("/libs"))
        self.assertEqual(scored["quality"], {"ppl": 1.5, "ppl_tokens": 512, "ppl_windows": 1})

    def test_worker_failure_raises_with_stderr_tail(self) -> None:
        def fake_run(command, **kwargs):
            return subprocess.CompletedProcess(command, 2, stdout="", stderr="line\nllama_decode returned -1")

        evaluator = GgufPerplexityEvaluator(tokenizer_path="/tok", lib_dir="/libs")
        real_run = subprocess.run
        subprocess.run = fake_run  # type: ignore[assignment]
        try:
            with self.assertRaisesRegex(RuntimeError, "llama_decode returned -1"):
                evaluator._score(ArtifactRef("file:///x/a.gguf", "gguf", "a" * 64, 1, "user", "blackbox"))
        finally:
            subprocess.run = real_run  # type: ignore[assignment]


def llamacpp_marker() -> str:
    return "@@METRICS@@" + json.dumps(
        {
            "quality": {"ppl": 1.5, "ppl_tokens": 512, "ppl_windows": 1},
            "efficiency": {"load_seconds": 1.0, "ppl_seconds": 2.0, "peak_rss_bytes": 3000},
            "diagnostic": {"eval": {"device": "cpu"}},
        }
    )


class EngineLayoutTest(unittest.TestCase):
    def test_pinned_abi_sizes(self) -> None:
        self.assertEqual(llamacpp_engine.ctypes.sizeof(llamacpp_engine._Batch), 56)
        self.assertGreaterEqual(llamacpp_engine.ctypes.sizeof(llamacpp_engine._Params), 176)

    def test_window_nll_matches_hand_computed_softmax(self) -> None:
        try:
            import numpy as np
        except ImportError:  # pragma: no cover - stdlib-only environments
            self.skipTest("numpy not installed")
        logits = np.array([[[0.0, 0.0], [100.0, 0.0], [0.0, 100.0]]], dtype=np.float32)
        with self.assertRaisesRegex(Exception, "logits rows"):
            llamacpp_engine.window_nll(logits[0][:1], [1, 0], rows_per_chunk=2)
        nll = llamacpp_engine.window_nll(logits[0], [1, 0, 1], rows_per_chunk=2)
        # row 0: ln(2); row 1: label 0 is the argmax -> ~0; row 2: label 1 is the argmax -> ~0
        self.assertAlmostEqual(nll, 0.6931472, places=5)

    def test_poke_writes_at_the_pinned_offset(self) -> None:
        params = llamacpp_engine._Params()
        llamacpp_engine._poke(params, *llamacpp_engine._MODEL_FIELDS["n_gpu_layers"], -1)
        self.assertEqual(bytes(params.raw[16:20]), b"\xff\xff\xff\xff")
        llamacpp_engine._poke(params, *llamacpp_engine._CONTEXT_FIELDS["n_ctx"], 528)
        self.assertEqual(bytes(params.raw[:4]), (528).to_bytes(4, "little"))

    def test_missing_library_is_a_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(llamacpp_engine.LlamaCppEngineError, "libllama.so not found"):
                llamacpp_engine.load_library(tmp)


class BaselineImportTest(unittest.TestCase):
    def _store(self, tmp: Path, **overrides) -> tuple[RunStore, str]:
        store = RunStore(tmp / "src.db")
        self.addCleanup(store.close)
        record = sample_record(
            run_id="base-eval",
            provenance=sample_provenance(adapter_name="prebuilt-fp16", model_id="org/base"),
            metrics=Metrics(
                quality={"ppl": 11.0},
                diagnostic={"eval": {"dataset": "d", "config": "c", "revision": "r", "split": "test", "seq_len": 512, "max_windows": 64}},
            ),
        )
        record.execution.stage = "evaluate"
        for key, value in overrides.items():
            setattr(record.execution, key, value)
        store.save(record)
        return store, "base-eval"

    def test_baseline_is_copied_with_the_same_run_id_and_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source, run_id = self._store(Path(tmp))
            target = RunStore(Path(tmp) / "tgt.db")
            self.addCleanup(target.close)
            imported = import_baseline(target, db_path=Path(tmp) / "src.db", run_id=run_id, base_model_id="org/base")
            again = import_baseline(target, db_path=Path(tmp) / "src.db", run_id=run_id, base_model_id="org/base")
        self.assertEqual(target.count(), 1)
        self.assertEqual(imported.to_json(), source.get(run_id).to_json())
        self.assertEqual(again.run_id, run_id)

    def test_mismatched_base_model_or_bad_stage_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._store(Path(tmp))
            target = RunStore(Path(tmp) / "tgt.db")
            self.addCleanup(target.close)
            with self.assertRaises(SystemExit):
                import_baseline(target, db_path=Path(tmp) / "tgt.db", run_id="base-eval", base_model_id="org/base")
            with self.assertRaises(SystemExit):
                import_baseline(target, db_path=Path(tmp) / "src.db", run_id="base-eval", base_model_id="org/other")
            self.assertEqual(target.count(), 0)

    def test_protocol_mismatches_lists_only_differences(self) -> None:
        evaluator = GgufPerplexityEvaluator(tokenizer_path="/tok", lib_dir="/libs")
        with tempfile.TemporaryDirectory() as tmp:
            source, run_id = self._store(Path(tmp))
            baseline = source.get(run_id)
            self.assertEqual(
                protocol_mismatches(baseline, evaluator),
                ["dataset", "config", "revision"],
            )
            other = GgufPerplexityEvaluator(tokenizer_path="/tok", lib_dir="/libs", dataset="d", config="c", revision="r")
            self.assertEqual(protocol_mismatches(baseline, other), [])


if __name__ == "__main__":
    unittest.main()
