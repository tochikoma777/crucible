"""M2 GPTQ adapter and three-way compare tests (stdlib-only, no torch)."""

from __future__ import annotations

import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from backends.llmcompressor import LlmCompressorW4A16
from core.hashing import config_hash
from core.records import Metrics
from core.store import RunStore
from runners.pipeline import Pipeline
from tests.support import sample_context, sample_provenance, sample_record


class LlmCompressorAdapterTest(unittest.TestCase):
    def test_default_algorithm_keeps_m1_rtn_name(self) -> None:
        adapter = LlmCompressorW4A16()
        self.assertEqual(adapter.name, "llmcompressor-w4a16-rtn")
        self.assertEqual(adapter.algorithm, "rtn")

    def test_gptq_adapter_gets_distinct_name(self) -> None:
        adapter = LlmCompressorW4A16(algorithm="gptq")
        self.assertEqual(adapter.name, "llmcompressor-w4a16-gptq")

    def test_awq_adapter_gets_distinct_name(self) -> None:
        adapter = LlmCompressorW4A16(algorithm="awq")
        self.assertEqual(adapter.name, "llmcompressor-w4a16-awq")
        self.assertEqual(adapter.algorithm, "awq")

    def test_invalid_algorithm_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LlmCompressorW4A16(algorithm="unknown")

    def test_group_size_64_gets_distinct_name(self) -> None:
        self.assertEqual(
            LlmCompressorW4A16(algorithm="gptq", group_size=64).name,
            "llmcompressor-w4a16-gptq-g64",
        )

    def test_invalid_group_size_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LlmCompressorW4A16(algorithm="gptq", group_size=32)

    def test_describe_reports_algorithm_and_group_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctx = sample_context(Path(tmp))
            meta = LlmCompressorW4A16(algorithm="gptq").describe(ctx)
            self.assertEqual(meta.name, "llmcompressor-w4a16-gptq")
            self.assertEqual(meta.extra["algorithm"], "gptq")
            self.assertEqual(meta.extra["group_size"], 128)
            self.assertEqual(meta.extra["scheme"], "W4A16")

    def test_awq_describe_reports_asymmetric_scheme(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctx = sample_context(Path(tmp))
            meta = LlmCompressorW4A16(algorithm="awq").describe(ctx)
            self.assertEqual(meta.name, "llmcompressor-w4a16-awq")
            self.assertEqual(meta.extra["algorithm"], "awq")
            self.assertEqual(meta.extra["scheme"], "W4A16_ASYM")
            self.assertEqual(meta.extra["group_size"], 128)

    def test_awq_group_size_64_gets_distinct_name(self) -> None:
        self.assertEqual(
            LlmCompressorW4A16(algorithm="awq", group_size=64).name,
            "llmcompressor-w4a16-awq-g64",
        )

    def test_awq_and_gptq_have_distinct_config_hash(self) -> None:
        def digest(adapter_name: str) -> str:
            return config_hash(
                {
                    "name": "qwen2.5-3b-w4a16",
                    "scheme": {"bits": 4, "group_size": 128},
                },
                seed=7,
                model_id="Qwen/Qwen2.5-3B-Instruct",
                model_revision="commit",
                backend="llmcompressor",
                adapter_name=adapter_name,
                adapter_version="0.1.0",
            )

        self.assertNotEqual(
            digest("llmcompressor-w4a16-awq"),
            digest("llmcompressor-w4a16-gptq"),
        )

    def test_rtn_and_gptq_have_distinct_config_hash(self) -> None:
        recipe = {
            "name": "qwen2.5-3b-w4a16",
            "scheme": {"bits": 4, "group_size": 128, "algorithm": "gptq"},
        }
        rtn = config_hash(
            recipe,
            seed=7,
            model_id="Qwen/Qwen2.5-3B-Instruct",
            model_revision="commit",
            backend="llmcompressor",
            adapter_name="llmcompressor-w4a16-rtn",
            adapter_version="0.1.0",
        )
        gptq = config_hash(
            recipe,
            seed=7,
            model_id="Qwen/Qwen2.5-3B-Instruct",
            model_revision="commit",
            backend="llmcompressor",
            adapter_name="llmcompressor-w4a16-gptq",
            adapter_version="0.1.0",
        )
        self.assertNotEqual(rtn, gptq)


class QuantizeBudgetTest(unittest.TestCase):
    def test_default_budget_keeps_the_recipe_byte_identical(self) -> None:
        from ci.m2_methods import DEFAULT_MAX_MEMORY, _quantize_recipe

        args = Namespace(
            samples=64, seq_len=512, group_size=128,
            gpu_memory=DEFAULT_MAX_MEMORY["0"],
            cpu_memory=DEFAULT_MAX_MEMORY["cpu"],
        )
        self.assertNotIn("device_map", _quantize_recipe("n", "rtn", args, "digest"))

    def test_non_default_budget_enables_offload_in_quantize_and_resume(self) -> None:
        from ci.m2_methods import _quantize_recipe

        args = Namespace(samples=64, seq_len=512, group_size=128, gpu_memory="7GiB", cpu_memory="9GiB")
        recipe = _quantize_recipe("n", "rtn", args, "digest")
        self.assertEqual(recipe["device_map"], {"max_memory": {"0": "7GiB", "cpu": "9GiB"}})


class ThreeWayCompareTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = RunStore(":memory:")
        self.addCleanup(self.store.close)

    def _save_eval(self, run_id: str, ppl: float) -> None:
        record = sample_record(run_id=run_id)
        record.execution.stage = "evaluate"
        record.metrics = Metrics(quality={"ppl": ppl})
        self.store.save(record)

    def test_compare_two_candidates_against_fp16_baseline(self) -> None:
        self._save_eval("fp16-eval", 11.0)
        self._save_eval("rtn-eval", 15.0)
        self._save_eval("gptq-eval", 12.0)

        with tempfile.TemporaryDirectory() as tmp:
            ctx = sample_context(Path(tmp))
            pipeline = Pipeline(
                self.store, LlmCompressorW4A16(algorithm="gptq"), ctx
            )
            outcome = pipeline.compare(
                ["rtn-eval", "gptq-eval"], baseline_run_id="fp16-eval"
            )

        rows = {row["run_id"]: row for row in outcome.payload["rows"]}
        self.assertEqual(set(rows), {"fp16-eval", "rtn-eval", "gptq-eval"})
        # PPL is lower-is-better: recovery = baseline / candidate.
        self.assertAlmostEqual(rows["rtn-eval"]["recovery"]["ppl"], 11.0 / 15.0)
        self.assertAlmostEqual(rows["gptq-eval"]["recovery"]["ppl"], 11.0 / 12.0)
        self.assertEqual(rows["fp16-eval"]["recovery"], {})
        # GPTQ (0.9167) must land above RTN (0.7333), answering M1's 0.725.
        self.assertGreater(
            rows["gptq-eval"]["recovery"]["ppl"],
            rows["rtn-eval"]["recovery"]["ppl"],
        )

    def test_compare_matrix_includes_awq_row(self) -> None:
        from ci.m2_methods import METHODS, _compare, _method_key

        self.assertIn("awq", METHODS)
        self.assertEqual(_method_key("awq", 128), "awq")
        self.assertEqual(_method_key("awq", 64), "awq-g64")

        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            store = RunStore(workdir / "crucible.db")
            self.addCleanup(store.close)
            specs = (
                ("fp16-eval", "prebuilt-fp16", 11.0),
                ("rtn-eval", "llmcompressor-w4a16-rtn", 15.0),
                ("gptq-eval", "llmcompressor-w4a16-gptq", 12.0),
                ("awq-eval", "llmcompressor-w4a16-awq", 12.5),
            )
            for run_id, adapter_name, ppl in specs:
                record = sample_record(
                    run_id=run_id,
                    provenance=sample_provenance(adapter_name=adapter_name),
                    metrics=Metrics(quality={"ppl": ppl}),
                )
                record.execution.stage = "evaluate"
                store.save(record)
            (workdir / "m2_state.json").write_text(
                json.dumps(
                    {
                        "baseline_run_id": "fp16-eval",
                        "rtn_eval_run_id": "rtn-eval",
                        "gptq_eval_run_id": "gptq-eval",
                        "awq_eval_run_id": "awq-eval",
                    }
                ),
                encoding="utf-8",
            )
            with redirect_stdout(StringIO()):
                _compare(Namespace(ppl_windows=64, seq_len=512), workdir)
            matrix = json.loads((workdir / "m2_matrix.json").read_text(encoding="utf-8"))

        rows = {row["run_id"]: row for row in matrix["rows"]}
        self.assertEqual(matrix["awq_eval_run_id"], "awq-eval")
        self.assertEqual(rows["awq-eval"]["adapter_name"], "llmcompressor-w4a16-awq")
        self.assertAlmostEqual(rows["awq-eval"]["recovery_ppl"], 0.88)

    def test_compare_allows_awq_only_workdir(self) -> None:
        from ci.m2_methods import _compare

        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            store = RunStore(workdir / "crucible.db")
            self.addCleanup(store.close)
            for run_id, adapter_name, ppl in (
                ("fp16-eval", "prebuilt-fp16", 11.0),
                ("awq-eval", "llmcompressor-w4a16-awq", 12.0),
            ):
                record = sample_record(
                    run_id=run_id,
                    provenance=sample_provenance(adapter_name=adapter_name),
                    metrics=Metrics(quality={"ppl": ppl}),
                )
                record.execution.stage = "evaluate"
                store.save(record)
            (workdir / "m2_state.json").write_text(
                json.dumps(
                    {"baseline_run_id": "fp16-eval", "awq_eval_run_id": "awq-eval"}
                ),
                encoding="utf-8",
            )
            with redirect_stdout(StringIO()):
                _compare(Namespace(ppl_windows=64, seq_len=512), workdir)
            matrix = json.loads((workdir / "m2_matrix.json").read_text(encoding="utf-8"))

        self.assertEqual(
            [row["run_id"] for row in matrix["rows"]], ["fp16-eval", "awq-eval"]
        )
        self.assertEqual(matrix["rtn_eval_run_id"], None)
        self.assertEqual(matrix["gptq_eval_run_id"], None)


if __name__ == "__main__":
    unittest.main()
