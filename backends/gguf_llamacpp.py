"""L2 black-box adapter for a user-supplied GGUF file, executed by llama.cpp.

The artifact is referenced in place (never copied, never produced here): GGUF
quantization itself is out of scope by decision. Two llama.cpp entry points are
used, each for what it can actually do:

* the OpenAI-compatible ``llama-server`` HTTP interface — loadability check
  (validate) and the generation probe (TTFT / tok/s);
* the llama.cpp shared library through ``ctypes`` — see
  :mod:`eval.llamacpp_engine`. The server interface returns logprobs only for
  generated tokens, so the teacher-forced PPL protocol reads logits directly
  from the engine.
"""

from __future__ import annotations

import json
import os
import socket
import struct
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from core.errors import SchemaError
from core.hashing import sha256_file
from methods.base import ArtifactRef, MethodMeta, RunContext

GGUF_MAGIC = b"GGUF"

# enum llama_ftype, copied from llama.cpp v1.0.0 include/llama.h.
FTYPE_NAMES = {
    0: "f32",
    1: "f16",
    2: "q4_0",
    3: "q4_1",
    7: "q8_0",
    8: "q5_0",
    9: "q5_1",
    10: "q2_k",
    11: "q3_k_s",
    12: "q3_k_m",
    13: "q3_k_l",
    14: "q4_k_s",
    15: "q4_k_m",
    16: "q5_k_s",
    17: "q5_k_m",
    18: "q6_k",
    32: "bf16",
}

_SCALARS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 10: "<Q", 11: "<q", 12: "<d",
}


class GgufHeaderError(SchemaError):
    """The file is not a readable GGUF container."""


def _read(handle: Any, fmt: str) -> int:
    size = struct.calcsize(fmt)
    data = handle.read(size)
    if len(data) != size:
        raise GgufHeaderError("truncated GGUF header")
    return struct.unpack(fmt, data)[0]


def _read_string(handle: Any) -> str:
    length = _read(handle, "<Q")
    data = handle.read(length)
    if len(data) != length:
        raise GgufHeaderError("truncated GGUF string")
    return data.decode("utf-8", errors="replace")


def _read_value(handle: Any, value_type: int) -> Any:
    if value_type == 7:
        return bool(_read(handle, "<?"))
    if value_type == 8:
        return _read_string(handle)
    if value_type == 9:
        element_type = _read(handle, "<I")
        count = _read(handle, "<Q")
        return [_read_value(handle, element_type) for _ in range(count)]
    if value_type in _SCALARS:
        return _read(handle, _SCALARS[value_type])
    raise GgufHeaderError(f"unsupported GGUF value type {value_type}")


def read_gguf_header(path: str | Path) -> dict[str, Any]:
    """Parse the GGUF container header (magic, counts, metadata); never the tensors."""
    path = Path(path)
    with open(path, "rb") as handle:
        if handle.read(4) != GGUF_MAGIC:
            raise GgufHeaderError(f"not a GGUF file (bad magic): {path}")
        version = _read(handle, "<I")
        if version < 2 or version > 3:
            raise GgufHeaderError(f"unsupported GGUF version {version}")
        tensor_count = _read(handle, "<Q")
        kv_count = _read(handle, "<Q")
        metadata: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_string(handle)
            metadata[key] = _read_value(handle, _read(handle, "<I"))
    file_type = metadata.get("general.file_type")
    label = None
    if isinstance(file_type, int) and not isinstance(file_type, bool) and file_type in FTYPE_NAMES:
        label = FTYPE_NAMES[file_type]
    return {
        "version": version,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "architecture": metadata.get("general.architecture"),
        "file_type": file_type,
        "quant": label,
        "model_name": metadata.get("general.name"),
    }


def quant_label(path: str | Path) -> str:
    """Lower-case quantization label for the adapter name (e.g. ``q4_k_m``)."""
    header = read_gguf_header(path)
    if header["quant"] is None:
        raise GgufHeaderError(
            f"GGUF file_type {header['file_type']} is not a quantization this bench names"
        )
    return str(header["quant"])


def reference_gguf_file(path: str | Path, *, produced_by: str = "user") -> ArtifactRef:
    """Reference an existing GGUF file in place as a black-box artifact."""
    path = Path(path)
    if not path.is_file():
        raise SchemaError(f"GGUF file does not exist: {path}")
    ref = ArtifactRef(
        uri=path.resolve().as_uri(),
        format="gguf",
        sha256=sha256_file(path),
        size_bytes=path.stat().st_size,
        produced_by=produced_by,
        visibility="blackbox",
        kind="file",
    )
    ref.validate()
    return ref


class GgufLlamaCppAdapter:
    """Black-box method: the user supplies the GGUF; ``produce`` must never run.

    ``device="cpu"`` pins the run to the CPU backend and gets its own backend id,
    so CPU efficiency numbers never land in the same group as GPU ones.
    """

    visibility = "blackbox"
    backend = "gguf_llamacpp"
    version = "0.1.0"
    DEVICES = ("gpu", "cpu")

    def __init__(self, quant: str, *, device: str = "gpu") -> None:
        if not quant or not all(char.isalnum() or char == "_" for char in quant):
            raise SchemaError("quant label must be a plain token such as q4_k_m")
        if device not in self.DEVICES:
            raise SchemaError(f"device must be one of {self.DEVICES}")
        self.quant = quant
        self.device = device
        self.backend = "gguf_llamacpp" if device == "gpu" else "gguf_llamacpp_cpu"
        self.name = f"gguf-llamacpp-{quant}"

    def describe(self, ctx: RunContext) -> MethodMeta:
        return MethodMeta(
            name=self.name,
            visibility=self.visibility,
            backend=self.backend,
            version=self.version,
            description=f"User-supplied GGUF ({self.quant}) executed by llama.cpp.",
        )

    def produce(self, ctx: RunContext) -> ArtifactRef:
        raise AssertionError("blackbox adapters must not run produce()")


class LlamaCppServerError(RuntimeError):
    """llama-server could not be started, or it never answered."""


def library_path_env(lib_dir: str | Path) -> dict[str, str]:
    """Environment for the llama.cpp release layout: bin dir plus any cudart bundle."""
    lib_dir = Path(lib_dir)
    parts = [str(lib_dir)]
    parts.extend(str(path) for path in sorted(lib_dir.parent.glob("cudart-*")) if path.is_dir())
    existing = os.environ.get("LD_LIBRARY_PATH", "")
    if existing:
        parts.append(existing)
    return {**os.environ, "LD_LIBRARY_PATH": ":".join(parts)}


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class LlamaCppServer:
    """One ``llama-server`` process exposing the OpenAI-compatible HTTP interface."""

    def __init__(
        self,
        *,
        server_bin: str | Path,
        lib_dir: str | Path,
        n_gpu_layers: int,
        ctx_size: int = 1024,
        threads: int = 4,
        startup_timeout: float = 600.0,
    ) -> None:
        self.server_bin = str(server_bin)
        self.lib_dir = str(lib_dir)
        self.n_gpu_layers = n_gpu_layers
        self.ctx_size = ctx_size
        self.threads = threads
        self.startup_timeout = startup_timeout
        self.port = _free_port()
        self.gguf: str | None = None
        self.load_seconds: float | None = None
        self.build_info: str | None = None
        self._process: subprocess.Popen[bytes] | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def command(self, gguf: str | Path) -> list[str]:
        return [
            self.server_bin,
            "-m", str(gguf),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-c", str(self.ctx_size),
            "-t", str(self.threads),
            "--n-gpu-layers", str(self.n_gpu_layers),
        ] + ([] if self.n_gpu_layers else ["--device", "none"])

    def _request(self, path: str, *, payload: dict[str, Any] | None = None, timeout: float = 300.0) -> tuple[int, Any]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST" if data is not None else "GET",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.status, json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError, OSError) as exc:
            return 0, str(exc)

    def start(self, gguf: str | Path) -> dict[str, Any]:
        """Launch the server and block until it reports a loaded model."""
        if self._process is not None:
            return self.models()
        self.port = _free_port()
        self.gguf = str(gguf)
        self._process = subprocess.Popen(
            self.command(gguf),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env=library_path_env(self.lib_dir),
        )
        started = time.perf_counter()
        deadline = started + self.startup_timeout
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                code = self._process.returncode
                self.stop()
                raise LlamaCppServerError(f"llama-server exited with code {code} while loading {gguf}")
            status, _body = self._request("/health", timeout=5.0)
            if status == 200:
                self.load_seconds = round(time.perf_counter() - started, 3)
                props = self.props()
                self.build_info = str(props.get("build_info") or "unknown")
                return self.models()
            time.sleep(0.5)
        self.stop()
        raise LlamaCppServerError(f"llama-server not healthy after {self.startup_timeout}s loading {gguf}")

    def models(self) -> dict[str, Any]:
        status, body = self._request("/v1/models")
        if status != 200 or not isinstance(body, dict):
            raise LlamaCppServerError(f"/v1/models failed: status={status} body={body!r}")
        return body

    def props(self) -> dict[str, Any]:
        """Server properties: build info, model file type, context size."""
        status, body = self._request("/props")
        if status != 200 or not isinstance(body, dict):
            raise LlamaCppServerError(f"/props failed: status={status} body={body!r}")
        return body

    def complete(self, prompt: str, *, max_tokens: int = 16) -> dict[str, Any]:
        """Greedy completion on the OpenAI-compatible endpoint; returns the raw response."""
        status, body = self._request(
            "/v1/completions",
            payload={"prompt": prompt, "max_tokens": max_tokens, "temperature": 0},
        )
        if status != 200 or not isinstance(body, dict):
            raise LlamaCppServerError(f"/v1/completions failed: status={status} body={body!r}")
        return body

    def complete_stream(self, prompt: str, *, max_tokens: int = 16) -> dict[str, Any]:
        """Greedy streamed completion; decode timing measured at the client.

        Definitions match the HF generation probe: ``ttft`` is request start to
        the first text chunk, ``tpot`` is the remaining time over the other
        tokens. The server's own ``timings`` object is returned alongside.
        """
        payload = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        request = urllib.request.Request(
            self.base_url + "/v1/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        pieces: list[str] = []
        timings: dict[str, Any] | None = None
        first_at: float | None = None
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=900) as response:
            for raw in response:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[len("data:") :].strip()
                if body == "[DONE]":
                    break
                chunk = json.loads(body)
                text = (chunk.get("choices") or [{}])[0].get("text") or ""
                if text:
                    if first_at is None:
                        first_at = time.perf_counter()
                    pieces.append(text)
                if isinstance(chunk.get("timings"), dict):
                    timings = chunk["timings"]
        finished = time.perf_counter()
        if first_at is None:
            raise LlamaCppServerError("streamed completion produced no text")
        generated = len(pieces)
        return {
            "ttft_seconds": round(first_at - started, 6),
            "tpot_seconds": round((finished - first_at) / max(generated - 1, 1), 6),
            "tokens_per_second": round(generated / (finished - started), 3),
            "generated_tokens": generated,
            "generated_text": "".join(pieces),
            "server_timings": timings,
        }

    def stop(self) -> None:
        process, self._process = self._process, None
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=30)


class GgufBackendValidator:
    """Target-backend loadability: GGUF header plus a real ``llama-server`` load."""

    def __init__(self, server: LlamaCppServer) -> None:
        self.server = server
        self.last_report: dict[str, Any] = {}

    def __call__(self, artifact: ArtifactRef, ctx: RunContext) -> dict[str, bool]:
        header = read_gguf_header(artifact.path)
        self.server.start(artifact.path)
        self.last_report = {
            "gguf_header": header,
            "backend_load_seconds": self.server.load_seconds,
            "build_info": self.server.build_info,
        }
        return {"gguf_header": True, "backend_loadable": True}
