"""Scoring through the llama.cpp engine itself (``ctypes``, pinned to one build).

The OpenAI-compatible server cannot return prompt logprobs, so the PPL
protocol reads logits straight from the shared library. Nothing here
quantizes: the GGUF is loaded as-is and evaluated.

ABI pin: llama.cpp v1.0.0 (nightly ``b12359``), ``include/llama.h``. Only the
leading scalar fields of two parameter structs are written, at byte offsets
taken from that header. The rest of each struct comes from llama.cpp's own
``*_default_params()``, so function pointers and tail fields are never guessed.
Bump the pin and re-verify the offsets before using another build.
"""

from __future__ import annotations

import ctypes
import math
import struct
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from core.errors import CrucibleError

# Byte offsets in v1.0.0. struct llama_model_params:
#   devices(8) tensor_buft_overrides(8) n_gpu_layers(4) ...
# devices: NULL means "every registered device"; a NULL-terminated array of
# ggml_backend_dev_t restricts the model to those devices.
# struct llama_context_params: nine uint32/int32 fields, the first ten of which
# are listed here.
_MODEL_FIELDS = {"devices": (0, "<Q"), "n_gpu_layers": (16, "<i")}
_CONTEXT_FIELDS = {
    "n_ctx": (0, "<I"),
    "n_batch": (4, "<I"),
    "n_ubatch": (8, "<I"),
    "n_seq_max": (12, "<I"),
    "n_outputs_max": (20, "<I"),
    "n_threads": (28, "<i"),
    "n_threads_batch": (32, "<i"),
}
# sizeof(): llama_model_params = 80, llama_context_params = 176 in v1.0.0.
_PARAMS_CAPACITY = 512


class LlamaCppEngineError(CrucibleError):
    """The llama.cpp library is missing, incompatible, or refused a call."""


class _Params(ctypes.Structure):
    # A struct this large is passed by hidden pointer on x86-64, so the callee
    # reads and writes only its own sizeof bytes; the buffer must simply be big
    # enough. Values come from the library's own default-params functions.
    _fields_ = [("raw", ctypes.c_uint8 * _PARAMS_CAPACITY)]


class _Batch(ctypes.Structure):
    # struct llama_batch: int32 n_tokens (+4 pad) then six pointers = 56 bytes.
    _fields_ = [
        ("n_tokens", ctypes.c_int32),
        ("token", ctypes.POINTER(ctypes.c_int32)),
        ("embd", ctypes.c_void_p),
        ("pos", ctypes.POINTER(ctypes.c_int32)),
        ("n_seq_id", ctypes.POINTER(ctypes.c_int32)),
        ("seq_id", ctypes.POINTER(ctypes.POINTER(ctypes.c_int32))),
        ("logits", ctypes.POINTER(ctypes.c_int8)),
    ]


def _poke(params: _Params, offset: int, fmt: str, value: int) -> None:
    struct.pack_into(fmt, params.raw, offset, value)


class _Runtime:
    """The three llama.cpp shared libraries of one release build."""

    def __init__(self, base: ctypes.CDLL, ggml: ctypes.CDLL, llama: ctypes.CDLL) -> None:
        self.base = base
        self.ggml = ggml
        self.llama = llama


def load_library(lib_dir: str | Path) -> _Runtime:
    """Open the llama.cpp release build and register its compute backends.

    Since v1.0.0 the llama library does not load backends itself; without
    ``ggml_backend_load_all_from_path`` a model load fails with
    ``no backends are loaded``. Everything is opened RTLD_GLOBAL so the
    dynamically loaded backend libraries can resolve ggml symbols.
    """
    lib_dir = Path(lib_dir)
    if not lib_dir.is_dir():
        raise LlamaCppEngineError(f"llama.cpp lib directory does not exist: {lib_dir}")
    libraries: dict[str, ctypes.CDLL] = {}
    for name in ("libggml-base.so.1", "libggml.so.1", "libllama.so"):
        candidate = lib_dir / name
        if candidate.exists():
            libraries[name] = ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
    if "libllama.so" not in libraries:
        raise LlamaCppEngineError(f"libllama.so not found in {lib_dir}")
    runtime = _Runtime(
        libraries["libggml-base.so.1"], libraries["libggml.so.1"], libraries["libllama.so"]
    )
    runtime.ggml.ggml_backend_load_all_from_path.argtypes = [ctypes.c_char_p]
    runtime.ggml.ggml_backend_load_all_from_path.restype = None
    runtime.ggml.ggml_backend_load_all_from_path(str(lib_dir.resolve()).encode("utf-8"))
    return runtime


def gpu_available(runtime: _Runtime) -> str | None:
    """Name of the first GPU backend, or None when only CPU backends registered."""
    runtime.ggml.ggml_backend_dev_by_type.argtypes = [ctypes.c_int]  # GPU == 1
    runtime.ggml.ggml_backend_dev_by_type.restype = ctypes.c_void_p
    device = runtime.ggml.ggml_backend_dev_by_type(1)
    if not device:
        return None
    runtime.base.ggml_backend_dev_name.argtypes = [ctypes.c_void_p]
    runtime.base.ggml_backend_dev_name.restype = ctypes.c_char_p
    name = runtime.base.ggml_backend_dev_name(device)
    return name.decode("utf-8") if name else "gpu"


def window_nll(logits: Any, labels: Sequence[int], *, rows_per_chunk: int = 128) -> float:
    """Sum of NLL of ``labels[i]`` under ``logits[i]``; float32, chunked like the HF harness."""
    import numpy as np

    if len(labels) != logits.shape[0]:
        raise LlamaCppEngineError(
            f"logits rows ({logits.shape[0]}) != labels ({len(labels)})"
        )
    total = 0.0
    for start in range(0, len(labels), rows_per_chunk):
        chunk = np.array(logits[start : start + rows_per_chunk], dtype=np.float32)
        target = np.asarray(labels[start : start + rows_per_chunk], dtype=np.int64)
        rows = np.arange(chunk.shape[0])
        top = chunk.max(axis=1)
        log_z = top + np.log(np.exp(chunk - top[:, None]).sum(axis=1))
        total += float((log_z - chunk[rows, target]).sum(dtype=np.float64))
        del chunk
    return total


class LlamaCppEngine:
    """One loaded GGUF model behind the llama.cpp C API."""

    def __init__(
        self,
        *,
        lib_dir: str | Path,
        gguf: str | Path,
        seq_len: int,
        n_gpu_layers: int = 0,
        threads: int = 4,
        log_sink: Callable[[str], None] | None = None,
    ) -> None:
        if seq_len <= 0:
            raise LlamaCppEngineError("seq_len must be positive")
        self.lib_dir = Path(lib_dir)
        self.gguf = Path(gguf)
        self.seq_len = seq_len
        self.n_gpu_layers = n_gpu_layers
        self.threads = threads
        self._log_sink = log_sink
        self._lib: _Runtime | None = None
        self._model: int | None = None
        self._context: int | None = None
        self._callback: Any = None
        self._devices: Any = None  # keeps the device list alive for the model load
        self.info: dict[str, Any] = {}

    # -- lifecycle ---------------------------------------------------------
    def load(self) -> dict[str, Any]:
        if self._model is not None:
            return self.info
        lib = load_library(self.lib_dir)
        self._lib = lib
        self._bind(lib.llama)
        lib.llama.llama_backend_init()
        device = gpu_available(lib)
        if self.n_gpu_layers != 0 and device is None:
            raise LlamaCppEngineError(
                "n_gpu_layers > 0 but llama.cpp registered no GPU backend "
                "(CUDA backend library or its runtime is missing); refusing to "
                "score on the CPU under a GPU label"
            )

        log_type = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)
        sink = self._log_sink

        def _on_log(level: int, text: bytes | None, _user: int | None) -> None:
            if sink is not None and text:
                sink(text.decode("utf-8", errors="replace").rstrip())

        self._callback = log_type(_on_log)
        lib.llama.llama_log_set(self._callback, None)

        started = time.perf_counter()
        model_params = lib.llama.llama_model_default_params()
        if self.n_gpu_layers == 0:
            # CPU-only run: with the default device list llama.cpp still puts
            # small tensors and part of the compute graph on the GPU.
            lib.ggml.ggml_backend_dev_by_type.argtypes = [ctypes.c_int]  # CPU == 0
            lib.ggml.ggml_backend_dev_by_type.restype = ctypes.c_void_p
            cpu = lib.ggml.ggml_backend_dev_by_type(0)
            if not cpu:
                raise LlamaCppEngineError("llama.cpp registered no CPU backend")
            self._devices = (ctypes.c_void_p * 2)(cpu, None)
            _poke(
                model_params,
                *_MODEL_FIELDS["devices"],
                ctypes.addressof(self._devices),
            )
        _poke(model_params, *_MODEL_FIELDS["n_gpu_layers"], self.n_gpu_layers)
        model = lib.llama.llama_model_load_from_file(
            str(self.gguf).encode("utf-8"), model_params
        )
        if not model:
            raise LlamaCppEngineError(f"llama_model_load_from_file failed: {self.gguf}")
        self._model = model
        load_seconds = time.perf_counter() - started

        context_params = lib.llama.llama_context_default_params()
        for name, value in (
            ("n_ctx", self.seq_len + 16),
            ("n_batch", self.seq_len),
            ("n_ubatch", self.seq_len),
            ("n_seq_max", 1),
            ("n_outputs_max", self.seq_len),
            ("n_threads", self.threads),
            ("n_threads_batch", self.threads),
        ):
            _poke(context_params, *_CONTEXT_FIELDS[name], value)
        context = lib.llama.llama_init_from_model(model, context_params)
        if not context:
            raise LlamaCppEngineError("llama_init_from_model failed")
        self._context = context

        self.info = {
            "n_layer": int(lib.llama.llama_model_n_layer(model)),
            "n_vocab": int(lib.llama.llama_vocab_n_tokens(lib.llama.llama_model_get_vocab(model))),
            "n_ctx_train": int(lib.llama.llama_model_n_ctx_train(model)),
            "n_params": int(lib.llama.llama_model_n_params(model)),
            "model_size_bytes": int(lib.llama.llama_model_size(model)),
            "gpu_backend": device,
            "requested_n_gpu_layers": self.n_gpu_layers,
            "offload_layers": (
                min(self.n_gpu_layers, int(lib.llama.llama_model_n_layer(model)))
                if device and self.n_gpu_layers > 0
                else 0
            ),
            "load_seconds": round(load_seconds, 3),
        }
        return self.info

    def _bind(self, lib: ctypes.CDLL) -> None:
        pointer = ctypes.c_void_p
        lib.llama_backend_init.restype = None
        lib.llama_backend_init.argtypes = []
        lib.llama_log_set.restype = None
        lib.llama_log_set.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        for name in ("llama_model_default_params", "llama_context_default_params"):
            getattr(lib, name).restype = _Params
            getattr(lib, name).argtypes = []
        lib.llama_model_load_from_file.restype = pointer
        lib.llama_model_load_from_file.argtypes = [ctypes.c_char_p, _Params]
        lib.llama_init_from_model.restype = pointer
        lib.llama_init_from_model.argtypes = [pointer, _Params]
        lib.llama_model_free.restype = None
        lib.llama_model_free.argtypes = [pointer]
        lib.llama_free.restype = None
        lib.llama_free.argtypes = [pointer]
        lib.llama_get_memory.restype = pointer
        lib.llama_get_memory.argtypes = [pointer]
        lib.llama_memory_clear.restype = None
        lib.llama_memory_clear.argtypes = [pointer, ctypes.c_bool]
        lib.llama_decode.restype = ctypes.c_int32
        lib.llama_decode.argtypes = [pointer, _Batch]
        lib.llama_get_logits.restype = ctypes.POINTER(ctypes.c_float)
        lib.llama_get_logits.argtypes = [pointer]
        lib.llama_synchronize.restype = None
        lib.llama_synchronize.argtypes = [pointer]
        lib.llama_model_n_layer.restype = ctypes.c_int32
        lib.llama_model_n_layer.argtypes = [pointer]
        lib.llama_model_n_ctx_train.restype = ctypes.c_int32
        lib.llama_model_n_ctx_train.argtypes = [pointer]
        lib.llama_model_n_params.restype = ctypes.c_uint64
        lib.llama_model_n_params.argtypes = [pointer]
        lib.llama_model_size.restype = ctypes.c_uint64
        lib.llama_model_size.argtypes = [pointer]
        lib.llama_model_get_vocab.restype = pointer
        lib.llama_model_get_vocab.argtypes = [pointer]
        lib.llama_vocab_n_tokens.restype = ctypes.c_int32
        lib.llama_vocab_n_tokens.argtypes = [pointer]

    # -- scoring -----------------------------------------------------------
    def score(self, windows: Iterable[Sequence[int]]) -> dict[str, Any]:
        """Teacher-forced NLL over ``windows``; each window holds ``seq_len + 1`` ids.

        Row ``i`` of a decode over ``window[:seq_len]`` predicts ``window[i + 1]``,
        the same pairing as the HF harness. The KV cache is cleared per window.
        """
        assert self._lib is not None and self._model is not None and self._context is not None
        import numpy as np

        lib, context = self._lib.llama, self._context
        n = self.seq_len
        token = (ctypes.c_int32 * n)()
        pos = (ctypes.c_int32 * n)(*range(n))
        n_seq_id = (ctypes.c_int32 * n)(*([1] * n))
        seq_ids = [(ctypes.c_int32 * 1)(0) for _ in range(n)]
        seq_id = (ctypes.POINTER(ctypes.c_int32) * n)(*seq_ids)
        want_logits = (ctypes.c_int8 * n)(*([1] * n))
        batch = _Batch(n, token, None, pos, n_seq_id, seq_id, want_logits)
        n_vocab = int(self.info["n_vocab"])

        nll_sum = 0.0
        token_count = 0
        seconds: list[float] = []
        for index, window in enumerate(windows):
            if len(window) != n + 1:
                raise LlamaCppEngineError(
                    f"window {index} has {len(window)} tokens, expected {n + 1}"
                )
            token[:] = list(window[:n])
            lib.llama_memory_clear(lib.llama_get_memory(context), False)
            started = time.perf_counter()
            code = lib.llama_decode(context, batch)
            if code != 0:
                raise LlamaCppEngineError(f"llama_decode returned {code} on window {index}")
            logits_ptr = lib.llama_get_logits(context)
            if not logits_ptr:
                raise LlamaCppEngineError(f"llama_get_logits returned NULL on window {index}")
            logits = np.ctypeslib.as_array(logits_ptr, shape=(n, n_vocab))
            nll_sum += window_nll(logits, window[1:])
            token_count += n
            seconds.append(round(time.perf_counter() - started, 3))
        return {
            "nll_sum": nll_sum,
            "tokens": token_count,
            "windows": len(seconds),
            "seconds_per_window": seconds,
            "ppl": math.exp(nll_sum / token_count) if token_count else None,
        }

    def close(self) -> None:
        lib, context, model = self._lib, self._context, self._model
        self._lib = self._context = self._model = None
        if lib is None:
            return
        if context:
            lib.llama.llama_free(context)
        if model:
            lib.llama.llama_model_free(model)
