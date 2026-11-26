"""Isolated GGUF scoring worker: prints one Metrics JSON line to stdout.

Runs in its own process so that peak RSS covers exactly this scoring job and
the llama.cpp libraries disappear afterwards. Token ids come from the HF
tokenizer of the FP16 model — the very ids the HF harness scores — so the two
loaders are scored on identical inputs.
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

from backends.gguf_llamacpp import read_gguf_header
from eval.llamacpp_engine import LlamaCppEngine

MARKER = "@@METRICS@@"
# Kept from the engine log: enough to see what llama.cpp actually placed where.
_LOG_KEEP = 40


def load_windows(
    *,
    tokenizer_path: str,
    dataset: str,
    config: str,
    revision: str,
    split: str,
    seq_len: int,
    max_windows: int,
) -> list[list[int]]:
    """Same text join, tokenization and window slicing as eval.harness."""
    # Imported before the llama.cpp libraries: transformers pulls in torch and
    # its own CUDA runtime, which an older system cudart can shadow once loaded.
    import datasets
    from transformers import AutoTokenizer

    data = datasets.load_dataset(dataset, config, split=split, revision=revision)
    text = "\n\n".join(entry for entry in data["text"] if entry.strip())
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    ids = tokenizer(text).input_ids
    windows: list[list[int]] = []
    for start in range(0, max_windows * seq_len, seq_len):
        window = ids[start : start + seq_len + 1]
        if len(window) < seq_len + 1:
            break  # the HF harness would score a short tail; it is never reached here
        windows.append(window)
    return windows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf-uri", required=True)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--lib-dir", required=True)
    parser.add_argument("--build", default="unknown")
    parser.add_argument("--dataset", default="Salesforce/wikitext")
    parser.add_argument("--config", default="wikitext-2-raw-v1")
    parser.add_argument("--revision", default="b08601e04326c79dfdd32d625aee71d232d685c3")
    parser.add_argument("--split", default="test")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--max-windows", type=int, default=64)
    parser.add_argument("--n-gpu-layers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    gguf = Path(args.gguf_uri[len("file://") :])
    windows = load_windows(
        tokenizer_path=args.tokenizer_path,
        dataset=args.dataset,
        config=args.config,
        revision=args.revision,
        split=args.split,
        seq_len=args.seq_len,
        max_windows=args.max_windows,
    )
    if not windows:
        raise SystemExit("evaluation text produced no full window")

    lines: list[str] = []
    engine = LlamaCppEngine(
        lib_dir=args.lib_dir,
        gguf=gguf,
        seq_len=args.seq_len,
        n_gpu_layers=args.n_gpu_layers,
        threads=args.threads,
        log_sink=lines.append,
    )
    info = engine.load()
    if max(max(window) for window in windows) >= info["n_vocab"]:
        raise SystemExit("HF tokenizer produced an id outside the GGUF vocabulary")
    try:
        started = time.perf_counter()
        result = engine.score(windows)
        ppl_seconds = time.perf_counter() - started
    finally:
        engine.close()

    per_window = result["seconds_per_window"]
    diagnostic: dict[str, object] = {
        "eval": {
            "dataset": args.dataset,
            "config": args.config,
            "revision": args.revision,
            "split": args.split,
            "seq_len": args.seq_len,
            "max_windows": args.max_windows,
            "loader": "llama.cpp+ctypes",
            "llama_cpp_build": args.build,
            "lib_dir": args.lib_dir,
            "tokenizer_path": args.tokenizer_path,
            "tokenizer_source": "HF tokenizer of the FP16 model; same ids as the HF harness",
            "device": "gpu" if info["offload_layers"] else "cpu",
            "n_gpu_layers": args.n_gpu_layers,
            "offload_layers": info["offload_layers"],
            "gpu_backend": info["gpu_backend"],
            "threads": args.threads,
            "n_layer": info["n_layer"],
            "n_vocab": info["n_vocab"],
            "seconds_per_window_min": min(per_window),
            "seconds_per_window_max": max(per_window),
        },
        "gguf_header": read_gguf_header(gguf),
        "llama_log_tail": lines[-_LOG_KEEP:],
    }
    efficiency: dict[str, object] = {
        "load_seconds": info["load_seconds"],
        "ppl_seconds": round(ppl_seconds, 3),
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    }
    quality = {
        "ppl": result["ppl"],
        "ppl_tokens": result["tokens"],
        "ppl_windows": result["windows"],
    }
    print(
        MARKER
        + json.dumps(
            {"quality": quality, "efficiency": efficiency, "diagnostic": diagnostic},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
