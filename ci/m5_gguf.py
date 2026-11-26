"""M5: evaluate a user-supplied GGUF through the four-stage pipeline (no quantize).

    validate -> evaluate -> compare

The GGUF is a black-box artifact: it is referenced in place and never
produced here. ``validate`` checks the container, digests and a real
``llama-server`` load; ``evaluate`` scores PPL through the llama.cpp engine on
the same HF-tokenized windows as the FP16 harness and probes generation over
the OpenAI-compatible interface; ``compare`` sets the result against an FP16
baseline evaluate Run Record.

Example:

    .venv/bin/python -m ci.m5_gguf \\
        --gguf runs/m5-gguf/gguf/qwen2.5-3b-instruct-q4_k_m.gguf \\
        --model-id Qwen/Qwen2.5-3B-Instruct-GGUF --revision <commit> \\
        --tokenizer-path <hf snapshot of Qwen/Qwen2.5-3B-Instruct> \\
        --tokenizer-model-id Qwen/Qwen2.5-3B-Instruct --tokenizer-revision <commit> \\
        --lib-dir runs/tools/llama-b12359/llama-b12359 \\
        --baseline-db runs/m2-methods/crucible.db --base-model-id Qwen/Qwen2.5-3B-Instruct \\
        --workdir runs/m5-gguf
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from backends.gguf_llamacpp import (
    GgufBackendValidator,
    GgufLlamaCppAdapter,
    LlamaCppServer,
    read_gguf_header,
    reference_gguf_file,
)
from core.store import RunStore
from eval.gguf_eval import WIKITEXT_REVISION, GgufPerplexityEvaluator
from runners.pipeline import Pipeline, build_context

BASELINE_ADAPTER = "prebuilt-fp16"
PROTOCOL_KEYS = ("dataset", "config", "revision", "split", "seq_len", "max_windows")


def _log(message: str) -> None:
    print(f"[gguf] {message}", file=sys.stderr, flush=True)


def import_baseline(
    store: RunStore, *, db_path: Path, run_id: str, base_model_id: str
):
    """Copy an FP16 baseline evaluate record into this workdir's store.

    Run Records are immutable and content-checked, so the copy carries the same
    run_id and payload; saving it twice is a no-op.
    """
    source = RunStore(db_path)
    try:
        record = source.get(run_id)
    finally:
        source.close()
    if record is None:
        raise SystemExit(f"baseline run not found in {db_path}: {run_id}")
    if record.execution.stage != "evaluate" or record.execution.status != "succeeded":
        raise SystemExit(f"baseline run {run_id} is not a succeeded evaluate record")
    if record.provenance.adapter_name != BASELINE_ADAPTER:
        raise SystemExit(
            f"baseline run {run_id} is {record.provenance.adapter_name}, not {BASELINE_ADAPTER}"
        )
    if record.provenance.model_id != base_model_id:
        raise SystemExit(
            "baseline model "
            f"{record.provenance.model_id} != --base-model-id {base_model_id}; "
            "7B and 3B results are never mixed into one recovery number"
        )
    if store.get(run_id) is None:
        store.save(record)
    return record


def protocol_mismatches(baseline, evaluator: GgufPerplexityEvaluator) -> list[str]:
    """Evaluation-protocol fields on which baseline and GGUF run disagree."""
    reference = baseline.metrics.diagnostic.get("eval") or {}
    ours = {
        "dataset": evaluator.dataset,
        "config": evaluator.config,
        "revision": evaluator.revision,
        "split": evaluator.split,
        "seq_len": evaluator.seq_len,
        "max_windows": evaluator.max_windows,
    }
    return [key for key in PROTOCOL_KEYS if reference.get(key) != ours[key]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a GGUF artifact with llama.cpp")
    parser.add_argument("--gguf", required=True, help="path to the user-supplied .gguf")
    parser.add_argument("--workdir", default="runs/m5-gguf")
    parser.add_argument("--model-id", required=True, help="repo the GGUF came from")
    parser.add_argument("--revision", required=True, help="pinned commit of that repo")
    parser.add_argument("--tokenizer-path", required=True, help="HF snapshot dir of the FP16 model")
    parser.add_argument("--tokenizer-model-id", required=True)
    parser.add_argument("--tokenizer-revision", required=True)
    parser.add_argument("--lib-dir", required=True, help="directory holding libllama.so")
    parser.add_argument("--server-bin", default=None, help="llama-server; default <lib-dir>/llama-server")
    parser.add_argument("--device", choices=("gpu", "cpu"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--max-windows", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--baseline-db", default=None, help="RunStore holding the FP16 baseline")
    parser.add_argument("--baseline-run-id", default=None)
    parser.add_argument("--base-model-id", default=None, help="FP16 model the GGUF was made from")
    args = parser.parse_args()

    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    gguf = Path(args.gguf)
    lib_dir = Path(args.lib_dir)
    server_bin = Path(args.server_bin) if args.server_bin else lib_dir / "llama-server"

    header = read_gguf_header(gguf)
    if header["quant"] is None:
        raise SystemExit(f"GGUF file_type {header['file_type']} has no known quantization label")
    adapter = GgufLlamaCppAdapter(header["quant"], device=args.device)
    ref = reference_gguf_file(gguf, produced_by=f"{args.model_id}@{args.revision[:12]}")
    _log(f"gguf {gguf.name} quant={header['quant']} sha256={ref.sha256[:12]} size={ref.size_bytes}")

    evaluator = GgufPerplexityEvaluator(
        tokenizer_path=args.tokenizer_path,
        lib_dir=str(lib_dir),
        seq_len=args.seq_len,
        max_windows=args.max_windows,
        max_new_tokens=args.max_new_tokens,
        n_gpu_layers=0 if args.device == "cpu" else 10_000,
        threads=args.threads,
        server=None,
    )
    recipe: dict[str, Any] = {
        "name": adapter.name,
        "stages": ["validate", "evaluate", "compare"],
        "gguf": {
            "model_id": args.model_id,
            "revision": args.revision,
            "quant": header["quant"],
            "architecture": header["architecture"],
        },
        "evaluation": {
            "tokenizer_model_id": args.tokenizer_model_id,
            "tokenizer_revision": args.tokenizer_revision,
            "dataset": evaluator.dataset,
            "config": evaluator.config,
            "revision": evaluator.revision,
            "split": evaluator.split,
            "seq_len": evaluator.seq_len,
            "windows": evaluator.max_windows,
            "device": args.device,
            "threads": args.threads,
        },
        "output": {"format": "gguf"},
    }
    store = RunStore(workdir / "crucible.db")
    server = LlamaCppServer(
        server_bin=server_bin,
        lib_dir=lib_dir,
        n_gpu_layers=evaluator.n_gpu_layers,
        ctx_size=args.seq_len,
        threads=args.threads,
    )
    evaluator.server = server
    validator = GgufBackendValidator(server)
    pipeline = Pipeline(
        store,
        adapter,
        build_context(
            workdir=workdir,
            recipe=recipe,
            seed=0,
            model_id=args.model_id,
            model_revision=args.revision,
            calibration_manifest=None,
            backend=adapter.backend,
        ),
        evaluator=evaluator,
        validator=validator,
    )
    try:
        validated = pipeline.validate(ref)
        _log(
            f"validate ok; llama.cpp {server.build_info} loaded the model in "
            f"{server.load_seconds}s"
        )
        evaluated = pipeline.evaluate(ref, parent_run_id=validated.record.run_id)
        quality = evaluated.record.metrics.quality
        _log(f"ppl={quality.get('ppl')} tokens={quality.get('ppl_tokens')}")

        baseline_run_id = None
        if args.baseline_db and args.baseline_run_id:
            if not args.base_model_id:
                raise SystemExit("--baseline-db needs --base-model-id")
            baseline = import_baseline(
                store,
                db_path=Path(args.baseline_db),
                run_id=args.baseline_run_id,
                base_model_id=args.base_model_id,
            )
            differing = protocol_mismatches(baseline, evaluator)
            if differing:
                raise SystemExit(f"baseline protocol differs on {differing}; not comparable")
            baseline_run_id = baseline.run_id
        compared = pipeline.compare(
            [validated.record.run_id, evaluated.record.run_id],
            parent_run_id=evaluated.record.run_id,
            baseline_run_id=baseline_run_id,
        )
    finally:
        server.stop()
        store.close()

    rows = compared.payload["rows"] if compared.payload else []
    evaluated_row = next(
        (row for row in rows if row["run_id"] == evaluated.record.run_id), {}
    )
    summary = {
        "gguf": str(gguf),
        "adapter_name": adapter.name,
        "backend": adapter.backend,
        "validate_run_id": validated.record.run_id,
        "evaluate_run_id": evaluated.record.run_id,
        "compare_run_id": compared.record.run_id,
        "baseline_run_id": baseline_run_id,
        "quality": evaluated.record.metrics.quality,
        "efficiency": {
            key: value
            for key, value in evaluated.record.metrics.efficiency.items()
            if not isinstance(value, (dict, list))
        },
        "recovery": evaluated_row.get("recovery", {}),
    }
    (workdir / "gguf_result.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
