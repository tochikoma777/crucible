"""M1: FP16 baseline vs llmcompressor W4A16 (RTN) on a 3B model.

Baseline is a black-box reference to the HF snapshot; only the quantized run
executes ``quantize``. Both runs share the same perplexity protocol.

Example (after the model is cached):

    .venv/bin/python -m ci.m1_qwen_w4a16 --workdir runs/m1-qwen3b
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from typing import Any

from backends.llmcompressor import LlmCompressorW4A16, WIKITEXT_REVISION
from backends.prebuilt import PrebuiltAdapter
from core.store import RunStore
from eval.harness import PerplexityEvaluator
from methods.base import ArtifactRef, reference_artifact_dir
from registry.calibration import CalibrationManifest
from runners.pipeline import Pipeline, build_context

DEFAULT_MODEL = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"


def _log(message: str) -> None:
    print(f"[m1] {message}", file=sys.stderr, flush=True)


def _recipe(args: argparse.Namespace, manifest_digest: str) -> dict[str, Any]:
    return {
        "name": "qwen2.5-3b-w4a16-rtn",
        "stages": ["quantize", "validate", "evaluate", "compare"],
        "scheme": {"bits": 4, "group_size": 128, "symmetric": True},
        "calibration": {
            "dataset": "Salesforce/wikitext",
            "config": "wikitext-2-raw-v1",
            "revision": WIKITEXT_REVISION,
            "split": "train",
            "samples": args.samples,
            "seq_len": args.seq_len,
            "manifest_hash": manifest_digest,
        },
        "output": {"format": "compressed-tensors", "dir": "artifacts"},
    }


def _env_extra() -> dict[str, Any]:
    import torch
    import transformers

    versions = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
    }
    try:
        import compressed_tensors
        import llmcompressor

        versions["llmcompressor"] = llmcompressor.__version__
        versions["compressed_tensors"] = compressed_tensors.__version__
    except Exception:
        pass
    if torch.cuda.is_available():
        versions["gpu"] = torch.cuda.get_device_name(0)
        versions["gpu_capability"] = list(torch.cuda.get_device_capability(0))
    return versions


def _resume(state_path: Path, args: argparse.Namespace) -> None:
    state = json.loads(state_path.read_text(encoding="utf-8"))
    workdir = Path(args.workdir)
    store = RunStore(workdir / "crucible.db")
    manifest = CalibrationManifest(
        dataset="Salesforce/wikitext",
        config="wikitext-2-raw-v1",
        revision=WIKITEXT_REVISION,
        split="train",
        samples=args.samples,
        seq_len=args.seq_len,
        seed=args.seed,
    )
    manifest_path = manifest.save(workdir / "calibration_manifest.json")
    recipe = _recipe(args, manifest.digest)
    evaluator = PerplexityEvaluator(
        seq_len=args.seq_len,
        max_windows=args.ppl_windows,
        max_new_tokens=args.max_new_tokens,
        device="auto",
        max_memory={0: "5GiB", "cpu": "8GiB"},
        isolated=False,
    )
    ctx = build_context(
        workdir=workdir,
        recipe=recipe,
        seed=args.seed,
        model_id=args.model_id,
        model_revision=args.revision,
        calibration_manifest=str(manifest_path),
        backend="llmcompressor",
        env_extra=_env_extra(),
    )
    ref = ArtifactRef(
        uri=state["uri"],
        format=state["format"],
        sha256=state["sha256"],
        size_bytes=state["size_bytes"],
        produced_by=state["produced_by"],
        visibility="whitebox",
        kind=state["kind"],
    )
    _log(f"fresh process: evaluating {ref.uri}")
    result = Pipeline(
        store, LlmCompressorW4A16(), ctx, evaluator=evaluator
    ).resume(
        ref,
        parent_run_id=state["quantize_run_id"],
        baseline_run_id=state.get("baseline_run_id"),
    )
    summary = {
        "baseline_run_id": state.get("baseline_run_id"),
        "quantize_run_id": state["quantize_run_id"],
        "records": [record.to_dict() for record in result.records],
        "comparison": result.comparison,
        "store_rows": store.count(),
        "workdir": str(workdir.resolve()),
    }
    (workdir / "m1_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Crucible M1 W4A16 end-to-end run")
    parser.add_argument("--workdir", default="runs/m1-qwen3b")
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--ppl-windows", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument(
        "--baseline-run-id",
        default=None,
        help="reuse an existing evaluate run instead of re-measuring FP16",
    )
    parser.add_argument(
        "--skip-baseline",
        action="store_true",
        help="quantize and evaluate without an FP16 baseline (no recovery)",
    )
    parser.add_argument(
        "--quantize-only",
        action="store_true",
        help="quantize, then re-exec into a fresh process for evaluation",
    )
    parser.add_argument(
        "--resume-state",
        default=None,
        help="internal: continue from a phase_quantize.json written by --quantize-only",
    )
    args = parser.parse_args()

    if args.resume_state:
        _resume(Path(args.resume_state), args)
        return

    from huggingface_hub import snapshot_download

    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    store = RunStore(workdir / "crucible.db")
    manifest = CalibrationManifest(
        dataset="Salesforce/wikitext",
        config="wikitext-2-raw-v1",
        revision=WIKITEXT_REVISION,
        split="train",
        samples=args.samples,
        seq_len=args.seq_len,
        seed=args.seed,
    )
    manifest_path = manifest.save(workdir / "calibration_manifest.json")
    evaluator = PerplexityEvaluator(
        seq_len=args.seq_len,
        max_windows=args.ppl_windows,
        max_new_tokens=args.max_new_tokens,
        device="auto",
        max_memory={0: "5GiB", "cpu": "8GiB"},
        isolated=True,
    )
    recipe = _recipe(args, manifest.digest)
    env_extra = _env_extra()

    _log(f"resolving {args.model_id}@{args.revision}")
    snapshot = Path(
        snapshot_download(
            args.model_id,
            revision=args.revision,
            local_files_only=False,
        )
    )

    def context(backend: str):
        return build_context(
            workdir=workdir,
            recipe=recipe,
            seed=args.seed,
            model_id=args.model_id,
            model_revision=args.revision,
            calibration_manifest=str(manifest_path),
            backend=backend,
            env_extra=env_extra,
        )

    baseline_run_id = args.baseline_run_id
    if baseline_run_id is None and not args.skip_baseline:
        _log("measuring FP16 baseline (blackbox prebuilt path)")
        baseline_ref = reference_artifact_dir(
            snapshot,
            format="safetensors",
            produced_by="prebuilt-fp16",
            visibility="blackbox",
        )
        baseline = Pipeline(
            store,
            PrebuiltAdapter(),
            context("prebuilt"),
            evaluator=evaluator,
        ).run_all(prebuilt=baseline_ref)
        baseline_eval = [
            record for record in baseline.records if record.execution.stage == "evaluate"
        ][0]
        baseline_run_id = baseline_eval.run_id
        _log(f"baseline ppl={baseline_eval.metrics.quality.get('ppl')}")
        del baseline
        gc.collect()
        import torch

        torch.cuda.empty_cache()

    _log("quantizing W4A16 (RTN)")
    pipeline = Pipeline(
        store,
        LlmCompressorW4A16(),
        context("llmcompressor"),
        evaluator=evaluator,
    )
    if args.quantize_only:
        quantized = pipeline.quantize()
        assert quantized.artifact is not None
        ref = quantized.artifact
        state_path = workdir / "phase_quantize.json"
        state = {
            "quantize_run_id": quantized.record.run_id,
            "baseline_run_id": baseline_run_id,
            "uri": ref.uri,
            "format": ref.format,
            "sha256": ref.sha256,
            "size_bytes": ref.size_bytes,
            "kind": ref.kind,
            "produced_by": ref.produced_by,
        }
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        store.close()
        argv = [
            sys.executable,
            "-m",
            "ci.m1_qwen_w4a16",
            "--workdir",
            str(workdir),
            "--model-id",
            args.model_id,
            "--revision",
            args.revision,
            "--seed",
            str(args.seed),
            "--samples",
            str(args.samples),
            "--seq-len",
            str(args.seq_len),
            "--ppl-windows",
            str(args.ppl_windows),
            "--max-new-tokens",
            str(args.max_new_tokens),
            "--resume-state",
            str(state_path),
        ]
        if baseline_run_id:
            argv.extend(["--baseline-run-id", baseline_run_id])
        _log("re-exec into a fresh process for evaluation")
        os.execv(sys.executable, argv)

    _log("evaluating W4A16")
    result = pipeline.run_all(baseline_run_id=baseline_run_id)

    summary = {
        "baseline_run_id": baseline_run_id,
        "records": [record.to_dict() for record in result.records],
        "comparison": result.comparison,
        "store_rows": store.count(),
        "workdir": str(workdir.resolve()),
    }
    (workdir / "m1_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    store.close()


if __name__ == "__main__":
    main()
