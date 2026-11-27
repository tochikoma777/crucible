"""M2: three-way comparison — FP16 baseline vs W4A16 RTN vs W4A16 GPTQ.

All three methods are evaluated under one protocol:

    device_map=auto, max_memory={0:5GiB, cpu:8GiB}, wikitext2 64x512,
    isolated evaluation process.

Each quantize re-execs into a fresh process because quantization leaves CUDA
state that breaks a subsequent load. The phases are driven as separate
invocations (each a fresh process):

    .venv/bin/python -m ci.m2_methods --method baseline --workdir runs/m2-methods
    .venv/bin/python -m ci.m2_methods --method rtn      --workdir runs/m2-methods
    .venv/bin/python -m ci.m2_methods --method gptq     --workdir runs/m2-methods
    .venv/bin/python -m ci.m2_methods --method awq      --workdir runs/m2-methods
    .venv/bin/python -m ci.m2_methods --method compare  --workdir runs/m2-methods

Run ids and artifact refs are threaded between invocations through
``<workdir>/m2_state.json``.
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
STATE_FILENAME = "m2_state.json"
DEFAULT_MAX_MEMORY = {"0": "5GiB", "cpu": "8GiB"}
DEFAULT_RECIPE_PREFIX = "qwen2.5-3b"
METHODS = ("baseline", "rtn", "gptq", "awq", "compare")
DEFAULT_EVAL_DATASET = "Salesforce/wikitext"
DEFAULT_EVAL_CONFIG = "wikitext-2-raw-v1"
DEFAULT_EVAL_SPLIT = "test"


def _max_memory(args: argparse.Namespace) -> dict[int | str, str]:
    """Per-device budget; a larger model needs a different split than the 3B default."""
    return {
        0: getattr(args, "gpu_memory", DEFAULT_MAX_MEMORY["0"]),
        "cpu": getattr(args, "cpu_memory", DEFAULT_MAX_MEMORY["cpu"]),
    }


def _recipe_prefix(args: argparse.Namespace) -> str:
    return getattr(args, "recipe_prefix", DEFAULT_RECIPE_PREFIX)


def _log(message: str) -> None:
    print(f"[m2] {message}", file=sys.stderr, flush=True)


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


def _load_state(workdir: Path) -> dict[str, Any]:
    path = workdir / STATE_FILENAME
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _save_state(workdir: Path, state: dict[str, Any]) -> None:
    (workdir / STATE_FILENAME).write_text(
        json.dumps(state, indent=2, sort_keys=True), encoding="utf-8"
    )


def _method_key(algorithm: str, group_size: int) -> str:
    """State-key suffix: algorithm for the default group, else ``<algorithm>-g64``."""
    return algorithm if group_size == 128 else f"{algorithm}-g{group_size}"


def _recipe(
    name: str,
    algorithm: str | None,
    args: argparse.Namespace,
    manifest_digest: str,
) -> dict[str, Any]:
    recipe: dict[str, Any] = {
        "name": name,
        "stages": ["quantize", "validate", "evaluate", "compare"],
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
    if algorithm is not None:
        recipe["scheme"] = {
            "bits": 4,
            "group_size": args.group_size,
            "symmetric": True,
            "algorithm": algorithm,
        }
    if getattr(args, "shuffle_by_seed", False):
        # M6-only protocol; absent by default so M0-M5 hashes stay stable.
        recipe["calibration"]["shuffle_calibration_by_seed"] = True
    return recipe


def _quantize_recipe(
    name: str, algorithm: str, args: argparse.Namespace, manifest_digest: str
) -> dict[str, Any]:
    """Recipe for a quantized method, carrying a non-default memory budget."""
    recipe = _recipe(name, algorithm, args, manifest_digest)
    if (
        args.gpu_memory != DEFAULT_MAX_MEMORY["0"]
        or args.cpu_memory != DEFAULT_MAX_MEMORY["cpu"]
    ):
        # A 7B model does not fit a single 8 GiB GPU; let the backend load it
        # with accelerate offload. The default 3B recipe stays byte-identical.
        recipe["device_map"] = {
            "max_memory": {"0": args.gpu_memory, "cpu": args.cpu_memory}
        }
    return recipe


def _manifest(args: argparse.Namespace, workdir: Path) -> tuple[CalibrationManifest, Path]:
    manifest = CalibrationManifest(
        dataset="Salesforce/wikitext",
        config="wikitext-2-raw-v1",
        revision=WIKITEXT_REVISION,
        split="train",
        samples=args.samples,
        seq_len=args.seq_len,
        seed=args.seed,
    )
    return manifest, manifest.save(workdir / "calibration_manifest.json")


def _evaluator(args: argparse.Namespace, isolated: bool) -> PerplexityEvaluator:
    return PerplexityEvaluator(
        dataset=getattr(args, "eval_dataset", DEFAULT_EVAL_DATASET),
        config=getattr(args, "eval_dataset_config", DEFAULT_EVAL_CONFIG),
        revision=getattr(args, "eval_dataset_revision", WIKITEXT_REVISION),
        split=getattr(args, "eval_dataset_split", DEFAULT_EVAL_SPLIT),
        seq_len=args.seq_len,
        max_windows=args.ppl_windows,
        max_new_tokens=args.max_new_tokens,
        device="auto",
        max_memory=_max_memory(args),
        isolated=isolated,
    )


def _context(
    workdir: Path,
    recipe: dict[str, Any],
    manifest_path: Path,
    args: argparse.Namespace,
    backend: str,
    env_extra: dict[str, Any],
):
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


def _measure_baseline(args: argparse.Namespace, workdir: Path) -> None:
    """Measure the FP16 baseline through the blackbox prebuilt path."""
    from huggingface_hub import snapshot_download

    _log("resolving model snapshot")
    snapshot = Path(
        snapshot_download(args.model_id, revision=args.revision, local_files_only=False)
    )
    manifest, manifest_path = _manifest(args, workdir)
    recipe = _recipe(f"{_recipe_prefix(args)}-fp16", None, args, manifest.digest)
    env_extra = _env_extra()
    store = RunStore(workdir / "crucible.db")

    ref = reference_artifact_dir(
        snapshot, format="safetensors", produced_by="prebuilt-fp16", visibility="blackbox"
    )
    pipeline = Pipeline(
        store,
        PrebuiltAdapter(),
        _context(workdir, recipe, manifest_path, args, "prebuilt", env_extra),
        evaluator=_evaluator(args, isolated=True),
    )
    validated = pipeline.validate(ref)
    evaluated = pipeline.evaluate(ref, parent_run_id=validated.record.run_id)
    _log(f"baseline ppl={evaluated.record.metrics.quality.get('ppl')}")

    state = _load_state(workdir)
    state["baseline_run_id"] = evaluated.record.run_id
    state["baseline_weight_bytes"] = evaluated.record.metrics.efficiency.get(
        "weight_bytes"
    )
    _save_state(workdir, state)
    store.close()


def _quantize(args: argparse.Namespace, workdir: Path, algorithm: str) -> None:
    """Quantize with the given algorithm, then re-exec into a fresh process."""
    key = _method_key(algorithm, args.group_size)
    manifest, manifest_path = _manifest(args, workdir)
    recipe = _quantize_recipe(f"{_recipe_prefix(args)}-w4a16-{key}", algorithm, args, manifest.digest)
    env_extra = _env_extra()
    store = RunStore(workdir / "crucible.db")
    adapter = LlmCompressorW4A16(algorithm=algorithm, group_size=args.group_size)
    pipeline = Pipeline(
        store,
        adapter,
        _context(workdir, recipe, manifest_path, args, "llmcompressor", env_extra),
        evaluator=_evaluator(args, isolated=True),
    )
    _log(f"quantizing W4A16 ({algorithm.upper()} g{args.group_size})")
    quantized = pipeline.quantize()
    assert quantized.artifact is not None
    ref = quantized.artifact
    state = _load_state(workdir)
    state[f"{key}_quantize_seconds"] = quantized.record.metrics.efficiency.get(
        "elapsed_seconds"
    )
    _save_state(workdir, state)
    phase_path = workdir / f"phase_quantize_{key}.json"
    phase_path.write_text(
        json.dumps(
            {
                "algorithm": algorithm,
                "group_size": args.group_size,
                "quantize_run_id": quantized.record.run_id,
                "uri": ref.uri,
                "format": ref.format,
                "sha256": ref.sha256,
                "size_bytes": ref.size_bytes,
                "kind": ref.kind,
                "produced_by": ref.produced_by,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    store.close()
    argv = [
        sys.executable,
        "-m",
        "ci.m2_methods",
        "--workdir",
        str(workdir),
        "--model-id",
        args.model_id,
        "--revision",
        args.revision,
        "--seed",
        str(args.seed),
        "--eval-dataset",
        getattr(args, "eval_dataset", DEFAULT_EVAL_DATASET),
        "--eval-dataset-config",
        getattr(args, "eval_dataset_config", DEFAULT_EVAL_CONFIG),
        "--eval-dataset-revision",
        getattr(args, "eval_dataset_revision", WIKITEXT_REVISION),
        "--eval-dataset-split",
        getattr(args, "eval_dataset_split", DEFAULT_EVAL_SPLIT),
        "--samples",
        str(args.samples),
        "--seq-len",
        str(args.seq_len),
        "--ppl-windows",
        str(args.ppl_windows),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--group-size",
        str(args.group_size),
        "--gpu-memory",
        _max_memory(args)[0],
        "--cpu-memory",
        _max_memory(args)["cpu"],
        "--recipe-prefix",
        _recipe_prefix(args),
        *(["--shuffle-by-seed"] if getattr(args, "shuffle_by_seed", False) else []),
        "--resume-state",
        str(phase_path),
    ]
    _log(f"re-exec into a fresh process to evaluate {key}")
    os.execv(sys.executable, argv)


def _resume(args: argparse.Namespace, workdir: Path, phase_path: Path) -> None:
    """Evaluate an already quantized artifact in this fresh process."""
    phase = json.loads(phase_path.read_text(encoding="utf-8"))
    algorithm = phase["algorithm"]
    group_size = phase["group_size"]
    key = _method_key(algorithm, group_size)
    manifest, manifest_path = _manifest(args, workdir)
    recipe = _quantize_recipe(f"{_recipe_prefix(args)}-w4a16-{key}", algorithm, args, manifest.digest)
    env_extra = _env_extra()
    store = RunStore(workdir / "crucible.db")

    ref = ArtifactRef(
        uri=phase["uri"],
        format=phase["format"],
        sha256=phase["sha256"],
        size_bytes=phase["size_bytes"],
        produced_by=phase["produced_by"],
        visibility="whitebox",
        kind=phase["kind"],
    )
    # A non-default budget means a 7B artifact on a small GPU: score it in a
    # fresh worker, as the baseline does, so dequantization gets clean VRAM.
    isolated = args.gpu_memory != DEFAULT_MAX_MEMORY["0"] or args.cpu_memory != DEFAULT_MAX_MEMORY["cpu"]
    pipeline = Pipeline(
        store,
        LlmCompressorW4A16(algorithm=algorithm, group_size=group_size),
        _context(workdir, recipe, manifest_path, args, "llmcompressor", env_extra),
        evaluator=_evaluator(args, isolated=isolated),
    )
    _log(f"evaluating W4A16 ({algorithm.upper()} g{group_size})")
    validated = pipeline.validate(ref, parent_run_id=phase["quantize_run_id"])
    evaluated = pipeline.evaluate(ref, parent_run_id=validated.record.run_id)
    _log(f"{key} ppl={evaluated.record.metrics.quality.get('ppl')}")

    state = _load_state(workdir)
    state[f"{key}_eval_run_id"] = evaluated.record.run_id
    state[f"{key}_quantize_run_id"] = phase["quantize_run_id"]
    _save_state(workdir, state)
    store.close()


def _compare(args: argparse.Namespace, workdir: Path) -> None:
    """Build the method x metric matrix from the evaluate records on disk."""
    store = RunStore(workdir / "crucible.db")
    state = _load_state(workdir)
    baseline_run_id = state.get("baseline_run_id")
    if not baseline_run_id:
        raise SystemExit("missing evaluate run id for: baseline")
    baseline = store.get(baseline_run_id)
    assert baseline

    # M4 can run AWQ in its own workdir, so only the baseline is mandatory;
    # every quantized method is optional but at least one must be present.
    run_ids = {
        "rtn": state.get("rtn_eval_run_id"),
        "gptq": state.get("gptq_eval_run_id"),
        "awq": state.get("awq_eval_run_id"),
        "gptq-g64": state.get("gptq-g64_eval_run_id"),
    }
    available = {key: value for key, value in run_ids.items() if value}
    if not available:
        raise SystemExit(
            "missing evaluate run ids for all methods; run a quantize method first"
        )
    method_records: dict[str, Any] = {}
    for key, run_id in available.items():
        record = store.get(run_id)
        if record is None:
            raise SystemExit(f"evaluate run id not found in store: {run_id}")
        method_records[key] = record

    def _row(record, key: str | None) -> dict[str, Any]:
        eff = record.metrics.efficiency
        return {
            "adapter_name": record.provenance.adapter_name,
            "run_id": record.run_id,
            "ppl": record.metrics.quality.get("ppl"),
            "weight_bytes": eff.get("weight_bytes"),
            "peak_vram_bytes": eff.get("peak_vram_bytes"),
            "ttft_seconds": eff.get("ttft_seconds"),
            "tpot_seconds": eff.get("tpot_seconds"),
            "tokens_per_second": eff.get("tokens_per_second"),
            "quantize_seconds": (
                state.get(f"{key}_quantize_seconds") if key else None
            ),
        }

    rows = [_row(baseline, None)]
    for key in ("rtn", "gptq", "awq", "gptq-g64"):
        if key in method_records:
            rows.append(_row(method_records[key], key))
    awq_run_id = run_ids["awq"]
    gptq_g64_run_id = run_ids["gptq-g64"]
    for row in rows:
        ppl = row["ppl"]
        base_ppl = baseline.metrics.quality.get("ppl")
        row["recovery_ppl"] = (
            round(base_ppl / ppl, 4) if ppl and base_ppl else None
        )
    matrix = {
        "baseline_run_id": baseline_run_id,
        "rtn_eval_run_id": run_ids["rtn"],
        "gptq_eval_run_id": run_ids["gptq"],
        "awq_eval_run_id": awq_run_id,
        "gptq_g64_eval_run_id": gptq_g64_run_id,
        "protocol": {
            "max_memory": {str(k): v for k, v in _max_memory(args).items()},
            "model_id": getattr(args, "model_id", DEFAULT_MODEL),
            "revision": getattr(args, "revision", DEFAULT_REVISION),
            "ppl_windows": args.ppl_windows,
            "seq_len": args.seq_len,
            "seed": getattr(args, "seed", 7),
            "eval_dataset": getattr(args, "eval_dataset", DEFAULT_EVAL_DATASET),
            "eval_dataset_config": getattr(args, "eval_dataset_config", DEFAULT_EVAL_CONFIG),
            "eval_dataset_revision": getattr(args, "eval_dataset_revision", WIKITEXT_REVISION),
            "eval_dataset_split": getattr(args, "eval_dataset_split", DEFAULT_EVAL_SPLIT),
        },
        "rows": rows,
    }
    (workdir / "m2_matrix.json").write_text(
        json.dumps(matrix, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(matrix, ensure_ascii=False, indent=2, sort_keys=True))
    store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Crucible M2 three-way comparison")
    parser.add_argument("--method", choices=METHODS, default=None)
    parser.add_argument("--workdir", default="runs/m2-methods")
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--eval-dataset", default=DEFAULT_EVAL_DATASET, help="evaluation dataset repo id")
    parser.add_argument("--eval-dataset-config", default=DEFAULT_EVAL_CONFIG, help="evaluation dataset config")
    parser.add_argument("--eval-dataset-revision", default=WIKITEXT_REVISION, help="locked evaluation dataset revision")
    parser.add_argument("--eval-dataset-split", default=DEFAULT_EVAL_SPLIT, help="evaluation split")
    parser.add_argument("--shuffle-by-seed", action="store_true", help="M6 only: shuffle calibration samples by seed")
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--ppl-windows", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--group-size", type=int, choices=(64, 128), default=128)
    parser.add_argument("--gpu-memory", default=DEFAULT_MAX_MEMORY["0"], help="per-GPU budget, e.g. 7GiB")
    parser.add_argument("--cpu-memory", default=DEFAULT_MAX_MEMORY["cpu"], help="host budget for offload")
    parser.add_argument("--recipe-prefix", default=DEFAULT_RECIPE_PREFIX, help="recipe name prefix; part of recipe_hash")
    parser.add_argument("--resume-state", default=None, help="internal: continue eval")
    args = parser.parse_args()

    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    if args.resume_state:
        _resume(args, workdir, Path(args.resume_state))
        return

    if args.method is None:
        parser.error("--method is required unless --resume-state is given")

    if args.method == "baseline":
        _measure_baseline(args, workdir)
    elif args.method == "rtn":
        _quantize(args, workdir, "rtn")
    elif args.method == "gptq":
        _quantize(args, workdir, "gptq")
    elif args.method == "awq":
        _quantize(args, workdir, "awq")
    elif args.method == "compare":
        _compare(args, workdir)


if __name__ == "__main__":
    main()
