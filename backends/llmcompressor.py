"""L2 adapter: llmcompressor W4A16 weight-only quantization (RTN).

The module stays importable without torch; heavy imports happen in ``produce``
so the stdlib test suite can describe the adapter on a CPU-only machine.
"""

from __future__ import annotations

import gc
import json
import tempfile
from pathlib import Path
from typing import Any

from methods.base import ArtifactRef, MethodMeta, RunContext, save_artifact_dir

WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"


class LlmCompressorW4A16:
    name = "llmcompressor-w4a16-rtn"
    visibility = "whitebox"
    backend = "llmcompressor"
    version = "0.1.0"

    def describe(self, ctx: RunContext) -> MethodMeta:
        return MethodMeta(
            name=self.name,
            visibility=self.visibility,
            backend=self.backend,
            version=self.version,
            description="compressed-tensors W4A16, RTN, group_size=128.",
            extra={
                "scheme": "W4A16",
                "algorithm": "rtn",
                "group_size": 128,
                "library": _library_versions(),
            },
        )

    def produce(self, ctx: RunContext) -> ArtifactRef:
        import torch
        from datasets import load_dataset
        from llmcompressor import oneshot
        from llmcompressor.modifiers.quantization import QuantizationModifier
        from transformers import AutoModelForCausalLM, AutoTokenizer

        scheme = ctx.recipe.get("scheme", {})
        bits = scheme.get("bits", 4)
        if bits != 4:
            raise ValueError(f"this adapter only implements W4A16, got bits={bits!r}")
        calibration = ctx.recipe.get("calibration", {})
        if not isinstance(calibration, dict):
            raise ValueError("recipe.calibration must be a mapping")

        dataset = load_dataset(
            calibration.get("dataset", "Salesforce/wikitext"),
            calibration.get("config", "wikitext-2-raw-v1"),
            split=calibration.get("split", "train"),
            revision=calibration.get("revision", WIKITEXT_REVISION),
        )

        torch.cuda.empty_cache()
        model = AutoModelForCausalLM.from_pretrained(
            ctx.model_id,
            revision=ctx.model_revision,
            dtype="auto",
            device_map="cuda:0",
            low_cpu_mem_usage=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            ctx.model_id, revision=ctx.model_revision
        )
        target = _decoder_layer_name(model)
        modifier = QuantizationModifier(
            targets="Linear",
            scheme="W4A16",
            ignore=["lm_head"],
        )

        ctx.artifacts_dir.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(prefix=".quantize-", dir=ctx.artifacts_dir)
        )
        oneshot(
            model=model,
            dataset=dataset,
            recipe=modifier,
            tokenizer=tokenizer,
            num_calibration_samples=int(calibration.get("samples", 128)),
            max_seq_length=int(calibration.get("seq_len", 512)),
            shuffle_calibration_samples=False,
            pipeline="sequential",
            sequential_targets=[target] if target else None,
            sequential_offload_device="cpu",
            output_dir=str(staging),
        )
        (staging / "crucible_quant_meta.json").write_text(
            json.dumps(
                {
                    "adapter": self.name,
                    "backend": self.backend,
                    "scheme": "W4A16",
                    "algorithm": "rtn",
                    "group_size": 128,
                    "ignore": ["lm_head"],
                    "calibration": {
                        "dataset": calibration.get(
                            "dataset", "Salesforce/wikitext"
                        ),
                        "config": calibration.get(
                            "config", "wikitext-2-raw-v1"
                        ),
                        "split": calibration.get("split", "train"),
                        "revision": calibration.get(
                            "revision", WIKITEXT_REVISION
                        ),
                        "samples": int(calibration.get("samples", 128)),
                        "seq_len": int(calibration.get("seq_len", 512)),
                        "seed": ctx.seed,
                    },
                    "library": _library_versions(),
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        ref = save_artifact_dir(
            staging,
            workdir=ctx.workdir,
            format="compressed-tensors",
            produced_by=self.name,
            visibility=self.visibility,
        )
        # Release the in-memory model and the llmcompressor session before the
        # evaluate stage loads the artifact; otherwise both compete for VRAM.
        del model
        try:
            from llmcompressor.core import reset_session

            reset_session()
        except Exception:
            pass
        gc.collect()
        torch.cuda.empty_cache()
        return ref


def _decoder_layer_name(model: Any) -> str | None:
    layers = getattr(getattr(model, "model", None), "layers", None)
    if not layers:
        return None
    return type(layers[0]).__name__


def _library_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for module in ("torch", "transformers", "llmcompressor", "compressed_tensors"):
        try:
            versions[module] = __import__(module).__version__
        except Exception:
            continue
    return versions
