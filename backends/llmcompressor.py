"""L2 adapter: llmcompressor W4A16 weight-only quantization (RTN, GPTQ or AWQ).

The module stays importable without torch; heavy imports happen in ``produce``
so the stdlib test suite can describe the adapter on a CPU-only machine.

``LlmCompressorW4A16(algorithm="gptq")`` is the same weight-only W4A16
group_size=128 scheme produced with llmcompressor's GPTQModifier instead of the
default round-to-nearest QuantizationModifier. ``algorithm="awq"`` uses the
activation-driven AWQ transform plus a W4A16_ASYM quantization modifier (the
0.15 split recipe); llmcompressor 0.15 no longer exposes a single AWQModifier
that quantizes on its own. The adapter name embeds the algorithm so RTN, GPTQ
and AWQ get distinct config hashes and run records.
"""

from __future__ import annotations

import gc
import json
import tempfile
from pathlib import Path
from typing import Any

from methods.base import ArtifactRef, MethodMeta, RunContext, save_artifact_dir

WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"

ALGORITHMS = ("rtn", "gptq", "awq")


def _config_groups(group_size: int, symmetric: bool = True) -> dict[str, Any]:
    """config_groups for a non-preset group size (e.g. 64 instead of 128)."""
    return {
        "group_0": {
            "targets": ["Linear"],
            "input_activations": None,
            "output_activations": None,
            "weights": {
                "num_bits": 4,
                "type": "int",
                "symmetric": symmetric,
                "strategy": "group",
                "group_size": group_size,
            },
        }
    }


class LlmCompressorW4A16:
    visibility = "whitebox"
    backend = "llmcompressor"
    version = "0.1.0"

    def __init__(self, algorithm: str = "rtn", group_size: int = 128) -> None:
        if algorithm not in ALGORITHMS:
            raise ValueError(f"unsupported algorithm: {algorithm!r}")
        if group_size not in (64, 128):
            raise ValueError(f"unsupported group_size: {group_size!r}")
        self.algorithm = algorithm
        self.group_size = group_size
        base = f"llmcompressor-w4a16-{algorithm}"
        self.name = base if group_size == 128 else f"{base}-g{group_size}"

    @property
    def scheme_name(self) -> str:
        """AWQ is asymmetric in llmcompressor's 0.15 recipe; RTN/GPTQ are symmetric."""
        return "W4A16_ASYM" if self.algorithm == "awq" else "W4A16"

    def describe(self, ctx: RunContext) -> MethodMeta:
        return MethodMeta(
            name=self.name,
            visibility=self.visibility,
            backend=self.backend,
            version=self.version,
            description=(
                f"compressed-tensors {self.scheme_name}, {self.algorithm.upper()}, "
                f"group_size={self.group_size}."
            ),
            extra={
                "scheme": self.scheme_name,
                "algorithm": self.algorithm,
                "group_size": self.group_size,
                "library": _library_versions(),
            },
        )

    def produce(self, ctx: RunContext) -> ArtifactRef:
        import torch
        from datasets import load_dataset
        from llmcompressor import oneshot
        from llmcompressor.modifiers.quantization import (
            GPTQModifier,
            QuantizationModifier,
        )
        from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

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

        # M6-only protocol: seed drives the calibration sample order. Default
        # OFF so M0-M5 runs reproduce byte-identically. We shuffle ourselves
        # and keep shuffle_calibration_samples=False because llmcompressor's
        # RandomSampler feeds float indices into embedding on this build.
        if bool(calibration.get("shuffle_calibration_by_seed", False)):
            import random

            rng = random.Random(ctx.seed)
            order = list(range(len(dataset)))
            rng.shuffle(order)
            dataset = dataset.select(order)
            set_seed(ctx.seed)
        torch.cuda.empty_cache()
        # A non-default budget (e.g. 7B on an 8 GiB card) enables accelerate
        # offload; llmcompressor converts such a model to CT offload in oneshot.
        load_kwargs: dict[str, Any] = {}
        device_map = ctx.recipe.get("device_map") or {}
        budget = device_map.get("max_memory")
        if budget:
            load_kwargs.update(
                device_map="auto",
                max_memory={
                    (int(key) if key.isdigit() else key): value
                    for key, value in budget.items()
                },
            )
        else:
            load_kwargs["device_map"] = "cuda:0"
        model = AutoModelForCausalLM.from_pretrained(
            ctx.model_id,
            revision=ctx.model_revision,
            dtype="auto",
            low_cpu_mem_usage=True,
            **load_kwargs,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            ctx.model_id, revision=ctx.model_revision
        )
        target = _decoder_layer_name(model)
        common = {"ignore": ["lm_head"]}
        if self.algorithm == "awq":
            # 0.15 splits AWQ into an activation-driven transform (channel
            # scaling) plus a quantization modifier; the transform alone does
            # not produce a compressed checkpoint. Qwen2 mappings resolve from
            # the model class via AWQ_MAPPING_REGISTRY.
            from llmcompressor.modifiers.transform import AWQModifier

            if self.group_size == 128:
                quant = QuantizationModifier(
                    targets="Linear", scheme=self.scheme_name, **common
                )
            else:
                quant = QuantizationModifier(
                    config_groups=_config_groups(self.group_size, symmetric=False),
                    **common,
                )
            modifier: Any = [AWQModifier(), quant]
        elif self.group_size == 128:
            scheme: Any = "W4A16"
            if self.algorithm == "gptq":
                modifier = GPTQModifier(targets="Linear", scheme=scheme, **common)
            else:
                modifier = QuantizationModifier(targets="Linear", scheme=scheme, **common)
        else:
            config_groups = _config_groups(self.group_size)
            if self.algorithm == "gptq":
                modifier = GPTQModifier(config_groups=config_groups, **common)
            else:
                modifier = QuantizationModifier(config_groups=config_groups, **common)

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
                    "scheme": self.scheme_name,
                    "algorithm": self.algorithm,
                    "group_size": self.group_size,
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
