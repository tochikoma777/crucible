"""Tiny deterministic model + adapter for CPU wiring smoke tests.

This is NOT a quantization method and produces no quality result. It exists to
prove that the four stages, Run Record persistence, and artifact addressing are
wired together on a machine without a GPU or heavy dependencies.
"""

from __future__ import annotations

import json
import random
from typing import Any

from core.hashing import canonical_json
from methods.base import ArtifactRef, MethodMeta, RunContext, save_artifact

KIND = "tiny-random-wiring"


class TinyRandomModel:
    """Reproducible weights from a seed; no pretrained files involved."""

    def __init__(self, *, seed: int, num_weights: int = 256) -> None:
        self.seed = seed
        self.num_weights = num_weights

    def weights(self) -> list[float]:
        rng = random.Random(self.seed)
        return [round(rng.uniform(-1.0, 1.0), 6) for _ in range(self.num_weights)]


class TinyRandomAdapter:
    """White-box adapter that writes a 4-bit-rounded synthetic artifact."""

    name = "tiny-random-int4-wiring"
    visibility = "whitebox"
    backend = "custom"
    version = "0.1.0"

    def __init__(self, *, num_weights: int = 256) -> None:
        self.num_weights = num_weights

    def describe(self, ctx: RunContext) -> MethodMeta:
        return MethodMeta(
            name=self.name,
            visibility=self.visibility,
            backend=self.backend,
            version=self.version,
            description="Synthetic weights with symmetric rounding; wiring only.",
            extra={"kind": KIND, "num_weights": self.num_weights},
        )

    def _bits(self, ctx: RunContext) -> int:
        scheme = ctx.recipe.get("scheme", {})
        bits = scheme.get("bits", 4) if isinstance(scheme, dict) else 4
        if type(bits) is not int or not 2 <= bits <= 16:
            raise ValueError(f"unsupported bits in recipe: {bits!r}")
        return bits

    def produce(self, ctx: RunContext) -> ArtifactRef:
        bits = self._bits(ctx)
        qmax = 2 ** (bits - 1) - 1
        weights = TinyRandomModel(seed=ctx.seed, num_weights=self.num_weights).weights()
        scale = qmax
        quantized = [max(-qmax, min(qmax, round(weight * scale))) for weight in weights]
        payload: dict[str, Any] = {
            "kind": KIND,
            "model_id": ctx.model_id,
            "model_revision": ctx.model_revision,
            "seed": ctx.seed,
            "bits": bits,
            "scale": scale,
            "num_weights": len(weights),
            "quantized_weights": quantized,
        }
        data = canonical_json(payload).encode("utf-8")
        return save_artifact(
            data,
            workdir=ctx.workdir,
            format="json",
            produced_by=self.name,
            visibility=self.visibility,
        )


def main() -> None:
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Crucible M0 CPU wiring smoke")
    parser.add_argument("--workdir", default="runs/smoke", help="output directory")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--db", default=None, help="RunStore path (default: <workdir>/crucible.db)")
    args = parser.parse_args()

    from core.store import RunStore
    from runners.pipeline import Pipeline, build_context

    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    store = RunStore(args.db or (workdir / "crucible.db"))
    recipe = {
        "name": "tiny-wiring-smoke",
        "stages": ["quantize"],
        "scheme": {"bits": args.bits},
        "calibration": {
            "dataset": "synthetic",
            "samples": args.samples,
            "seq_len": 8,
            "seed": args.seed,
        },
        "output": {"format": "json", "dir": "artifacts"},
    }
    ctx = build_context(
        workdir=workdir,
        recipe=recipe,
        seed=args.seed,
        model_id="tiny-random",
        model_revision=f"local-seed-{args.seed}",
        calibration_manifest="synthetic://tiny",
        backend="custom",
    )
    result = Pipeline(store, TinyRandomAdapter(num_weights=args.samples), ctx).run_all()
    output = {
        "records": [record.to_dict() for record in result.records],
        "comparison": result.comparison,
    }
    print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))
    store.close()


if __name__ == "__main__":
    main()
