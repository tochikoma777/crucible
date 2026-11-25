"""Minimal white-box plugin example: one file is a complete contribution.

Copy this file, rename ``ExamplePluginAdapter`` / ``RECIPE`` / ``KIND``, and add
a smoke test (see ``tests/test_plugin_template.py``). The adapter implements the
unchanged ``MethodAdapter`` protocol: ``describe`` returns ``MethodMeta`` and
``produce`` returns a content-addressed ``ArtifactRef``. It uses only the
stdlib so the example runs on any machine that can run Crucible itself.

Run the example end-to-end:

    python3 -m ci.plugin_template.example_adapter --workdir runs/plugin-smoke

The synthetic weights are NOT a quantization method and produce no quality
claim; the example only proves a third-party method can join the four-stage
pipeline without touching L4 schema or the adapter contract.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from core.hashing import canonical_json
from methods.base import ArtifactRef, MethodMeta, RunContext, save_artifact

KIND = "example-plugin-int4"
RECIPE: dict[str, Any] = {
    "name": "plugin-example",
    "stages": ["quantize", "validate", "evaluate", "compare"],
    "scheme": {"bits": 4},
    "calibration": {
        "dataset": "synthetic",
        "samples": 64,
        "seq_len": 8,
        "seed": 7,
    },
    "output": {"format": "json", "dir": "artifacts"},
}


class ExamplePluginAdapter:
    name = "example-plugin-int4"
    visibility = "whitebox"
    backend = "custom"
    version = "0.1.0"

    def __init__(self, *, num_weights: int = 64) -> None:
        self.num_weights = num_weights

    def describe(self, ctx: RunContext) -> MethodMeta:
        return MethodMeta(
            name=self.name,
            visibility=self.visibility,
            backend=self.backend,
            version=self.version,
            description="Example third-party adapter: deterministic synthetic weights.",
            extra={"kind": KIND, "num_weights": self.num_weights},
        )

    def _bits(self, ctx: RunContext) -> int:
        scheme = ctx.recipe.get("scheme", {})
        bits = scheme.get("bits", 4) if isinstance(scheme, dict) else 4
        if type(bits) is not int or not 2 <= bits <= 16:
            raise ValueError(f"unsupported bits in recipe: {bits!r}")
        return bits

    def produce(self, ctx: RunContext) -> ArtifactRef:
        """Emit a deterministic, content-addressed artifact (no hidden globals)."""
        bits = self._bits(ctx)
        qmax = 2 ** (bits - 1) - 1
        digest = hashlib.sha256(f"{ctx.seed}:{ctx.model_id}".encode("utf-8")).digest()
        quantized = [byte % (2 * qmax + 1) - qmax for byte in digest[: self.num_weights]]
        payload: dict[str, Any] = {
            "kind": KIND,
            "model_id": ctx.model_id,
            "model_revision": ctx.model_revision,
            "seed": ctx.seed,
            "bits": bits,
            "num_weights": len(quantized),
            "quantized_weights": quantized,
        }
        return save_artifact(
            canonical_json(payload).encode("utf-8"),
            workdir=ctx.workdir,
            format="json",
            produced_by=self.name,
            visibility=self.visibility,
        )


def main() -> None:
    import argparse
    from pathlib import Path

    from core.store import RunStore
    from runners.pipeline import Pipeline, build_context

    parser = argparse.ArgumentParser(description="Crucible plugin template smoke")
    parser.add_argument("--workdir", default="runs/plugin-smoke")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--samples", type=int, default=64)
    args = parser.parse_args()

    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    store = RunStore(workdir / "crucible.db")
    recipe = dict(RECIPE)
    recipe["calibration"] = dict(RECIPE["calibration"], seed=args.seed)
    ctx = build_context(
        workdir=workdir,
        recipe=recipe,
        seed=args.seed,
        model_id="tiny-random",
        model_revision=f"local-seed-{args.seed}",
        calibration_manifest="synthetic://tiny",
        backend="custom",
    )
    result = Pipeline(
        store, ExamplePluginAdapter(num_weights=args.samples), ctx
    ).run_all()
    print(
        json.dumps(
            {
                "records": [record.to_dict() for record in result.records],
                "comparison": result.comparison,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    store.close()


if __name__ == "__main__":
    main()
