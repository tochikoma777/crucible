"""Black-box adapter for an already produced artifact."""

from __future__ import annotations

from methods.base import ArtifactRef, MethodMeta, RunContext


class PrebuiltAdapter:
    name = "prebuilt-fp16"
    visibility = "blackbox"
    backend = "prebuilt"
    version = "0.1.0"

    def describe(self, ctx: RunContext) -> MethodMeta:
        return MethodMeta(
            name=self.name,
            visibility=self.visibility,
            backend=self.backend,
            version=self.version,
            description="Reference an existing model directory without quantizing.",
        )

    def produce(self, ctx: RunContext) -> ArtifactRef:
        raise AssertionError("blackbox adapters must not run produce()")
