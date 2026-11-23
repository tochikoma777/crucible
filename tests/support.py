"""Shared fixtures for Crucible tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from core.records import (
    ArtifactRecord,
    Execution,
    Metrics,
    Provenance,
    RunRecord,
    utc_now,
)
from methods.base import ArtifactRef, MethodMeta, RunContext, save_artifact

SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64


def sample_provenance(**overrides: Any) -> Provenance:
    values: dict[str, Any] = {
        "code_commit": "deadbeef",
        "config_hash": SHA_A,
        "env_digest": SHA_B,
        "seed": 7,
        "model_id": "tiny-random",
        "model_revision": "commit-abc123",
        "calibration_manifest": "synthetic://tiny",
        "recipe_hash": SHA_C,
        "adapter_name": "tiny-random-int4-wiring",
        "adapter_version": "0.1.0",
        "visibility": "whitebox",
    }
    values.update(overrides)
    return Provenance(**values)


def sample_record(**overrides: Any) -> RunRecord:
    now = utc_now()
    record = RunRecord(
        run_id="run-1",
        parent_run_id=None,
        created_at=now,
        provenance=sample_provenance(),
        execution=Execution(
            backend="custom",
            stage="quantize",
            status="succeeded",
            started_at=now,
            finished_at=now,
        ),
        metrics=Metrics(),
        artifacts=[
            ArtifactRecord(
                artifact_uri="file:///tmp/artifact.json",
                artifact_sha256=SHA_A,
                size_bytes=12,
                retain_policy="keep",
            )
        ],
    )
    for key, value in overrides.items():
        setattr(record, key, value)
    return record


def sample_context(tmp_path: Path) -> RunContext:
    return RunContext(
        workdir=tmp_path,
        seed=7,
        model_id="tiny-random",
        model_revision="commit-abc123",
        recipe={
            "name": "unit-test",
            "scheme": {"bits": 4},
            "calibration": {"dataset": "synthetic", "samples": 8, "seq_len": 4, "seed": 7},
            "output": {"format": "json", "dir": "artifacts"},
        },
        calibration_manifest="synthetic://tiny",
        backend="custom",
        code_commit="deadbeef",
    )


def make_prebuilt(tmp_path: Path, *, payload: bytes = b'{"weights":[0]}') -> ArtifactRef:
    return save_artifact(
        payload,
        workdir=tmp_path,
        format="json",
        produced_by="fixture",
        visibility="blackbox",
    )


class BlackboxAdapter:
    name = "fixture-prebuilt"
    visibility = "blackbox"
    backend = "prebuilt"
    version = "0.1.0"

    def describe(self, ctx: RunContext) -> MethodMeta:
        return MethodMeta(
            name=self.name,
            visibility=self.visibility,
            backend=self.backend,
            version=self.version,
            description="Prebuilt black-box fixture.",
        )

    def produce(self, ctx: RunContext) -> ArtifactRef:
        raise AssertionError("blackbox adapters must not run produce()")
