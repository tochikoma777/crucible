"""Run Record schema: the core asset of the bench (design doc §3.4).

Layout is fixed from the first line of code:

    identity    run_id / parent_run_id / created_at
    provenance  code_commit / config_hash / env_digest / seed / model_* /
                calibration_manifest / recipe_hash / adapter_* / visibility
    execution   backend / stage / status / started_at / finished_at
    metrics     quality{} / efficiency{} / diagnostic{}  (never merged)
    artifacts   list of ArtifactRecord

Failed and interrupted runs are first-class records and are never deleted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from core.errors import SchemaError
from core.hashing import sha256_text

STAGES: tuple[str, ...] = ("quantize", "validate", "evaluate", "compare")
STATUSES: tuple[str, ...] = ("succeeded", "failed", "interrupted")
VISIBILITIES: tuple[str, ...] = ("whitebox", "blackbox")
ARTIFACT_KINDS: tuple[str, ...] = ("file", "directory")
FLOATING_REVISIONS = frozenset({"main", "master", "latest", "head"})
_RECORD_KEYS = frozenset(
    {"run_id", "parent_run_id", "created_at", "provenance", "execution", "metrics", "artifacts"}
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def new_run_id(
    *,
    stage: str,
    config_hash: str,
    started_at: str,
    adapter_name: str,
    parent_run_id: str | None,
) -> str:
    """Deterministic id for one stage execution.

    Identical inputs yield the same id, which keeps reruns comparable without
    hiding that timestamps differ. The store still rejects conflicting payloads.
    """
    return sha256_text(
        "\x1f".join(
            [stage, config_hash, started_at, adapter_name, parent_run_id or ""]
        )
    )[:24]


def _require_text(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SchemaError(f"{field_name} must be a non-empty string")
    return value


def _require_mapping(value: Any, field_name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SchemaError(f"{field_name} must be an object")
    return value


@dataclass
class ArtifactRecord:
    artifact_uri: str
    artifact_sha256: str
    size_bytes: int
    retain_policy: str
    artifact_format: str = ""
    artifact_kind: str = "file"

    def validate(self) -> None:
        _require_text(self.artifact_uri, "artifacts.artifact_uri")
        _require_text(self.artifact_sha256, "artifacts.artifact_sha256")
        if len(self.artifact_sha256) != 64 or not all(
            c in "0123456789abcdef" for c in self.artifact_sha256
        ):
            raise SchemaError("artifacts.artifact_sha256 must be a hex sha256")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise SchemaError("artifacts.size_bytes must be an int")
        if self.size_bytes < 0:
            raise SchemaError("artifacts.size_bytes must be >= 0")
        _require_text(self.retain_policy, "artifacts.retain_policy")
        if not isinstance(self.artifact_format, str):
            raise SchemaError("artifacts.artifact_format must be a string")
        if self.artifact_kind not in ARTIFACT_KINDS:
            raise SchemaError(f"artifacts.artifact_kind must be one of {ARTIFACT_KINDS}")
        if self.artifact_kind == "directory" and not self.artifact_format.strip():
            raise SchemaError("directory artifacts require artifact_format")

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_uri": self.artifact_uri,
            "artifact_sha256": self.artifact_sha256,
            "size_bytes": self.size_bytes,
            "retain_policy": self.retain_policy,
            "artifact_format": self.artifact_format,
            "artifact_kind": self.artifact_kind,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArtifactRecord:
        _require_mapping(data, "artifacts[]")
        try:
            return cls(
                artifact_uri=data["artifact_uri"],
                artifact_sha256=data["artifact_sha256"],
                size_bytes=data["size_bytes"],
                retain_policy=data["retain_policy"],
                artifact_format=data.get("artifact_format", ""),
                artifact_kind=data.get("artifact_kind", "file"),
            )
        except KeyError as exc:
            raise SchemaError(f"artifacts[] missing {exc.args[0]}") from exc


@dataclass
class Provenance:
    code_commit: str
    config_hash: str
    env_digest: str
    seed: int
    model_id: str
    model_revision: str
    calibration_manifest: str | None
    recipe_hash: str
    adapter_name: str
    adapter_version: str
    visibility: str

    def validate(self) -> None:
        # code_commit may be "" before the first commit; presence is required,
        # an empty value is recorded as-is rather than invented.
        if not isinstance(self.code_commit, str):
            raise SchemaError("provenance.code_commit must be a string")
        for name in ("config_hash", "env_digest", "recipe_hash"):
            value = getattr(self, name)
            _require_text(value, f"provenance.{name}")
            if len(value) != 64:
                raise SchemaError(f"provenance.{name} must be a sha256 hex digest")
        if type(self.seed) is not int:
            raise SchemaError("provenance.seed must be an int")
        _require_text(self.model_id, "provenance.model_id")
        _require_text(self.model_revision, "provenance.model_revision")
        if self.model_revision.strip().lower() in FLOATING_REVISIONS:
            raise SchemaError(
                "provenance.model_revision must pin a commit, not a floating ref"
            )
        if self.calibration_manifest is not None and not isinstance(
            self.calibration_manifest, str
        ):
            raise SchemaError("provenance.calibration_manifest must be a string or null")
        _require_text(self.adapter_name, "provenance.adapter_name")
        _require_text(self.adapter_version, "provenance.adapter_version")
        if self.visibility not in VISIBILITIES:
            raise SchemaError(
                f"provenance.visibility must be one of {VISIBILITIES}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "code_commit": self.code_commit,
            "config_hash": self.config_hash,
            "env_digest": self.env_digest,
            "seed": self.seed,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "calibration_manifest": self.calibration_manifest,
            "recipe_hash": self.recipe_hash,
            "adapter_name": self.adapter_name,
            "adapter_version": self.adapter_version,
            "visibility": self.visibility,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Provenance:
        _require_mapping(data, "provenance")
        try:
            return cls(**{key: data[key] for key in cls.__dataclass_fields__})
        except KeyError as exc:
            raise SchemaError(f"provenance missing {exc.args[0]}") from exc


@dataclass
class Execution:
    backend: str
    stage: str
    status: str
    started_at: str
    finished_at: str | None = None

    def validate(self) -> None:
        _require_text(self.backend, "execution.backend")
        if self.stage not in STAGES:
            raise SchemaError(f"execution.stage must be one of {STAGES}")
        if self.status not in STATUSES:
            raise SchemaError(f"execution.status must be one of {STATUSES}")
        _require_text(self.started_at, "execution.started_at")
        if self.finished_at is not None:
            _require_text(self.finished_at, "execution.finished_at")

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "stage": self.stage,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Execution:
        _require_mapping(data, "execution")
        try:
            return cls(**{key: data[key] for key in cls.__dataclass_fields__})
        except KeyError as exc:
            raise SchemaError(f"execution missing {exc.args[0]}") from exc


@dataclass
class Metrics:
    quality: dict[str, Any] = field(default_factory=dict)
    efficiency: dict[str, Any] = field(default_factory=dict)
    diagnostic: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        for name in ("quality", "efficiency", "diagnostic"):
            _require_mapping(getattr(self, name), f"metrics.{name}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "quality": dict(self.quality),
            "efficiency": dict(self.efficiency),
            "diagnostic": dict(self.diagnostic),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Metrics:
        _require_mapping(data, "metrics")
        unknown = set(data) - {"quality", "efficiency", "diagnostic"}
        if unknown:
            raise SchemaError(f"metrics has unknown keys: {sorted(unknown)}")
        return cls(
            quality=dict(data.get("quality", {})),
            efficiency=dict(data.get("efficiency", {})),
            diagnostic=dict(data.get("diagnostic", {})),
        )


@dataclass
class RunRecord:
    run_id: str
    parent_run_id: str | None
    created_at: str
    provenance: Provenance
    execution: Execution
    metrics: Metrics = field(default_factory=Metrics)
    artifacts: list[ArtifactRecord] = field(default_factory=list)

    def validate(self) -> None:
        _require_text(self.run_id, "run_id")
        if self.parent_run_id is not None and not isinstance(self.parent_run_id, str):
            raise SchemaError("parent_run_id must be a string or null")
        _require_text(self.created_at, "created_at")
        if not isinstance(self.provenance, Provenance):
            raise SchemaError("provenance must be a Provenance")
        if not isinstance(self.execution, Execution):
            raise SchemaError("execution must be an Execution")
        if not isinstance(self.metrics, Metrics):
            raise SchemaError("metrics must be a Metrics")
        self.provenance.validate()
        self.execution.validate()
        self.metrics.validate()
        if not isinstance(self.artifacts, list):
            raise SchemaError("artifacts must be a list")
        seen: set[str] = set()
        for artifact in self.artifacts:
            if not isinstance(artifact, ArtifactRecord):
                raise SchemaError("artifacts entries must be ArtifactRecord")
            artifact.validate()
            if artifact.artifact_sha256 in seen:
                raise SchemaError("duplicate artifact_sha256 within one run")
            seen.add(artifact.artifact_sha256)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "parent_run_id": self.parent_run_id,
            "created_at": self.created_at,
            "provenance": self.provenance.to_dict(),
            "execution": self.execution.to_dict(),
            "metrics": self.metrics.to_dict(),
            "artifacts": [artifact.to_dict() for artifact in self.artifacts],
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(
            self.to_dict(), ensure_ascii=False, indent=indent, sort_keys=True
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunRecord:
        _require_mapping(data, "run record")
        unknown = set(data) - _RECORD_KEYS
        if unknown:
            raise SchemaError(f"run record has unknown keys: {sorted(unknown)}")
        for name in ("run_id", "created_at", "provenance", "execution"):
            if name not in data:
                raise SchemaError(f"run record missing {name}")
        record = cls(
            run_id=data["run_id"],
            parent_run_id=data.get("parent_run_id"),
            created_at=data["created_at"],
            provenance=Provenance.from_dict(data["provenance"]),
            execution=Execution.from_dict(data["execution"]),
            metrics=Metrics.from_dict(data.get("metrics", {})),
            artifacts=[
                ArtifactRecord.from_dict(item)
                for item in data.get("artifacts", [])
            ],
        )
        record.validate()
        return record

    @classmethod
    def from_json(cls, text: str) -> RunRecord:
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SchemaError(f"invalid run record JSON: {exc}") from exc
        return cls.from_dict(payload)
