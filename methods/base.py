"""L2 contracts: MethodAdapter, RunContext, MethodMeta, ArtifactRef.

The adapter is the single exit for both white-box and black-box methods:
evaluation never branches on how an artifact was produced. Visibility is
recorded in provenance and is the only filter the comparison layer needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from core.errors import SchemaError
from core.hashing import sha256_file
from core.records import ArtifactRecord, VISIBILITIES


@dataclass(frozen=True)
class RunContext:
    """Everything a method may read; no hidden globals."""

    workdir: Path
    seed: int
    model_id: str
    model_revision: str
    recipe: dict[str, Any]
    calibration_manifest: str | None = None
    backend: str = "custom"
    code_commit: str = ""
    env_extra: dict[str, Any] | None = None

    @property
    def artifacts_dir(self) -> Path:
        return self.workdir / "artifacts"


@dataclass(frozen=True)
class MethodMeta:
    name: str
    visibility: str
    backend: str
    version: str = "0.1.0"
    description: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.name:
            raise SchemaError("method name must not be empty")
        if self.visibility not in VISIBILITIES:
            raise SchemaError(f"visibility must be one of {VISIBILITIES}")
        if not self.backend:
            raise SchemaError("backend must not be empty")
        if not self.version:
            raise SchemaError("adapter version must not be empty")


@dataclass(frozen=True)
class ArtifactRef:
    """Content-addressed reference; uri points at the cached bytes."""

    uri: str
    format: str
    sha256: str
    size_bytes: int
    produced_by: str
    visibility: str

    def validate(self) -> None:
        if not self.uri:
            raise SchemaError("artifact uri must not be empty")
        if not self.format:
            raise SchemaError("artifact format must not be empty")
        if len(self.sha256) != 64:
            raise SchemaError("artifact sha256 must be a hex sha256")
        if type(self.size_bytes) is not int or self.size_bytes < 0:
            raise SchemaError("artifact size_bytes must be a non-negative int")
        if self.visibility not in VISIBILITIES:
            raise SchemaError(f"artifact visibility must be one of {VISIBILITIES}")

    @property
    def path(self) -> Path:
        if not self.uri.startswith("file://"):
            raise SchemaError(f"only file:// artifacts are readable in M0: {self.uri}")
        return Path(self.uri[len("file://") :])

    @property
    def is_content_addressed(self) -> bool:
        return self.path.name == f"{self.sha256}.{self.format}"

    def to_record(self, *, retain_policy: str = "keep") -> ArtifactRecord:
        return ArtifactRecord(
            artifact_uri=self.uri,
            artifact_sha256=self.sha256,
            size_bytes=self.size_bytes,
            retain_policy=retain_policy,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "uri": self.uri,
            "format": self.format,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "produced_by": self.produced_by,
            "visibility": self.visibility,
        }


@runtime_checkable
class MethodAdapter(Protocol):
    """Minimal contract every method (white or black box) implements."""

    name: str
    visibility: str
    backend: str

    def describe(self, ctx: RunContext) -> MethodMeta: ...

    def produce(self, ctx: RunContext) -> ArtifactRef: ...


def save_artifact(
    data: bytes,
    *,
    workdir: Path | str,
    format: str,
    produced_by: str,
    visibility: str,
) -> ArtifactRef:
    """Write bytes under their content hash and return the reference.

    Rerunning the same recipe over the same inputs lands on the same path and
    digest, which is what makes the produce step idempotent.
    """
    from core.hashing import sha256_bytes

    directory = Path(workdir) / "artifacts"
    directory.mkdir(parents=True, exist_ok=True)
    digest = sha256_bytes(data)
    path = directory / f"{digest}.{format}"
    if path.exists():
        if sha256_file(path) != digest:
            raise SchemaError(f"artifact cache collision at {path}")
    else:
        path.write_bytes(data)
    ref = ArtifactRef(
        uri=path.resolve().as_uri(),
        format=format,
        sha256=digest,
        size_bytes=len(data),
        produced_by=produced_by,
        visibility=visibility,
    )
    ref.validate()
    return ref
