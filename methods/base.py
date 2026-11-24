"""L2 contracts: MethodAdapter, RunContext, MethodMeta, ArtifactRef.

The adapter is the single exit for both white-box and black-box methods:
evaluation never branches on how an artifact was produced. Visibility is
recorded in provenance and is the only filter the comparison layer needs.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from core.errors import SchemaError
from core.hashing import sha256_file, sha256_tree, tree_size
from core.records import ARTIFACT_KINDS, ArtifactRecord, VISIBILITIES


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
    """Content-addressed reference; uri points at the cached bytes or tree."""

    uri: str
    format: str
    sha256: str
    size_bytes: int
    produced_by: str
    visibility: str
    kind: str = "file"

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
        if self.kind not in ARTIFACT_KINDS:
            raise SchemaError(f"artifact kind must be one of {ARTIFACT_KINDS}")

    @property
    def path(self) -> Path:
        if not self.uri.startswith("file://"):
            raise SchemaError(f"only file:// artifacts are readable in M0: {self.uri}")
        return Path(self.uri[len("file://") :])

    def exists(self) -> bool:
        path = self.path
        if self.kind == "directory":
            return path.is_dir() and any(path.iterdir())
        return path.is_file()

    @property
    def is_content_addressed(self) -> bool:
        if self.kind == "directory":
            return self.path.name == self.sha256
        return self.path.name == f"{self.sha256}.{self.format}"

    def to_record(self, *, retain_policy: str = "keep") -> ArtifactRecord:
        return ArtifactRecord(
            artifact_uri=self.uri,
            artifact_sha256=self.sha256,
            size_bytes=self.size_bytes,
            retain_policy=retain_policy,
            artifact_format=self.format,
            artifact_kind=self.kind,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "uri": self.uri,
            "format": self.format,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "produced_by": self.produced_by,
            "visibility": self.visibility,
            "kind": self.kind,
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


def save_artifact_dir(
    source: Path | str,
    *,
    workdir: Path | str,
    format: str,
    produced_by: str,
    visibility: str,
) -> ArtifactRef:
    """Move a produced directory under its tree digest.

    ``source`` is consumed: it is renamed to ``artifacts/<sha256>`` when the
    digest is new, or removed when an identical tree is already cached. Callers
    must treat it as a temporary output directory.
    """
    source = Path(source)
    if not source.is_dir():
        raise SchemaError(f"artifact directory does not exist: {source}")
    digest = sha256_tree(source)
    directory = Path(workdir) / "artifacts"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / digest
    if target.exists():
        if sha256_tree(target) != digest:
            raise SchemaError(f"artifact tree collision at {target}")
        shutil.rmtree(source)
    else:
        try:
            source.replace(target)
        except OSError:
            shutil.copytree(source, target)
            shutil.rmtree(source)
    ref = ArtifactRef(
        uri=target.resolve().as_uri(),
        format=format,
        sha256=digest,
        size_bytes=tree_size(target),
        produced_by=produced_by,
        visibility=visibility,
        kind="directory",
    )
    ref.validate()
    return ref


def reference_artifact_dir(
    path: Path | str,
    *,
    format: str,
    produced_by: str,
    visibility: str,
) -> ArtifactRef:
    """Reference an existing directory (for example an HF snapshot) in place."""
    path = Path(path)
    if not path.is_dir():
        raise SchemaError(f"artifact directory does not exist: {path}")
    digest = sha256_tree(path)
    ref = ArtifactRef(
        uri=path.resolve().as_uri(),
        format=format,
        sha256=digest,
        size_bytes=tree_size(path),
        produced_by=produced_by,
        visibility=visibility,
        kind="directory",
    )
    ref.validate()
    return ref
