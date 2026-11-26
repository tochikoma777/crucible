"""L3: the four-stage pipeline.

    quantize -> validate -> evaluate -> compare

Black-box methods skip quantize and enter at validate with an existing
ArtifactRef. Every stage, including failures and interrupts, persists a
Run Record before returning control to the caller.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from core.errors import CrucibleError, SchemaError
from core.hashing import (
    compute_env_digest,
    config_hash,
    detect_code_commit,
    recipe_hash,
    sha256_file,
    sha256_tree,
    tree_size,
)
from core.records import (
    ArtifactRecord,
    Execution,
    Metrics,
    Provenance,
    RunRecord,
    new_run_id,
    utc_now,
)
from core.store import RunStore
from eval.recovery import recovery_for_quality
from methods.base import ArtifactRef, MethodAdapter, MethodMeta, RunContext

KNOWN_ARTIFACT_FORMATS = frozenset(
    {"json", "safetensors", "compressed-tensors", "gguf"}
)


class StageError(CrucibleError):
    """A pipeline stage cannot run as requested (for example blackbox quantize)."""


class ArtifactValidationError(CrucibleError):
    """The artifact does not satisfy format, digest, or size checks."""


class Evaluator(Protocol):
    """Optional quality/efficiency hook used by the evaluate stage."""

    def evaluate(self, artifact: ArtifactRef, ctx: RunContext) -> Metrics: ...


@runtime_checkable
class ArtifactValidator(Protocol):
    """Optional backend-specific check, e.g. "can the target runtime load this?".

    Returns named booleans that are merged into the validate record. Raising is
    recorded as a failed ``backend_loadable`` check, never silently dropped.
    """

    def __call__(self, artifact: ArtifactRef, ctx: RunContext) -> dict[str, bool]: ...


@dataclass
class StageOutcome:
    record: RunRecord
    artifact: ArtifactRef | None = None
    payload: dict[str, Any] | None = None


@dataclass
class PipelineResult:
    records: list[RunRecord] = field(default_factory=list)
    comparison: dict[str, Any] = field(default_factory=dict)

    @property
    def run_ids(self) -> list[str]:
        return [record.run_id for record in self.records]


class Pipeline:
    def __init__(
        self,
        store: RunStore,
        adapter: MethodAdapter,
        ctx: RunContext,
        *,
        retain_policy: str = "keep",
        evaluator: Evaluator | None = None,
        validator: ArtifactValidator | None = None,
    ) -> None:
        self.store = store
        self.adapter = adapter
        self.ctx = ctx
        self.retain_policy = retain_policy
        self.evaluator = evaluator
        self.validator = validator
        self.meta: MethodMeta = adapter.describe(ctx)
        self.meta.validate()
        self._provenance = self._build_provenance()

    # -- provenance / records ---------------------------------------------
    def _build_provenance(self) -> Provenance:
        ctx = self.ctx
        return Provenance(
            code_commit=ctx.code_commit or detect_code_commit(),
            config_hash=config_hash(
                ctx.recipe,
                seed=ctx.seed,
                model_id=ctx.model_id,
                model_revision=ctx.model_revision,
                backend=self.meta.backend,
                adapter_name=self.meta.name,
                adapter_version=self.meta.version,
            ),
            env_digest=compute_env_digest(ctx.env_extra),
            seed=ctx.seed,
            model_id=ctx.model_id,
            model_revision=ctx.model_revision,
            calibration_manifest=ctx.calibration_manifest,
            recipe_hash=recipe_hash(ctx.recipe),
            adapter_name=self.meta.name,
            adapter_version=self.meta.version,
            visibility=self.meta.visibility,
        )

    def _record(
        self,
        *,
        stage: str,
        started_at: str,
        status: str,
        parent_run_id: str | None,
        artifacts: list[ArtifactRecord] | None = None,
        metrics: Metrics | None = None,
    ) -> RunRecord:
        record = RunRecord(
            run_id=new_run_id(
                stage=stage,
                config_hash=self._provenance.config_hash,
                started_at=started_at,
                adapter_name=self.meta.name,
                parent_run_id=parent_run_id,
            ),
            parent_run_id=parent_run_id,
            created_at=started_at,
            provenance=self._provenance,
            execution=Execution(
                backend=self.meta.backend,
                stage=stage,
                status=status,
                started_at=started_at,
                finished_at=utc_now(),
            ),
            metrics=metrics or Metrics(),
            artifacts=artifacts or [],
        )
        return record

    @staticmethod
    def _error_metrics(exc: BaseException) -> Metrics:
        return Metrics(
            diagnostic={
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                }
            }
        )

    def _save_failure(
        self,
        *,
        stage: str,
        started_at: str,
        parent_run_id: str | None,
        exc: BaseException,
    ) -> None:
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        record = self._record(
            stage=stage,
            started_at=started_at,
            status=status,
            parent_run_id=parent_run_id,
            metrics=self._error_metrics(exc),
        )
        self.store.save(record)

    # -- stages ------------------------------------------------------------
    def quantize(self, *, parent_run_id: str | None = None) -> StageOutcome:
        if self.meta.visibility == "blackbox":
            raise StageError(
                "blackbox methods have no quantize stage; supply a prebuilt artifact"
            )
        started = utc_now()
        timer = time.perf_counter()
        try:
            ref = self.adapter.produce(self.ctx)
            ref.validate()
            if not ref.exists():
                raise ArtifactValidationError(
                    f"produce returned a missing artifact: {ref.uri}"
                )
            record = self._record(
                stage="quantize",
                started_at=started,
                status="succeeded",
                parent_run_id=parent_run_id,
                artifacts=[ref.to_record(retain_policy=self.retain_policy)],
                metrics=Metrics(
                    efficiency={
                        "elapsed_seconds": round(time.perf_counter() - timer, 3)
                    },
                    diagnostic={
                        "artifact": {
                            "format": ref.format,
                            "kind": ref.kind,
                            "content_addressed": ref.is_content_addressed,
                        }
                    },
                ),
            )
        except KeyboardInterrupt as exc:
            self._save_failure(
                stage="quantize",
                started_at=started,
                parent_run_id=parent_run_id,
                exc=exc,
            )
            raise
        except Exception as exc:
            self._save_failure(
                stage="quantize",
                started_at=started,
                parent_run_id=parent_run_id,
                exc=exc,
            )
            raise
        self.store.save(record)
        return StageOutcome(record=record, artifact=ref)

    def validate(
        self, artifact: ArtifactRef, *, parent_run_id: str | None = None
    ) -> StageOutcome:
        started = utc_now()
        checks: dict[str, bool] = {}
        backend_error: dict[str, str] | None = None
        try:
            checks["format_supported"] = artifact.format in KNOWN_ARTIFACT_FORMATS
            path = artifact.path
            checks["readable"] = artifact.exists()
            if artifact.kind == "directory":
                checks["sha256_match"] = (
                    checks["readable"] and sha256_tree(path) == artifact.sha256
                )
                checks["size_match"] = (
                    checks["readable"] and tree_size(path) == artifact.size_bytes
                )
            else:
                checks["sha256_match"] = (
                    checks["readable"] and sha256_file(path) == artifact.sha256
                )
                checks["size_match"] = (
                    checks["readable"] and path.stat().st_size == artifact.size_bytes
                )
            # a digest mismatch means the bytes are not the referenced artifact: never load it
            if (
                self.validator is not None
                and checks["format_supported"]
                and checks["readable"]
                and checks["sha256_match"]
            ):
                try:
                    checks.update(self.validator(artifact, self.ctx))
                except Exception as exc:  # a refused backend is a failed check, not a crash
                    checks["backend_loadable"] = False
                    backend_error = {
                        "type": type(exc).__name__,
                        "message": str(exc)[:2000],
                    }
            ok = all(checks.values())
            diagnostics: dict[str, Any] = {"validate": checks}
            if backend_error is not None:
                diagnostics["validate_error"] = backend_error
            record = self._record(
                stage="validate",
                started_at=started,
                status="succeeded" if ok else "failed",
                parent_run_id=parent_run_id,
                metrics=Metrics(diagnostic=diagnostics),
            )
        except KeyboardInterrupt as exc:
            self._save_failure(
                stage="validate",
                started_at=started,
                parent_run_id=parent_run_id,
                exc=exc,
            )
            raise
        except Exception as exc:
            self._save_failure(
                stage="validate",
                started_at=started,
                parent_run_id=parent_run_id,
                exc=exc,
            )
            raise
        self.store.save(record)
        if not ok:
            failed = [name for name, passed in checks.items() if not passed]
            raise ArtifactValidationError(
                f"artifact failed validation: {', '.join(failed)}"
            )
        return StageOutcome(record=record, artifact=artifact)

    def evaluate(
        self, artifact: ArtifactRef, *, parent_run_id: str | None = None
    ) -> StageOutcome:
        started = utc_now()
        timer = time.perf_counter()
        try:
            path = artifact.path
            if not artifact.exists():
                raise ArtifactValidationError(
                    f"cannot evaluate missing artifact: {artifact.uri}"
                )
            size_bytes = (
                tree_size(path)
                if artifact.kind == "directory"
                else path.stat().st_size
            )
            metrics = (
                self.evaluator.evaluate(artifact, self.ctx)
                if self.evaluator is not None
                else Metrics()
            )
            if not isinstance(metrics, Metrics):
                raise SchemaError("evaluator must return Metrics")
            metrics.efficiency.setdefault("weight_bytes", size_bytes)
            metrics.efficiency["evaluate_seconds"] = round(
                time.perf_counter() - timer, 3
            )
            # No quality score is produced without an evaluator; only measured
            # size and a wiring probe are recorded. Fabricating recovery is
            # forbidden.
            metrics.diagnostic.setdefault(
                "wiring",
                {
                    "adapter": self.meta.name,
                    "artifact_sha256": artifact.sha256,
                    "artifact_kind": artifact.kind,
                },
            )
            record = self._record(
                stage="evaluate",
                started_at=started,
                status="succeeded",
                parent_run_id=parent_run_id,
                metrics=metrics,
            )
        except KeyboardInterrupt as exc:
            self._save_failure(
                stage="evaluate",
                started_at=started,
                parent_run_id=parent_run_id,
                exc=exc,
            )
            raise
        except Exception as exc:
            self._save_failure(
                stage="evaluate",
                started_at=started,
                parent_run_id=parent_run_id,
                exc=exc,
            )
            raise
        self.store.save(record)
        return StageOutcome(record=record, artifact=artifact)

    @staticmethod
    def _row(record: RunRecord) -> dict[str, Any]:
        return {
            "run_id": record.run_id,
            "stage": record.execution.stage,
            "status": record.execution.status,
            "weight_bytes": record.metrics.efficiency.get("weight_bytes"),
            "backend": record.execution.backend,
            "visibility": record.provenance.visibility,
            "adapter_name": record.provenance.adapter_name,
            "model_id": record.provenance.model_id,
            "config_hash": record.provenance.config_hash,
            "quality": dict(record.metrics.quality),
            "recovery": {},
        }

    def compare(
        self,
        run_ids: list[str],
        *,
        parent_run_id: str | None = None,
        baseline_run_id: str | None = None,
    ) -> StageOutcome:
        started = utc_now()
        try:
            records: list[RunRecord] = []
            for run_id in run_ids:
                record = self.store.get(run_id)
                if record is None:
                    raise SchemaError(f"compare referenced unknown run_id: {run_id}")
                records.append(record)
            baseline = None
            if baseline_run_id is not None:
                baseline = self.store.get(baseline_run_id)
                if baseline is None:
                    raise SchemaError(
                        f"compare referenced unknown baseline_run_id: {baseline_run_id}"
                    )
            rows = [self._row(record) for record in records]
            if baseline is not None:
                if baseline.run_id not in {record.run_id for record in records}:
                    rows.append(self._row(baseline))
                for record, row in zip(records, rows):
                    row["recovery"] = recovery_for_quality(
                        baseline.metrics.quality, record.metrics.quality
                    )
            payload = {
                "run_ids": list(run_ids),
                "baseline_run_id": baseline_run_id,
                "rows": rows,
                "backends": sorted({row["backend"] for row in rows}),
            }
            record = self._record(
                stage="compare",
                started_at=started,
                status="succeeded",
                parent_run_id=parent_run_id,
                metrics=Metrics(
                    diagnostic={
                        "runs_compared": len(records),
                        "baseline_run_id": baseline_run_id,
                    }
                ),
            )
        except KeyboardInterrupt as exc:
            self._save_failure(
                stage="compare",
                started_at=started,
                parent_run_id=parent_run_id,
                exc=exc,
            )
            raise
        except Exception as exc:
            self._save_failure(
                stage="compare",
                started_at=started,
                parent_run_id=parent_run_id,
                exc=exc,
            )
            raise
        self.store.save(record)
        return StageOutcome(record=record, payload=payload)

    # -- orchestration -----------------------------------------------------
    def run_all(
        self,
        *,
        prebuilt: ArtifactRef | None = None,
        baseline_run_id: str | None = None,
    ) -> PipelineResult:
        records: list[RunRecord] = []
        if self.meta.visibility == "blackbox":
            if prebuilt is None:
                raise StageError("blackbox pipeline requires a prebuilt artifact")
            artifact = prebuilt
            parent: str | None = None
        else:
            quantized = self.quantize()
            records.append(quantized.record)
            artifact = quantized.artifact
            assert artifact is not None  # quantize guarantees it on success
            parent = quantized.record.run_id

        validated = self.validate(artifact, parent_run_id=parent)
        records.append(validated.record)
        parent = validated.record.run_id

        evaluated = self.evaluate(artifact, parent_run_id=parent)
        records.append(evaluated.record)
        parent = evaluated.record.run_id

        compared = self.compare(
            [record.run_id for record in records],
            parent_run_id=parent,
            baseline_run_id=baseline_run_id,
        )
        records.append(compared.record)
        return PipelineResult(records=records, comparison=compared.payload or {})


    def resume(
        self,
        artifact: ArtifactRef,
        *,
        parent_run_id: str,
        baseline_run_id: str | None = None,
    ) -> PipelineResult:
        """Continue after an out-of-process quantize (validate/evaluate/compare)."""
        validated = self.validate(artifact, parent_run_id=parent_run_id)
        evaluated = self.evaluate(artifact, parent_run_id=validated.record.run_id)
        compared = self.compare(
            [parent_run_id, validated.record.run_id, evaluated.record.run_id],
            parent_run_id=evaluated.record.run_id,
            baseline_run_id=baseline_run_id,
        )
        return PipelineResult(
            records=[validated.record, evaluated.record, compared.record],
            comparison=compared.payload or {},
        )


def build_context(
    *,
    workdir: Path | str,
    recipe: dict[str, Any],
    seed: int,
    model_id: str,
    model_revision: str,
    calibration_manifest: str | None = None,
    backend: str = "custom",
    code_commit: str = "",
    env_extra: dict[str, Any] | None = None,
) -> RunContext:
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    return RunContext(
        workdir=workdir,
        seed=seed,
        model_id=model_id,
        model_revision=model_revision,
        recipe=recipe,
        calibration_manifest=calibration_manifest,
        backend=backend,
        code_commit=code_commit,
        env_extra=env_extra,
    )
