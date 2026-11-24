"""End-to-end pipeline tests on a tiny deterministic CPU adapter."""

from __future__ import annotations

import dataclasses
import tempfile
import unittest
from pathlib import Path

from ci.tiny_model import TinyRandomAdapter
from core.errors import SchemaError
from core.records import Metrics
from core.store import RunStore
from methods.base import (
    ArtifactRef,
    MethodMeta,
    RunContext,
    save_artifact_dir,
)
from runners.pipeline import (
    ArtifactValidationError,
    Pipeline,
    StageError,
)
from tests.support import BlackboxAdapter, make_prebuilt, sample_context, sample_record


class ExplodingAdapter:
    name = "exploding"
    visibility = "whitebox"
    backend = "custom"
    version = "0.1.0"

    def describe(self, ctx: RunContext) -> MethodMeta:
        return MethodMeta(
            name=self.name,
            visibility=self.visibility,
            backend=self.backend,
            version=self.version,
        )

    def produce(self, ctx: RunContext) -> ArtifactRef:
        raise RuntimeError("intentional produce failure")


class InterruptingAdapter(ExplodingAdapter):
    name = "interrupting"

    def produce(self, ctx: RunContext) -> ArtifactRef:
        raise KeyboardInterrupt("intentional interrupt")


class DirectoryAdapter:
    """White-box fixture that emits a directory, like compressed-tensors."""

    name = "directory-fixture"
    visibility = "whitebox"
    backend = "custom"
    version = "0.1.0"

    def describe(self, ctx: RunContext) -> MethodMeta:
        return MethodMeta(
            name=self.name,
            visibility=self.visibility,
            backend=self.backend,
            version=self.version,
        )

    def produce(self, ctx: RunContext) -> ArtifactRef:
        staging = ctx.workdir / "staging-output"
        staging.mkdir()
        (staging / "config.json").write_text(
            '{"quantization_config": {"quant_method": "compressed-tensors"}}',
            encoding="utf-8",
        )
        (staging / "model.safetensors").write_bytes(b"\x00" * 32)
        return save_artifact_dir(
            staging,
            workdir=ctx.workdir,
            format="compressed-tensors",
            produced_by=self.name,
            visibility=self.visibility,
        )


class PipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.workdir = Path(self.tmp.name)
        self.store = RunStore(":memory:")
        self.addCleanup(self.store.close)

    def context(self) -> RunContext:
        return sample_context(self.workdir)

    def test_whitebox_runs_all_four_stages_with_lineage(self) -> None:
        pipeline = Pipeline(self.store, TinyRandomAdapter(num_weights=32), self.context())
        result = pipeline.run_all()

        self.assertEqual(
            [record.execution.stage for record in result.records],
            ["quantize", "validate", "evaluate", "compare"],
        )
        self.assertTrue(
            all(record.execution.status == "succeeded" for record in result.records)
        )
        quantize, validate, evaluate, compare = result.records
        self.assertIsNone(quantize.parent_run_id)
        self.assertEqual(validate.parent_run_id, quantize.run_id)
        self.assertEqual(evaluate.parent_run_id, validate.run_id)
        self.assertEqual(compare.parent_run_id, evaluate.run_id)

        artifact = quantize.artifacts[0]
        self.assertEqual(
            Path(artifact.artifact_uri[len("file://") :]).name,
            f"{artifact.artifact_sha256}.json",
        )
        self.assertEqual(evaluate.metrics.efficiency["weight_bytes"], artifact.size_bytes)
        self.assertEqual(compare.metrics.diagnostic["runs_compared"], 3)
        self.assertEqual(len(result.comparison["rows"]), 3)
        self.assertEqual(self.store.count(), 4)

    def test_rerun_is_idempotent_for_the_artifact(self) -> None:
        first = Pipeline(
            self.store, TinyRandomAdapter(num_weights=32), self.context()
        ).run_all()
        second = Pipeline(
            self.store, TinyRandomAdapter(num_weights=32), self.context()
        ).run_all()

        first_artifact = first.records[0].artifacts[0]
        second_artifact = second.records[0].artifacts[0]
        self.assertEqual(first_artifact.artifact_sha256, second_artifact.artifact_sha256)
        self.assertEqual(first_artifact.artifact_uri, second_artifact.artifact_uri)
        self.assertEqual(
            first.records[0].provenance.config_hash,
            second.records[0].provenance.config_hash,
        )
        self.assertNotEqual(first.records[0].run_id, second.records[0].run_id)
        self.assertEqual(self.store.count(), 8)
        self.assertEqual(len(list((self.workdir / "artifacts").iterdir())), 1)

    def test_blackbox_skips_quantize_and_uses_prebuilt_artifact(self) -> None:
        prebuilt = make_prebuilt(self.workdir)
        pipeline = Pipeline(self.store, BlackboxAdapter(), self.context())

        with self.assertRaises(StageError):
            pipeline.quantize()

        result = pipeline.run_all(prebuilt=prebuilt)
        self.assertEqual(
            [record.execution.stage for record in result.records],
            ["validate", "evaluate", "compare"],
        )
        self.assertEqual(result.records[0].provenance.visibility, "blackbox")
        self.assertEqual(self.store.list_runs(stage="quantize"), [])

    def test_prebuilt_is_required_for_blackbox(self) -> None:
        pipeline = Pipeline(self.store, BlackboxAdapter(), self.context())
        with self.assertRaises(StageError):
            pipeline.run_all()
        self.assertEqual(self.store.count(), 0)

    def test_failed_produce_is_persisted_and_reraised(self) -> None:
        pipeline = Pipeline(self.store, ExplodingAdapter(), self.context())
        with self.assertRaises(RuntimeError):
            pipeline.run_all()

        failed = self.store.list_runs(stage="quantize", status="failed")
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0].metrics.diagnostic["error"]["type"], "RuntimeError")
        self.assertEqual(failed[0].artifacts, [])
        self.assertIsNotNone(failed[0].execution.finished_at)

    def test_interrupted_produce_is_persisted_and_reraised(self) -> None:
        pipeline = Pipeline(self.store, InterruptingAdapter(), self.context())
        with self.assertRaises(KeyboardInterrupt):
            pipeline.run_all()

        interrupted = self.store.list_runs(stage="quantize", status="interrupted")
        self.assertEqual(len(interrupted), 1)
        self.assertEqual(
            interrupted[0].metrics.diagnostic["error"]["type"], "KeyboardInterrupt"
        )

    def test_validate_rejects_tampered_digest_and_records_failure(self) -> None:
        pipeline = Pipeline(self.store, TinyRandomAdapter(num_weights=8), self.context())
        artifact = pipeline.quantize().artifact
        assert artifact is not None
        tampered = dataclasses.replace(artifact, sha256="0" * 64)

        with self.assertRaises(ArtifactValidationError):
            pipeline.validate(tampered)

        failed = self.store.list_runs(stage="validate", status="failed")
        self.assertEqual(len(failed), 1)
        checks = failed[0].metrics.diagnostic["validate"]
        self.assertTrue(checks["readable"])
        self.assertFalse(checks["sha256_match"])

    def test_compare_unknown_run_is_recorded_as_failure(self) -> None:
        pipeline = Pipeline(self.store, TinyRandomAdapter(num_weights=8), self.context())
        with self.assertRaises(SchemaError):
            pipeline.compare(["missing-run"])

        failed = self.store.list_runs(stage="compare", status="failed")
        self.assertEqual(len(failed), 1)

    def test_directory_artifact_runs_all_stages_and_is_addressed_by_tree(self) -> None:
        pipeline = Pipeline(self.store, DirectoryAdapter(), self.context())
        result = pipeline.run_all()

        artifact = result.records[0].artifacts[0]
        self.assertEqual(artifact.artifact_kind, "directory")
        self.assertEqual(artifact.artifact_format, "compressed-tensors")
        path = Path(artifact.artifact_uri[len("file://") :])
        self.assertEqual(path.name, artifact.artifact_sha256)
        self.assertTrue((path / "config.json").is_file())
        self.assertEqual(
            result.records[2].metrics.efficiency["weight_bytes"], artifact.size_bytes
        )

    def test_directory_artifact_rerun_keeps_one_tree(self) -> None:
        first = Pipeline(self.store, DirectoryAdapter(), self.context()).run_all()
        second = Pipeline(self.store, DirectoryAdapter(), self.context()).run_all()

        self.assertEqual(
            first.records[0].artifacts[0].artifact_uri,
            second.records[0].artifacts[0].artifact_uri,
        )
        self.assertEqual(len(list((self.workdir / "artifacts").iterdir())), 1)

    def test_validate_rejects_tampered_directory_tree(self) -> None:
        pipeline = Pipeline(self.store, DirectoryAdapter(), self.context())
        artifact = pipeline.quantize().artifact
        assert artifact is not None
        (artifact.path / "model.safetensors").write_bytes(b"tampered")

        with self.assertRaises(ArtifactValidationError):
            pipeline.validate(artifact)

        failed = self.store.list_runs(stage="validate", status="failed")
        self.assertEqual(len(failed), 1)
        self.assertFalse(failed[0].metrics.diagnostic["validate"]["sha256_match"])

    def test_compare_computes_recovery_against_baseline_record(self) -> None:
        baseline = sample_record(run_id="baseline-eval")
        baseline.execution.stage = "evaluate"
        baseline.metrics = Metrics(quality={"ppl": 10.0})
        candidate = sample_record(run_id="candidate-eval")
        candidate.execution.stage = "evaluate"
        candidate.metrics = Metrics(quality={"ppl": 12.5})
        self.store.save(baseline)
        self.store.save(candidate)

        pipeline = Pipeline(self.store, TinyRandomAdapter(num_weights=8), self.context())
        outcome = pipeline.compare(
            [candidate.run_id], baseline_run_id=baseline.run_id
        )

        rows = {row["run_id"]: row for row in outcome.payload["rows"]}
        self.assertEqual(rows[candidate.run_id]["recovery"]["ppl"], 0.8)
        self.assertEqual(rows[baseline.run_id]["recovery"], {})
        self.assertEqual(outcome.payload["baseline_run_id"], baseline.run_id)

    def test_compare_unknown_baseline_is_recorded_as_failure(self) -> None:
        pipeline = Pipeline(self.store, TinyRandomAdapter(num_weights=8), self.context())
        with self.assertRaises(SchemaError):
            pipeline.compare(["missing-run"], baseline_run_id="missing-baseline")

        failed = self.store.list_runs(stage="compare", status="failed")
        self.assertEqual(len(failed), 1)


if __name__ == "__main__":
    unittest.main()
