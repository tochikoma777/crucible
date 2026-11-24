"""Run Record schema tests."""

from __future__ import annotations

import unittest

from core.errors import SchemaError
from core.records import ArtifactRecord, Metrics, RunRecord
from tests.support import SHA_A, sample_record


class SchemaTest(unittest.TestCase):
    def test_roundtrip_json_preserves_payload(self) -> None:
        record = sample_record()
        restored = RunRecord.from_json(record.to_json())
        self.assertEqual(record.to_dict(), restored.to_dict())

    def test_unknown_top_level_key_is_rejected(self) -> None:
        payload = sample_record().to_dict()
        payload["surprise"] = 1
        with self.assertRaises(SchemaError):
            RunRecord.from_dict(payload)

    def test_unknown_status_is_rejected(self) -> None:
        record = sample_record()
        record.execution.status = "skipped"
        with self.assertRaises(SchemaError):
            record.validate()

    def test_unknown_stage_is_rejected(self) -> None:
        record = sample_record()
        record.execution.stage = "deploy"
        with self.assertRaises(SchemaError):
            record.validate()

    def test_floating_model_revision_is_rejected(self) -> None:
        record = sample_record()
        record.provenance.model_revision = "main"
        with self.assertRaises(SchemaError):
            record.validate()

    def test_metrics_are_not_merged(self) -> None:
        payload = sample_record().to_dict()
        payload["metrics"] = {"quality": {}, "efficiency": {}, "diagnostic": {}, "score": 1}
        with self.assertRaises(SchemaError):
            RunRecord.from_dict(payload)

    def test_metrics_sections_stay_separate(self) -> None:
        metrics = Metrics(quality={"recovery": 0.9}, efficiency={"weight_bytes": 10})
        dumped = metrics.to_dict()
        self.assertEqual(dumped["quality"], {"recovery": 0.9})
        self.assertEqual(dumped["efficiency"], {"weight_bytes": 10})
        self.assertEqual(dumped["diagnostic"], {})

    def test_duplicate_artifact_digest_is_rejected(self) -> None:
        record = sample_record()
        record.artifacts.append(
            ArtifactRecord(
                artifact_uri="file:///tmp/other.json",
                artifact_sha256=SHA_A,
                size_bytes=1,
                retain_policy="keep",
            )
        )
        with self.assertRaises(SchemaError):
            record.validate()

    def test_negative_artifact_size_is_rejected(self) -> None:
        record = sample_record()
        record.artifacts[0].size_bytes = -1
        with self.assertRaises(SchemaError):
            record.validate()

    def test_directory_artifact_roundtrip(self) -> None:
        record = sample_record()
        record.artifacts[0].artifact_kind = "directory"
        record.artifacts[0].artifact_format = "compressed-tensors"
        record.validate()
        restored = RunRecord.from_json(record.to_json())
        artifact = restored.artifacts[0]
        self.assertEqual(artifact.artifact_kind, "directory")
        self.assertEqual(artifact.artifact_format, "compressed-tensors")

    def test_directory_artifact_requires_format(self) -> None:
        record = sample_record()
        record.artifacts[0].artifact_kind = "directory"
        record.artifacts[0].artifact_format = ""
        with self.assertRaises(SchemaError):
            record.validate()

    def test_unknown_artifact_kind_is_rejected(self) -> None:
        record = sample_record()
        record.artifacts[0].artifact_kind = "tarball"
        with self.assertRaises(SchemaError):
            record.validate()

    def test_legacy_artifact_payload_without_new_fields_loads(self) -> None:
        payload = sample_record().to_dict()
        payload["artifacts"][0].pop("artifact_format")
        payload["artifacts"][0].pop("artifact_kind")
        restored = RunRecord.from_dict(payload)
        self.assertEqual(restored.artifacts[0].artifact_kind, "file")


if __name__ == "__main__":
    unittest.main()
