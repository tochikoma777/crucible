"""Calibration manifest hashing tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from registry.calibration import CalibrationManifest


def manifest(**overrides) -> CalibrationManifest:
    values = {
        "dataset": "Salesforce/wikitext",
        "config": "wikitext-2-raw-v1",
        "revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
        "split": "train",
        "samples": 128,
        "seq_len": 512,
        "seed": 7,
    }
    values.update(overrides)
    return CalibrationManifest(**values)


class CalibrationManifestTest(unittest.TestCase):
    def test_digest_is_stable_and_parameter_sensitive(self) -> None:
        self.assertEqual(manifest().digest, manifest().digest)
        self.assertNotEqual(manifest().digest, manifest(samples=64).digest)
        self.assertNotEqual(manifest().digest, manifest(seq_len=256).digest)

    def test_save_includes_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = manifest().save(Path(tmp) / "calibration.json")
            text = path.read_text(encoding="utf-8")
            self.assertIn(manifest().digest, text)
            self.assertIn('"samples": 128', text)


if __name__ == "__main__":
    unittest.main()
