"""Report export tests: matrix, lineage, retained runs and non-empty output."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from api.report import build_report, render_markdown
from core.records import Metrics
from core.store import RunStore
from tests.support import sample_provenance, sample_record


class ReportExportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.workdir = Path(self.tmp.name)
        self.db = self.workdir / "crucible.db"
        self.store = RunStore(self.db)
        self.addCleanup(self.store.close)
        self._save("baseline-eval", "prebuilt-fp16", "evaluate", 11.0)
        self._save("awq-quantize", "llmcompressor-w4a16-awq", "quantize", None, "awq-root")
        self._save(
            "awq-eval",
            "llmcompressor-w4a16-awq",
            "evaluate",
            12.0,
            "awq-quantize",
        )
        self._save("interrupted", "llmcompressor-w4a16-awq", "evaluate", None, status="interrupted")

    def _save(
        self,
        run_id: str,
        adapter_name: str,
        stage: str,
        ppl: float | None = None,
        parent_run_id: str | None = None,
        *,
        status: str = "succeeded",
    ) -> None:
        quality: dict[str, Any] = {"ppl": ppl} if ppl is not None else {}
        record = sample_record(
            run_id=run_id,
            parent_run_id=parent_run_id,
            provenance=sample_provenance(adapter_name=adapter_name),
            metrics=Metrics(quality=quality),
        )
        record.execution.stage = stage
        record.execution.status = status
        self.store.save(record)

    def test_matrix_derives_recovery_and_bits(self) -> None:
        report = build_report(self.store, source="unit-test")
        rows = {row["run_id"]: row for row in report["matrix"]}
        self.assertEqual(set(rows), {"baseline-eval", "awq-eval"})
        self.assertEqual(rows["baseline-eval"]["bits"], 16)
        self.assertEqual(rows["baseline-eval"]["recovery"], {})
        self.assertEqual(rows["awq-eval"]["bits"], 4)
        self.assertAlmostEqual(rows["awq-eval"]["recovery"]["ppl"], 11.0 / 12.0)

    def test_lineage_covers_recipe_env_calibration_seed_metrics_artifacts(self) -> None:
        report = build_report(self.store)
        entry = next(item for item in report["lineage"] if item["run_id"] == "awq-eval")
        self.assertEqual(
            [step["stage"] for step in entry["chain"]], ["evaluate", "quantize"]
        )
        self.assertEqual(len(entry["recipe"]["recipe_hash"]), 64)
        self.assertEqual(len(entry["environment"]["env_digest"]), 64)
        self.assertEqual(entry["seed"], 7)
        self.assertEqual(entry["metrics"]["quality"], {"ppl": 12.0})
        self.assertEqual(len(entry["artifacts"]), 1)
        self.assertIn("artifact_uri", entry["artifacts"][0])

    def test_non_success_runs_are_retained_in_report(self) -> None:
        report = build_report(self.store)
        self.assertEqual(
            report["retained_runs"],
            [{"run_id": "interrupted", "stage": "evaluate", "status": "interrupted"}],
        )

    def test_markdown_export_is_nonempty(self) -> None:
        report = build_report(self.store, source="unit-test")
        text = render_markdown(report)
        self.assertIn("## 方法 × 指标矩阵", text)
        self.assertIn("## Run 血缘", text)
        self.assertIn("llmcompressor-w4a16-awq", text)
        self.assertIn("interrupted", text)
        self.assertGreater(len(text), 200)

    def test_cli_writes_nonempty_files(self) -> None:
        for fmt, suffix in (("md", ".md"), ("json", ".json")):
            with self.subTest(fmt=fmt):
                out = self.workdir / f"report{suffix}"
                completed = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "api.report",
                        "--db",
                        str(self.db),
                        "--out",
                        str(out),
                        "--format",
                        fmt,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(completed.returncode, 0, completed.stderr)
                self.assertTrue(out.is_file())
                self.assertGreater(out.stat().st_size, 0)
                if fmt == "json":
                    payload = json.loads(out.read_text(encoding="utf-8"))
                    self.assertEqual(len(payload["matrix"]), 2)


if __name__ == "__main__":
    unittest.main()
