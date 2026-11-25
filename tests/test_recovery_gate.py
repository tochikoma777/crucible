"""Recovery gate tests: data integrity by default, optional threshold."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ci.recovery_gate import check_matrix

FIXTURE = Path(__file__).parent / "fixtures" / "recovery_matrix.json"


class RecoveryGateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.matrix = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def test_fixture_passes_without_threshold(self) -> None:
        passes, failures = check_matrix(self.matrix)
        self.assertEqual(failures, [])
        self.assertEqual(len(passes), 4)

    def test_missing_recovery_fails_with_run_id(self) -> None:
        matrix = json.loads(json.dumps(self.matrix))
        matrix["rows"][1].pop("recovery_ppl")
        passes, failures = check_matrix(matrix)
        self.assertEqual(passes[0], "baseline run=fixture-baseline")
        self.assertTrue(any("fixture-rtn-g128" in line for line in failures))

    def test_nonpositive_recovery_fails(self) -> None:
        matrix = json.loads(json.dumps(self.matrix))
        matrix["rows"][1]["recovery_ppl"] = 0
        passes, failures = check_matrix(matrix)
        self.assertTrue(any("out of range" in line for line in failures))

    def test_min_recovery_threshold_is_enforced(self) -> None:
        passes, failures = check_matrix(self.matrix, min_recovery=0.95)
        self.assertTrue(any("fixture-rtn-g128" in line for line in failures))
        self.assertTrue(any("fixture-gptq-g64" in line for line in passes))

    def test_empty_matrix_fails(self) -> None:
        passes, failures = check_matrix({"rows": []})
        self.assertEqual(passes, [])
        self.assertEqual(failures, ["matrix has no rows"])

    def test_cli_exit_code_zero_on_fixture(self) -> None:
        completed = subprocess.run(
            [sys.executable, "-m", "ci.recovery_gate", "--matrix", str(FIXTURE)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("[gate] 4 row(s) OK", completed.stdout)

    def test_cli_failure_output_is_locatable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.json"
            matrix = json.loads(json.dumps(self.matrix))
            matrix["rows"][2].pop("recovery_ppl")
            path.write_text(json.dumps(matrix), encoding="utf-8")
            completed = subprocess.run(
                [sys.executable, "-m", "ci.recovery_gate", "--matrix", str(path)],
                capture_output=True,
                text=True,
                timeout=60,
            )
        self.assertEqual(completed.returncode, 1)
        self.assertIn(str(path), completed.stderr)
        self.assertIn("fixture-gptq-g128", completed.stderr)


if __name__ == "__main__":
    unittest.main()
