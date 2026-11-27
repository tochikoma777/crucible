"""L5 panel data-contract tests (stdlib only, no FastAPI required)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from api.contract import bits_for, chart_payload, parse_record, runs_payload
from core.records import Execution, Metrics, utc_now
from core.store import RunStore
from tests.support import sample_provenance, sample_record

M2_DB = Path("runs/m2-methods/crucible.db")
M2_MATRIX = Path("runs/m2-methods/m2_matrix.json")


@unittest.skipUnless(M2_DB.exists(), "M2 真实 DB 不存在（runs/ gitignored）")
class ApiContractTest(unittest.TestCase):
    def test_runs_payload_round_trips_through_l4_schema(self) -> None:
        with RunStore(M2_DB) as store:
            payload = runs_payload(store.list_runs())
        self.assertEqual(set(payload), {"runs"})
        self.assertTrue(payload["runs"])
        for item in payload["runs"]:
            record = parse_record(item)  # raises SchemaError on a broken payload
            self.assertEqual(record.run_id, item["run_id"])
            self.assertEqual(set(item), {
                "run_id", "parent_run_id", "created_at", "provenance",
                "execution", "metrics", "artifacts",
            })

    def test_chart_recovery_matches_m2_matrix(self) -> None:
        expected = {
            row["run_id"]: row["recovery_ppl"]
            for row in json.loads(M2_MATRIX.read_text(encoding="utf-8"))["rows"]
        }
        with RunStore(M2_DB) as store:
            body = chart_payload(store.list_runs())
        points = body["pareto"]["points"]
        self.assertEqual(len(points), len(expected))
        for point in points:
            self.assertAlmostEqual(point["recovery"], expected[point["run_id"]], places=4)
        self.assertEqual(body["pareto"]["group_by"], "backend")
        self.assertEqual(body["bitwidth"]["points"], points)

    def test_bits_are_derived_not_stored(self) -> None:
        self.assertEqual(bits_for("prebuilt-fp16"), 16)
        self.assertEqual(bits_for("llmcompressor-w4a16-rtn"), 4)
        self.assertEqual(bits_for("llmcompressor-w4a16-gptq-g64"), 4)
        self.assertIsNone(bits_for("unknown-adapter"))

    def test_layer_error_is_flagged_as_mock(self) -> None:
        with RunStore(M2_DB) as store:
            body = chart_payload(store.list_runs())
        layer = body["layer_sensitivity"]
        self.assertTrue(layer["mock"])
        self.assertEqual(layer["points"], [])
        self.assertIn("layer_error 尚无真值", layer["warning"])
        self.assertTrue(body["lineage"]["by_run_id"])


def _evaluate_with_layer_error(layer_error: dict[str, object]) -> object:
    now = utc_now()
    return sample_record(
        run_id="run-real",
        provenance=sample_provenance(adapter_name="llmcompressor-w4a16-gptq"),
        execution=Execution(
            backend="llmcompressor",
            stage="evaluate",
            status="succeeded",
            started_at=now,
            finished_at=now,
        ),
        metrics=Metrics(quality={"ppl": 11.6}, diagnostic={"layer_error": layer_error}),
    )


class LayerErrorContractTest(unittest.TestCase):
    def test_real_layer_error_derives_points_and_clears_mock(self) -> None:
        payload = {
            "metric": "relative_hidden_state_change",
            "layers": [
                {"layer": 1, "error": 0.5},
                {"layer": 2, "error": 1.5},
            ],
        }
        body = chart_payload(
            [_evaluate_with_layer_error(payload)],
            layer_error_mock=[{"layer": "q_proj", "group": "layer_0", "error": 0.01}],
        )
        layer = body["layer_sensitivity"]
        self.assertFalse(layer["mock"])
        self.assertIsNone(layer["warning"])
        self.assertEqual(layer["metric"], "relative_hidden_state_change")
        self.assertEqual([row["layer"] for row in layer["points"]], ["L1", "L2"])
        self.assertEqual([row["error"] for row in layer["points"]], [0.5, 1.5])
        self.assertTrue(all(row["run_id"] == "run-real" for row in layer["points"]))

    def test_mock_fallback_when_no_real_diagnostic(self) -> None:
        body = chart_payload(
            [], layer_error_mock=[{"layer": "q_proj", "group": "layer_0", "error": 0.01}]
        )
        layer = body["layer_sensitivity"]
        self.assertTrue(layer["mock"])
        self.assertIn("layer_error 尚无真值", layer["warning"])
        self.assertEqual(len(layer["points"]), 1)
