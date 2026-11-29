"""FastAPI endpoint tests (require .venv + requirements-web.txt)."""

from __future__ import annotations

import unittest

try:
    from fastapi.testclient import TestClient
except ImportError:  # stdlib python without web deps
    TestClient = None

M2_DB = "runs/m2-methods/crucible.db"


@unittest.skipIf(
    TestClient is None,
    "需要 fastapi/httpx：.venv/bin/pip install -r requirements-web.txt",
)
class ApiHttpTest(unittest.TestCase):
    def setUp(self) -> None:
        from api.app import app

        self.client = TestClient(app)

    def test_list_runs_returns_valid_run_records(self) -> None:
        response = self.client.get("/runs", params={"db": M2_DB})
        self.assertEqual(response.status_code, 200)
        runs = response.json()["runs"]
        self.assertGreaterEqual(len(runs), 4)
        self.assertEqual(
            set(runs[0]),
            {
                "run_id", "parent_run_id", "created_at", "provenance",
                "execution", "metrics", "artifacts",
            },
        )

    def test_get_run_and_missing_run(self) -> None:
        response = self.client.get(
            "/runs/af278a399f003a9d90cfef24", params={"db": M2_DB}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["execution"]["stage"], "evaluate")
        missing = self.client.get("/runs/does-not-exist", params={"db": M2_DB})
        self.assertEqual(missing.status_code, 404)

    def test_charts_use_real_m2_records_and_flag_mock(self) -> None:
        response = self.client.get("/charts", params={"db": M2_DB})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        points = body["pareto"]["points"]
        self.assertEqual(len(points), 4)
        recoveries = sorted(round(p["recovery"], 4) for p in points)
        self.assertEqual(recoveries, [0.725, 0.9432, 0.9575, 1.0])
        self.assertEqual(body["pareto"]["group_by"], "backend")
        self.assertTrue(body["layer_sensitivity"]["mock"])
        self.assertEqual(len(body["lineage"]["by_run_id"]), len(self.client.get(
            "/runs", params={"db": M2_DB}
        ).json()["runs"]))

    def test_charts_accept_stage_filter_and_expose_created_at(self) -> None:
        response = self.client.get(
            "/charts", params={"db": M2_DB, "stage": "evaluate"}
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        points = body["pareto"]["points"]
        self.assertTrue(points)
        self.assertTrue(all(point["created_at"] for point in points))
        stages = {record["execution"]["stage"] for record in body["lineage"]["by_run_id"].values()}
        self.assertEqual(stages, {"evaluate"})
