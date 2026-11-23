"""RunStore tests: append-only behavior, filters, duplicate detection."""

from __future__ import annotations

import unittest

from core.errors import DuplicateRunError
from core.store import RunStore
from tests.support import sample_record


class RunStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.store = RunStore(":memory:")
        self.addCleanup(self.store.close)

    def test_save_get_roundtrip(self) -> None:
        record = sample_record()
        self.store.save(record)
        loaded = self.store.get(record.run_id)
        self.assertIsNotNone(loaded)
        self.assertEqual(record.to_dict(), loaded.to_dict())

    def test_failed_and_interrupted_runs_are_retained(self) -> None:
        failed = sample_record(run_id="failed-1")
        failed.execution.status = "failed"
        interrupted = sample_record(run_id="interrupted-1")
        interrupted.execution.status = "interrupted"
        self.store.save(failed)
        self.store.save(interrupted)
        self.assertEqual(self.store.count(), 2)
        self.assertEqual(
            [r.run_id for r in self.store.list_runs(status="failed")], ["failed-1"]
        )
        self.assertEqual(
            [r.run_id for r in self.store.list_runs(status="interrupted")],
            ["interrupted-1"],
        )

    def test_filters_by_stage(self) -> None:
        quantize = sample_record(run_id="q")
        evaluate = sample_record(run_id="e")
        evaluate.execution.stage = "evaluate"
        self.store.save(quantize)
        self.store.save(evaluate)
        self.assertEqual([r.run_id for r in self.store.list_runs(stage="evaluate")], ["e"])

    def test_identical_resave_is_noop(self) -> None:
        record = sample_record()
        self.store.save(record)
        self.store.save(record)
        self.assertEqual(self.store.count(), 1)

    def test_conflicting_payload_for_same_run_id_is_rejected(self) -> None:
        record = sample_record()
        self.store.save(record)
        record.metrics.quality["recovery"] = 0.5
        with self.assertRaises(DuplicateRunError):
            self.store.save(record)
        self.assertEqual(self.store.count(), 1)


if __name__ == "__main__":
    unittest.main()
