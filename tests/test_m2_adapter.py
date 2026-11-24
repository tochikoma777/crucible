"""M2 GPTQ adapter and three-way compare tests (stdlib-only, no torch)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from backends.llmcompressor import LlmCompressorW4A16
from core.hashing import config_hash
from core.records import Metrics
from core.store import RunStore
from runners.pipeline import Pipeline
from tests.support import sample_context, sample_record


class LlmCompressorAdapterTest(unittest.TestCase):
    def test_default_algorithm_keeps_m1_rtn_name(self) -> None:
        adapter = LlmCompressorW4A16()
        self.assertEqual(adapter.name, "llmcompressor-w4a16-rtn")
        self.assertEqual(adapter.algorithm, "rtn")

    def test_gptq_adapter_gets_distinct_name(self) -> None:
        adapter = LlmCompressorW4A16(algorithm="gptq")
        self.assertEqual(adapter.name, "llmcompressor-w4a16-gptq")

    def test_invalid_algorithm_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LlmCompressorW4A16(algorithm="awq")

    def test_group_size_64_gets_distinct_name(self) -> None:
        self.assertEqual(
            LlmCompressorW4A16(algorithm="gptq", group_size=64).name,
            "llmcompressor-w4a16-gptq-g64",
        )

    def test_invalid_group_size_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LlmCompressorW4A16(algorithm="gptq", group_size=32)

    def test_describe_reports_algorithm_and_group_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctx = sample_context(Path(tmp))
            meta = LlmCompressorW4A16(algorithm="gptq").describe(ctx)
            self.assertEqual(meta.name, "llmcompressor-w4a16-gptq")
            self.assertEqual(meta.extra["algorithm"], "gptq")
            self.assertEqual(meta.extra["group_size"], 128)
            self.assertEqual(meta.extra["scheme"], "W4A16")

    def test_rtn_and_gptq_have_distinct_config_hash(self) -> None:
        recipe = {
            "name": "qwen2.5-3b-w4a16",
            "scheme": {"bits": 4, "group_size": 128, "algorithm": "gptq"},
        }
        rtn = config_hash(
            recipe,
            seed=7,
            model_id="Qwen/Qwen2.5-3B-Instruct",
            model_revision="commit",
            backend="llmcompressor",
            adapter_name="llmcompressor-w4a16-rtn",
            adapter_version="0.1.0",
        )
        gptq = config_hash(
            recipe,
            seed=7,
            model_id="Qwen/Qwen2.5-3B-Instruct",
            model_revision="commit",
            backend="llmcompressor",
            adapter_name="llmcompressor-w4a16-gptq",
            adapter_version="0.1.0",
        )
        self.assertNotEqual(rtn, gptq)


class ThreeWayCompareTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = RunStore(":memory:")
        self.addCleanup(self.store.close)

    def _save_eval(self, run_id: str, ppl: float) -> None:
        record = sample_record(run_id=run_id)
        record.execution.stage = "evaluate"
        record.metrics = Metrics(quality={"ppl": ppl})
        self.store.save(record)

    def test_compare_two_candidates_against_fp16_baseline(self) -> None:
        self._save_eval("fp16-eval", 11.0)
        self._save_eval("rtn-eval", 15.0)
        self._save_eval("gptq-eval", 12.0)

        with tempfile.TemporaryDirectory() as tmp:
            ctx = sample_context(Path(tmp))
            pipeline = Pipeline(
                self.store, LlmCompressorW4A16(algorithm="gptq"), ctx
            )
            outcome = pipeline.compare(
                ["rtn-eval", "gptq-eval"], baseline_run_id="fp16-eval"
            )

        rows = {row["run_id"]: row for row in outcome.payload["rows"]}
        self.assertEqual(set(rows), {"fp16-eval", "rtn-eval", "gptq-eval"})
        # PPL is lower-is-better: recovery = baseline / candidate.
        self.assertAlmostEqual(rows["rtn-eval"]["recovery"]["ppl"], 11.0 / 15.0)
        self.assertAlmostEqual(rows["gptq-eval"]["recovery"]["ppl"], 11.0 / 12.0)
        self.assertEqual(rows["fp16-eval"]["recovery"], {})
        # GPTQ (0.9167) must land above RTN (0.7333), answering M1's 0.725.
        self.assertGreater(
            rows["gptq-eval"]["recovery"]["ppl"],
            rows["rtn-eval"]["recovery"]["ppl"],
        )


if __name__ == "__main__":
    unittest.main()
