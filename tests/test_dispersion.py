"""Dispersion view tests: derived from m2 matrices, never written to Run Record."""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from api.report import build_dispersion, build_report, render_markdown
from ci.m2_methods import _recipe
from core.hashing import config_hash
from core.store import RunStore


class DispersionViewTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _write_matrix(
        self,
        name: str,
        *,
        seed: int,
        dataset: str,
        adapter: str,
        ppl: float,
        recovery: float | None,
        seconds: float | None,
    ) -> None:
        folder = self.root / name
        folder.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "protocol": {"seed": seed, "eval_dataset_config": dataset},
            "rows": [
                {
                    "run_id": f"run-{name}",
                    "adapter_name": adapter,
                    "ppl": ppl,
                    "recovery_ppl": recovery,
                    "quantize_seconds": seconds,
                }
            ],
        }
        (folder / "m2_matrix.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    def test_groups_same_dataset_and_computes_spread(self) -> None:
        adapter = "llmcompressor-w4a16-gptq"
        self._write_matrix("seed7", seed=7, dataset="wikitext-2-raw-v1", adapter=adapter,
                           ppl=11.6278, recovery=0.9574, seconds=323.6)
        self._write_matrix("seed13", seed=13, dataset="wikitext-2-raw-v1", adapter=adapter,
                           ppl=11.6200, recovery=0.9580, seconds=352.2)
        view = build_dispersion(self.root)
        self.assertEqual(len(view["groups"]), 1)
        group = view["groups"][0]
        self.assertEqual(group["dataset"], "wikitext-2-raw-v1")
        self.assertEqual(group["seeds"], [7, 13])
        self.assertEqual(len(group["runs"]), 2)
        self.assertAlmostEqual(group["ppl"]["range"], 0.0078, places=4)
        self.assertAlmostEqual(group["recovery"]["range"], 0.0006, places=4)
        self.assertAlmostEqual(group["quantize_seconds"]["range"], 28.6, places=1)

    def test_different_datasets_stay_in_separate_groups(self) -> None:
        adapter = "llmcompressor-w4a16-gptq"
        for name, seed, dataset, ppl, recovery in (
            ("w2-s7", 7, "wikitext-2-raw-v1", 11.6278, 0.9574),
            ("w2-s13", 13, "wikitext-2-raw-v1", 11.6200, 0.9580),
            ("w103-s7", 7, "wikitext-103-v1", 12.1000, 0.9200),
            ("w103-s13", 13, "wikitext-103-v1", 12.0800, 0.9215),
        ):
            self._write_matrix(name, seed=seed, dataset=dataset, adapter=adapter,
                               ppl=ppl, recovery=recovery, seconds=323.6)
        view = build_dispersion(self.root)
        self.assertEqual(len(view["groups"]), 2)
        self.assertEqual(
            sorted(group["dataset"] for group in view["groups"]),
            ["wikitext-103-v1", "wikitext-2-raw-v1"],
        )

    def test_single_run_group_is_omitted_and_bad_json_skipped(self) -> None:
        self._write_matrix("seed7", seed=7, dataset="wikitext-2-raw-v1",
                           adapter="llmcompressor-w4a16-gptq", ppl=11.6278,
                           recovery=0.9574, seconds=323.6)
        broken = self.root / "broken" / "m2_matrix.json"
        broken.parent.mkdir(parents=True, exist_ok=True)
        broken.write_text("not json", encoding="utf-8")
        self.assertEqual(build_dispersion(self.root)["groups"], [])

    def test_render_markdown_includes_dispersion_note(self) -> None:
        self._write_matrix("seed7", seed=7, dataset="wikitext-2-raw-v1",
                           adapter="llmcompressor-w4a16-gptq", ppl=11.6278,
                           recovery=0.9574, seconds=323.6)
        self._write_matrix("seed13", seed=13, dataset="wikitext-2-raw-v1",
                           adapter="llmcompressor-w4a16-gptq", ppl=11.6200,
                           recovery=0.9580, seconds=352.2)
        report = {"source": "", "matrix": [], "lineage": [], "retained_runs": [],
                  "dispersion": build_dispersion(self.root)}
        text = render_markdown(report)
        self.assertIn("离散度是派生视图", text)
        self.assertIn("跨数据集只作量级参考", text)
        self.assertIn("11.6200–11.6278", text)

    def test_build_report_without_dispersion_root_keeps_schema_closed(self) -> None:
        store = RunStore(self.root / "crucible.db")
        self.addCleanup(store.close)
        report = build_report(store, source="unit")
        self.assertNotIn("dispersion", report)
        self.assertIn("matrix", report)

    def test_seed_changes_config_hash(self) -> None:
        recipe = {"name": "m6", "stages": ["quantize"]}
        kwargs: dict[str, Any] = {
            "model_id": "Qwen/Qwen2.5-3B-Instruct",
            "model_revision": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
            "backend": "llmcompressor",
            "adapter_name": "llmcompressor-w4a16-gptq",
            "adapter_version": "0.15.0",
        }
        self.assertNotEqual(
            config_hash(recipe, seed=7, **kwargs),
            config_hash(recipe, seed=13, **kwargs),
        )


class M6SeedSwitchTest(unittest.TestCase):
    """The seed-shuffle protocol must be opt-in, not a global default."""

    def _args(self, shuffle: bool) -> argparse.Namespace:
        return argparse.Namespace(
            samples=128,
            seq_len=512,
            group_size=128,
            shuffle_by_seed=shuffle,
            gpu_memory="5GiB",
            cpu_memory="8GiB",
            recipe_prefix="qwen2.5-3b",
        )

    def test_default_recipe_has_no_shuffle_field(self) -> None:
        recipe = _recipe("m6", "gptq", self._args(False), "digest")
        self.assertNotIn("shuffle_calibration_by_seed", recipe["calibration"])

    def test_switch_adds_shuffle_field(self) -> None:
        recipe = _recipe("m6", "gptq", self._args(True), "digest")
        self.assertTrue(recipe["calibration"]["shuffle_calibration_by_seed"])

    def test_switch_changes_config_hash(self) -> None:
        kwargs: dict[str, Any] = {
            "seed": 7,
            "model_id": "Qwen/Qwen2.5-3B-Instruct",
            "model_revision": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
            "backend": "llmcompressor",
            "adapter_name": "llmcompressor-w4a16-gptq",
            "adapter_version": "0.15.0",
        }
        default = config_hash(_recipe("m6", "gptq", self._args(False), "digest"), **kwargs)
        switched = config_hash(_recipe("m6", "gptq", self._args(True), "digest"), **kwargs)
        self.assertNotEqual(default, switched)


if __name__ == "__main__":
    unittest.main()
