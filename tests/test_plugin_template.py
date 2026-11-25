"""Plugin template smoke: one contribution runs the four-stage pipeline."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ci.plugin_template.example_adapter import RECIPE, ExamplePluginAdapter
from core.store import RunStore
from methods.base import MethodAdapter
from runners.pipeline import Pipeline, build_context
from tests.support import sample_context


class PluginTemplateTest(unittest.TestCase):
    def test_adapter_satisfies_method_adapter_contract(self) -> None:
        adapter = ExamplePluginAdapter()
        self.assertIsInstance(adapter, MethodAdapter)
        with tempfile.TemporaryDirectory() as tmp:
            meta = adapter.describe(sample_context(Path(tmp)))
        meta.validate()
        self.assertEqual(meta.name, "example-plugin-int4")
        self.assertEqual(meta.visibility, "whitebox")

    def test_recipe_is_declarative_and_declares_four_stages(self) -> None:
        self.assertEqual(RECIPE["stages"], ["quantize", "validate", "evaluate", "compare"])
        self.assertIn("scheme", RECIPE)
        self.assertIn("calibration", RECIPE)
        self.assertIn("output", RECIPE)

    def test_produce_is_content_addressed_and_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctx = sample_context(Path(tmp))
            first = ExamplePluginAdapter().produce(ctx)
            second = ExamplePluginAdapter().produce(ctx)
            self.assertEqual(first.uri, second.uri)
            self.assertEqual(first.sha256, second.sha256)
            self.assertTrue(first.is_content_addressed)
            self.assertTrue(Path(first.uri[len("file://") :]).is_file())

    def test_run_all_writes_four_stage_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            store = RunStore(workdir / "crucible.db")
            self.addCleanup(store.close)
            ctx = build_context(
                workdir=workdir,
                recipe=RECIPE,
                seed=7,
                model_id="tiny-random",
                model_revision="local-seed-7",
                calibration_manifest="synthetic://tiny",
                backend="custom",
            )
            result = Pipeline(store, ExamplePluginAdapter(), ctx).run_all()
            stages = [record.execution.stage for record in result.records]
            self.assertEqual(
                stages, ["quantize", "validate", "evaluate", "compare"]
            )
            self.assertEqual(store.count(), 4)

    def test_contribution_cli_runs_without_changing_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp) / "plugin-smoke"
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ci.plugin_template.example_adapter",
                    "--workdir",
                    str(workdir),
                ],
                capture_output=True,
                text=True,
                timeout=120,
                check=True,
            )
            payload = json.loads(completed.stdout)
        self.assertEqual(len(payload["records"]), 4)
        self.assertEqual(
            [record["execution"]["stage"] for record in payload["records"]],
            ["quantize", "validate", "evaluate", "compare"],
        )
        self.assertEqual(
            payload["records"][0]["provenance"]["adapter_name"], "example-plugin-int4"
        )


if __name__ == "__main__":
    unittest.main()
