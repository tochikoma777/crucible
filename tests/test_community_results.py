"""Community result schema: validation, derived recovery, protocol parity."""

from __future__ import annotations

import ast
import copy
import json
import subprocess
import sys
import unittest
from pathlib import Path

from ci import community_results
from ci.community_results import (
    SCHEMA_ID,
    CommunityResultError,
    load_result,
    protocol_mismatches,
    recovery_ppl,
    validate_result,
)

FIXTURE = Path(__file__).parent / "fixtures" / "community_result.json"


def sample() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


class CommunityResultValidateTest(unittest.TestCase):
    def test_committed_fixture_is_the_real_m2_gptq_run(self) -> None:
        result = load_result(str(FIXTURE))
        self.assertEqual(result["schema"], SCHEMA_ID)
        self.assertEqual(result["metrics"]["ppl"], 11.802404955150477)
        self.assertEqual(result["artifact"]["format"], "compressed-tensors")
        self.assertEqual(len(result["artifact"]["sha256"]), 64)

    def test_validation_returns_the_callers_data_untouched(self) -> None:
        data = sample()
        before = copy.deepcopy(data)
        returned = validate_result(data)
        self.assertIs(returned, data)
        self.assertEqual(data, before)

    def test_optional_sections_may_be_absent(self) -> None:
        data = sample()
        for key in ("baseline_ppl", "crucible", "notes"):
            data.pop(key)
        self.assertIsNone(recovery_ppl(validate_result(data)))

    def test_rejects_wrong_schema_id(self) -> None:
        data = sample()
        data["schema"] = "crucible-community-result/2"
        with self.assertRaisesRegex(CommunityResultError, "schema must be"):
            validate_result(data)

    def test_rejects_unknown_keys_at_every_level(self) -> None:
        for path, key in (
            ((), "recovery"),
            (("method",), "group_size"),
            (("model",), "size"),
            (("protocol",), "seed"),
            (("metrics",), "recovery"),
            (("artifact",), "size_bytes"),
            (("crucible",), "db"),
        ):
            with self.subTest(path=path, key=key):
                data = sample()
                target: dict = data
                for part in path:
                    target = target[part]
                target[key] = 1
                with self.assertRaisesRegex(CommunityResultError, "unknown keys"):
                    validate_result(data)

    def test_rejects_floating_model_revision(self) -> None:
        for ref in ("main", "Master", "latest", "HEAD"):
            with self.subTest(ref=ref):
                data = sample()
                data["model"]["revision"] = ref
                with self.assertRaisesRegex(CommunityResultError, "model.revision"):
                    validate_result(data)

    def test_rejects_floating_dataset_revision(self) -> None:
        data = sample()
        data["protocol"]["revision"] = "main"
        with self.assertRaisesRegex(CommunityResultError, "protocol.revision"):
            validate_result(data)

    def test_rejects_visibility_outside_the_contract(self) -> None:
        data = sample()
        data["method"]["visibility"] = "greybox"
        with self.assertRaisesRegex(CommunityResultError, "method.visibility"):
            validate_result(data)

    def test_rejects_non_finite_or_non_positive_ppl(self) -> None:
        for value in (float("nan"), float("inf"), 0, -3.2, True, "11.8", None):
            with self.subTest(value=value):
                data = sample()
                data["metrics"]["ppl"] = value
                with self.assertRaisesRegex(CommunityResultError, "metrics.ppl"):
                    validate_result(data)

    def test_rejects_non_finite_json_text(self) -> None:
        # json.loads accepts the NaN literal; the schema must still refuse it.
        text = FIXTURE.read_text(encoding="utf-8").replace(
            "11.802404955150477", "NaN"
        )
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.json"
            path.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(CommunityResultError, "metrics.ppl must be finite"):
                load_result(str(path))

    def test_rejects_bad_artifact_digest_and_format(self) -> None:
        data = sample()
        data["artifact"]["sha256"] = "a" * 63
        with self.assertRaisesRegex(CommunityResultError, "artifact.sha256"):
            validate_result(data)
        data = sample()
        data["artifact"]["sha256"] = "G" * 64
        with self.assertRaisesRegex(CommunityResultError, "artifact.sha256"):
            validate_result(data)
        data = sample()
        data["artifact"]["format"] = "onnx"
        with self.assertRaisesRegex(CommunityResultError, "artifact.format"):
            validate_result(data)

    def test_rejects_non_positive_protocol_counts(self) -> None:
        for key in ("seq_len", "windows"):
            for value in (0, -1, 512.0, True):
                with self.subTest(key=key, value=value):
                    data = sample()
                    data["protocol"][key] = value
                    with self.assertRaisesRegex(CommunityResultError, key):
                        validate_result(data)

    def test_rejects_empty_required_text(self) -> None:
        data = sample()
        data["method"]["name"] = "  "
        with self.assertRaisesRegex(CommunityResultError, "method.name"):
            validate_result(data)
        data = sample()
        data["model"] = None
        with self.assertRaisesRegex(CommunityResultError, "model must be an object"):
            validate_result(data)

    def test_rejects_negative_optional_metric(self) -> None:
        data = sample()
        data["metrics"]["ttft_seconds"] = -0.1
        with self.assertRaisesRegex(CommunityResultError, "metrics.ttft_seconds"):
            validate_result(data)


class CommunityResultCompareTest(unittest.TestCase):
    def test_recovery_is_derived_not_submitted(self) -> None:
        result = validate_result(sample())
        self.assertAlmostEqual(recovery_ppl(result), 0.9432, places=4)
        self.assertEqual(recovery_ppl(result), 11.131953238457237 / 11.802404955150477)

    def test_protocol_mismatches_lists_only_differing_fields(self) -> None:
        left = validate_result(sample())
        right = copy.deepcopy(left)
        self.assertEqual(protocol_mismatches(left, right), [])
        right["protocol"]["windows"] = 32
        right["protocol"]["device"] = "cpu"  # not part of the comparability core
        self.assertEqual(protocol_mismatches(left, right), ["windows"])

    def test_module_never_touches_the_run_store(self) -> None:
        # Static import check: the exchange layer must not depend on storage.
        tree = ast.parse(Path(community_results.__file__).read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
        project_imports = {name for name in imported if name.split(".")[0] in {"core", "runners", "api", "methods", "eval", "backends"}}
        self.assertEqual(project_imports, {"core.errors", "core.records"})


class CommunityResultCliTest(unittest.TestCase):
    def test_cli_reports_ok_with_derived_recovery(self) -> None:
        completed = subprocess.run(
            [sys.executable, "-m", "ci.community_results", str(FIXTURE)],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        self.assertIn("[community] OK", completed.stdout)
        self.assertIn("recovery_ppl=0.9432", completed.stdout)

    def test_cli_fails_with_exit_code_1_on_bad_result(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(json.dumps({"schema": SCHEMA_ID}), encoding="utf-8")
            completed = subprocess.run(
                [sys.executable, "-m", "ci.community_results", str(path)],
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
        self.assertEqual(completed.returncode, 1)
        self.assertIn("[community] FAIL", completed.stderr)


if __name__ == "__main__":
    unittest.main()
