"""Stdlib tests for the layer_error diagnostic aggregation (no torch needed)."""

from __future__ import annotations

import unittest

from eval.harness import build_layer_error


class LayerErrorTest(unittest.TestCase):
    def test_empty_sums_produce_no_diagnostic(self) -> None:
        self.assertIsNone(build_layer_error([], 0, 64))
        self.assertIsNone(build_layer_error([1.0, 2.0], 0, 64))

    def test_sums_are_meaned_per_layer_with_six_decimals(self) -> None:
        payload = build_layer_error([3.0, 7.0], 2, 64)
        self.assertIsNotNone(payload)
        assert payload is not None
        self.assertEqual(payload["metric"], "relative_hidden_state_change")
        self.assertEqual(payload["aggregation"], "mean_over_tokens_then_windows")
        self.assertTrue(payload["baseline_free"])
        self.assertEqual(payload["windows"], 64)
        self.assertEqual(payload["tokens"], 2)
        self.assertEqual(payload["layers"], [
            {"layer": 1, "error": 1.5},
            {"layer": 2, "error": 3.5},
        ])
        self.assertIn("not FP16 reconstruction error", payload["note"])

    def test_layers_are_one_indexed_in_order(self) -> None:
        payload = build_layer_error([1.0, 2.0, 4.0], 1, 1)
        assert payload is not None
        self.assertEqual([row["layer"] for row in payload["layers"]], [1, 2, 3])
        self.assertEqual([row["error"] for row in payload["layers"]], [1.0, 2.0, 4.0])


if __name__ == "__main__":
    unittest.main()
