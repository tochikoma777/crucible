"""Recovery-rate direction tests."""

from __future__ import annotations

import unittest

from eval.recovery import is_lower_better, recovery_for_quality, recovery_ratio


class RecoveryTest(unittest.TestCase):
    def test_lower_is_better_ppl_uses_baseline_over_candidate(self) -> None:
        self.assertEqual(
            recovery_ratio(10.0, 12.5, lower_is_better=True), 0.8
        )

    def test_higher_is_better_accuracy_uses_candidate_over_baseline(self) -> None:
        self.assertEqual(
            recovery_ratio(0.50, 0.45, lower_is_better=False), 0.9
        )

    def test_identical_scores_recover_to_one(self) -> None:
        self.assertEqual(recovery_ratio(10.0, 10.0, lower_is_better=True), 1.0)
        self.assertEqual(recovery_ratio(0.5, 0.5, lower_is_better=False), 1.0)

    def test_zero_and_non_numeric_are_not_computable(self) -> None:
        self.assertIsNone(recovery_ratio(0.0, 1.0, lower_is_better=False))
        self.assertIsNone(recovery_ratio(1.0, 0.0, lower_is_better=True))
        self.assertIsNone(recovery_ratio(None, 1.0, lower_is_better=True))
        self.assertIsNone(recovery_ratio(True, 1.0, lower_is_better=True))

    def test_metric_name_sets_direction(self) -> None:
        self.assertTrue(is_lower_better("ppl"))
        self.assertTrue(is_lower_better("wikitext_ppl"))
        self.assertTrue(is_lower_better("val_loss"))
        self.assertFalse(is_lower_better("accuracy"))

    def test_recovery_for_quality_only_uses_shared_numeric_keys(self) -> None:
        ratios = recovery_for_quality(
            {"ppl": 10.0, "accuracy": 0.5, "note": "x"},
            {"ppl": 12.5, "accuracy": 0.45, "extra": 1.0},
        )
        self.assertEqual(ratios, {"ppl": 0.8, "accuracy": 0.9})

    def test_counts_and_durations_are_not_scores(self) -> None:
        ratios = recovery_for_quality(
            {"ppl": 10.0, "ppl_tokens": 100, "ppl_windows": 2},
            {"ppl": 12.5, "ppl_tokens": 200, "ppl_windows": 4},
        )
        self.assertEqual(ratios, {"ppl": 0.8})


if __name__ == "__main__":
    unittest.main()
