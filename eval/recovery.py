"""Recovery-rate arithmetic shared by compare and tests."""

from __future__ import annotations

from typing import Any

# Metrics where a lower number is better. Recovery stays "higher is better":
# a quantized PPL equal to the baseline scores 1.0, worse scores below 1.0.
LOWER_IS_BETTER = ("ppl", "perplexity", "loss", "cross_entropy")
NON_SCORE_SUFFIXES = ("_tokens", "_windows", "_seconds", "_bytes")
NON_SCORE_KEYS = frozenset({"tokens", "windows", "count"})


def is_lower_better(metric: str) -> bool:
    key = metric.lower()
    return key in LOWER_IS_BETTER or key.endswith(("_ppl", "_loss"))


def is_score(metric: str) -> bool:
    key = metric.lower()
    return key not in NON_SCORE_KEYS and not key.endswith(NON_SCORE_SUFFIXES)


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def recovery_ratio(baseline: Any, candidate: Any, *, lower_is_better: bool) -> float | None:
    """Return candidate-vs-baseline recovery, or None when not computable."""
    base = _number(baseline)
    cand = _number(candidate)
    if base is None or cand is None:
        return None
    if lower_is_better:
        if cand == 0:
            return None
        return base / cand
    if base == 0:
        return None
    return cand / base


def recovery_for_quality(
    baseline: dict[str, Any], candidate: dict[str, Any]
) -> dict[str, float]:
    """Per-metric recovery for keys present in both quality dictionaries."""
    ratios: dict[str, float] = {}
    for metric in sorted(set(baseline) & set(candidate)):
        if not is_score(metric):
            continue
        ratio = recovery_ratio(
            baseline[metric],
            candidate[metric],
            lower_is_better=is_lower_better(metric),
        )
        if ratio is not None:
            ratios[metric] = ratio
    return ratios
