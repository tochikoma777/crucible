"""L6 recovery gate for PR smoke regression (stdlib only).

Checks that a method x metric matrix carries usable recovery data and, when
``--min-recovery`` is supplied, that every non-baseline method clears the
threshold. 0.95 is an external llmcompressor reference, NOT a Crucible default;
without the flag the gate only checks data integrity. Failure lines name the
matrix path and run id so a CI log locates the offending record.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

BASELINE_ADAPTER = "prebuilt-fp16"
RECOVERY_KEY = "recovery_ppl"


def check_matrix(
    matrix: dict[str, Any], *, min_recovery: float | None = None
) -> tuple[list[str], list[str]]:
    """Return (passes, failures) without printing or exiting."""
    rows = matrix.get("rows")
    passes: list[str] = []
    failures: list[str] = []
    if not isinstance(rows, list) or not rows:
        return passes, ["matrix has no rows"]

    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            failures.append(f"row[{index}] is not an object")
            continue
        run_id = str(row.get("run_id") or f"row[{index}]")
        adapter = str(row.get("adapter_name") or "")
        if adapter == BASELINE_ADAPTER:
            passes.append(f"baseline run={run_id}")
            continue
        recovery = row.get(RECOVERY_KEY)
        value: float | None = None
        if isinstance(recovery, (int, float)) and not isinstance(recovery, bool):
            value = float(recovery)
        if value is None:
            failures.append(f"run={run_id} adapter={adapter} {RECOVERY_KEY} missing")
            continue
        if not (0 < value < 100):
            failures.append(f"run={run_id} adapter={adapter} {RECOVERY_KEY} out of range: {value}")
            continue
        if min_recovery is not None and value < min_recovery:
            failures.append(
                f"run={run_id} adapter={adapter} {RECOVERY_KEY}={value} "
                f"below min_recovery={min_recovery}"
            )
            continue
        passes.append(f"run={run_id} adapter={adapter} {RECOVERY_KEY}={value}")
    return passes, failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Crucible PR recovery gate")
    parser.add_argument(
        "--matrix",
        default="tests/fixtures/recovery_matrix.json",
        help="method x metric matrix JSON (default: committed regression fixture)",
    )
    parser.add_argument(
        "--min-recovery",
        type=float,
        default=None,
        help="optional threshold; 0.95 is an external reference, not a default",
    )
    args = parser.parse_args()

    path = Path(args.matrix)
    try:
        matrix = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[gate] FAIL matrix={path} unreadable: {exc}", file=sys.stderr)
        raise SystemExit(1)

    passes, failures = check_matrix(matrix, min_recovery=args.min_recovery)
    threshold = "unset" if args.min_recovery is None else args.min_recovery
    print(f"[gate] matrix={path} threshold={threshold}")
    for line in passes:
        print(f"[gate] PASS {line}")
    for line in failures:
        print(f"[gate] FAIL matrix={path} {line}", file=sys.stderr)
    if failures:
        print(f"[gate] {len(failures)} failure(s)", file=sys.stderr)
        raise SystemExit(1)
    print(f"[gate] {len(passes)} row(s) OK")


if __name__ == "__main__":
    main()
