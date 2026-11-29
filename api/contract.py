"""L5 data contract for the panel (design doc §6).

The HTTP layer returns L4 Run Records unchanged. Chart fields that are not
stored in the schema (recovery, bitwidth) are derived here from real records:
they are view data, never written back into a Run Record. No SQLite row and no
raw table column crosses this boundary.
"""

from __future__ import annotations

import re
from typing import Any

from core.records import RunRecord
from eval.recovery import recovery_for_quality

BASELINE_ADAPTER = "prebuilt-fp16"
_W_BITS = re.compile(r"w(\d+)a\d+", re.IGNORECASE)
_LAYER_ERROR_WARNING = "mock 占位：metrics.diagnostic.layer_error 尚无真值；evaluate 采到真值后自动切换"


def record_dict(record: RunRecord) -> dict[str, Any]:
    """The L4 schema as-is: the only record payload the frontend may consume."""
    return record.to_dict()


def runs_payload(records: list[RunRecord]) -> dict[str, Any]:
    return {"runs": [record_dict(record) for record in records]}


def parse_record(payload: dict[str, Any]) -> RunRecord:
    """Round-trip through the schema; used by the API tests as a contract check."""
    return RunRecord.from_dict(payload)


def bits_for(adapter_name: str) -> int | None:
    """Derive weight bitwidth from the adapter name (view-only, not a schema field)."""
    if adapter_name == BASELINE_ADAPTER:
        return 16
    match = _W_BITS.search(adapter_name)
    return int(match.group(1)) if match else None


def _evaluate_points(records: list[RunRecord]) -> list[dict[str, Any]]:
    evals = [
        record
        for record in records
        if record.execution.stage == "evaluate"
        and record.execution.status == "succeeded"
        and "ppl" in record.metrics.quality
    ]
    baseline = next(
        (record for record in evals if record.provenance.adapter_name == BASELINE_ADAPTER),
        None,
    )
    points: list[dict[str, Any]] = []
    for record in evals:
        recovery = None
        if baseline is not None:
            recovery = recovery_for_quality(
                baseline.metrics.quality, record.metrics.quality
            ).get("ppl")
        efficiency = record.metrics.efficiency
        points.append(
            {
                "run_id": record.run_id,
                "created_at": record.created_at,
                "adapter_name": record.provenance.adapter_name,
                "backend": record.execution.backend,
                "visibility": record.provenance.visibility,
                "bits": bits_for(record.provenance.adapter_name),
                "ppl": record.metrics.quality.get("ppl"),
                "recovery": recovery,
                "weight_bytes": efficiency.get("weight_bytes"),
                "ttft_seconds": efficiency.get("ttft_seconds"),
                "tokens_per_second": efficiency.get("tokens_per_second"),
            }
        )
    return points


def _layer_error_points(
    records: list[RunRecord],
) -> tuple[list[dict[str, Any]], str | None]:
    """Derive real per-layer diagnostic rows; one group per adapter_name."""
    points: list[dict[str, Any]] = []
    metric: str | None = None
    for record in records:
        if record.execution.stage != "evaluate" or record.execution.status != "succeeded":
            continue
        payload = record.metrics.diagnostic.get("layer_error")
        if not isinstance(payload, dict):
            continue
        layers = payload.get("layers")
        if not isinstance(layers, list) or not layers:
            continue
        metric = metric or payload.get("metric")
        for row in layers:
            if not isinstance(row, dict) or "layer" not in row or "error" not in row:
                continue
            value = row["error"]
            if not isinstance(value, (int, float)):
                continue
            points.append(
                {
                    "run_id": record.run_id,
                    "created_at": record.created_at,
                    "adapter_name": record.provenance.adapter_name,
                    "layer": f"L{row['layer']}",
                    "group": record.provenance.adapter_name,
                    "error": value,
                }
            )
    return points, metric


def chart_payload(
    records: list[RunRecord],
    *,
    layer_error_mock: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """View data for the four charts, all derived from real Run Records.

    ``layer_error`` is collected by the M7 evaluator. Until a real record has
    it, a supplied mock table is explicitly flagged so the UI cannot present
    it as measured data.
    """
    points = _evaluate_points(records)
    real_layer_points, layer_metric = _layer_error_points(records)
    if real_layer_points:
        layer_sensitivity: dict[str, Any] = {
            "points": real_layer_points,
            "mock": False,
            "warning": None,
            "metric": layer_metric,
            "note": "真实逐层诊断；点图下钻到单次 Run",
        }
    else:
        layer_sensitivity = {
            "points": layer_error_mock or [],
            "mock": True,
            "warning": _LAYER_ERROR_WARNING,
            "metric": None,
            "note": "无真实逐层诊断时回退到 mock",
        }
    return {
        "pareto": {
            "points": points,
            "x": "recovery",
            "y": "weight_bytes",
            "group_by": "backend",
            "note": "CPU 与 GPU 吞吐按 backend 分组，不进同一张图直接比较",
        },
        "bitwidth": {
            "points": points,
            "x": "bits",
            "y": "recovery",
            "note": "bits 由 adapter_name 派生，不是 Run Record 字段",
        },
        "layer_sensitivity": layer_sensitivity,
        "lineage": {
            "by_run_id": {record.run_id: record_dict(record) for record in records},
        },
    }
