"""L5 report export: method x metric matrix plus per-Run lineage.

Only :class:`RunStore` is read; the frontend contract (no raw SQLite access
from the browser) is unchanged. Recipe bodies are not stored in Run Records
by design, so the lineage exposes ``recipe_hash`` / ``config_hash`` and reads
the calibration manifest file when it is still present — it never invents the
recipe text.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from api.contract import BASELINE_ADAPTER, bits_for
from core.records import RunRecord
from core.store import RunStore
from eval.recovery import recovery_for_quality


def _safe_json(path: str | None) -> Any | None:
    if not path:
        return None
    candidate = Path(path)
    if not candidate.is_file():
        return None
    try:
        return json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _chain(store: RunStore, record: RunRecord) -> list[dict[str, Any]]:
    chain: list[dict[str, Any]] = []
    current: RunRecord | None = record
    seen: set[str] = set()
    while current is not None and current.run_id not in seen and len(chain) < 16:
        seen.add(current.run_id)
        chain.append(
            {
                "run_id": current.run_id,
                "stage": current.execution.stage,
                "status": current.execution.status,
            }
        )
        parent = current.parent_run_id
        current = store.get(parent) if parent else None
    return chain


def lineage_for(store: RunStore, record: RunRecord) -> dict[str, Any]:
    """One Run's full lineage: recipe → env → calibration → seed → metrics → artifacts."""
    provenance = record.provenance
    return {
        "run_id": record.run_id,
        "chain": _chain(store, record),
        "recipe": {
            "recipe_hash": provenance.recipe_hash,
            "config_hash": provenance.config_hash,
            "note": "recipe 正文不写回产物，只有 hash 进入 Run Record",
        },
        "environment": {
            "env_digest": provenance.env_digest,
            "code_commit": provenance.code_commit,
        },
        "calibration": {
            "manifest": provenance.calibration_manifest,
            "content": _safe_json(provenance.calibration_manifest),
        },
        "seed": provenance.seed,
        "model": {
            "model_id": provenance.model_id,
            "model_revision": provenance.model_revision,
        },
        "adapter": {
            "name": provenance.adapter_name,
            "version": provenance.adapter_version,
            "visibility": provenance.visibility,
        },
        "metrics": record.metrics.to_dict(),
        "artifacts": [artifact.to_dict() for artifact in record.artifacts],
    }


def build_report(store: RunStore, *, source: str = "") -> dict[str, Any]:
    records = store.list_runs()
    evaluations = [
        record
        for record in records
        if record.execution.stage == "evaluate"
        and record.execution.status == "succeeded"
    ]
    baseline = next(
        (
            record
            for record in evaluations
            if record.provenance.adapter_name == BASELINE_ADAPTER
        ),
        None,
    )
    rows: list[dict[str, Any]] = []
    for record in evaluations:
        quality = record.metrics.quality
        efficiency = record.metrics.efficiency
        is_baseline = record is baseline
        rows.append(
            {
                "run_id": record.run_id,
                "adapter_name": record.provenance.adapter_name,
                "visibility": record.provenance.visibility,
                "bits": bits_for(record.provenance.adapter_name),
                "ppl": quality.get("ppl"),
                "recovery": (
                    {}
                    if is_baseline or baseline is None
                    else recovery_for_quality(baseline.metrics.quality, quality)
                ),
                "weight_bytes": efficiency.get("weight_bytes"),
                "peak_vram_bytes": efficiency.get("peak_vram_bytes"),
            }
        )
    return {
        "source": source,
        "matrix": rows,
        "lineage": [lineage_for(store, record) for record in evaluations],
        "retained_runs": [
            {
                "run_id": record.run_id,
                "stage": record.execution.stage,
                "status": record.execution.status,
            }
            for record in records
            if record.execution.status != "succeeded"
        ],
    }


def _cell(value: Any) -> str:
    return "—" if value is None else str(value)


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Crucible 报告导出",
        "",
        f"> 数据源：{report['source'] or 'RunStore'}；本文件是视图导出，指标真值以 Run Record 为准。",
        "",
        "## 方法 × 指标矩阵",
        "",
        "| run_id | adapter | bits | PPL | recovery(PPL) | 权重 B | 峰值显存 B |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in report["matrix"]:
        recovery = row["recovery"].get("ppl")
        lines.append(
            "| {run_id} | {adapter} | {bits} | {ppl} | {recovery} | {weight} | {vram} |".format(
                run_id=row["run_id"],
                adapter=row["adapter_name"],
                bits=_cell(row["bits"]),
                ppl=_cell(row["ppl"]),
                recovery="—" if recovery is None else f"{recovery:.4f}",
                weight=_cell(row["weight_bytes"]),
                vram=_cell(row["peak_vram_bytes"]),
            )
        )
    lines += ["", "## Run 血缘", ""]
    for entry in report["lineage"]:
        lines += [
            f"### {entry['run_id']} ({entry['adapter']['name']})",
            "",
            "- 阶段链：" + " → ".join(item["stage"] for item in entry["chain"]),
            "- recipe hash：`{recipe_hash}` / config hash：`{config_hash}`".format(
                **entry["recipe"]
            ),
            "- 环境：`env_digest={env_digest}` / code_commit=`{code_commit}`".format(
                **entry["environment"]
            ),
            "- 校准集：`{manifest}`（内容随文件存在与否导出）".format(
                **entry["calibration"]
            ),
            f"- seed：{entry['seed']}",
            "- 指标：`quality={quality}` / `efficiency={efficiency}` / `diagnostic={diagnostic}`".format(
                **entry["metrics"]
            ),
            "- 产物：" + "、".join(
                f"`{item['artifact_uri']}` (sha256={item['artifact_sha256'][:12]}…)"
                for item in entry["artifacts"]
            ),
            "",
        ]
    lines += ["## 保留的非成功 Run", ""]
    if report["retained_runs"]:
        for item in report["retained_runs"]:
            lines.append(
                f"- `{item['run_id']}` stage={item['stage']} status={item['status']}"
            )
    else:
        lines.append("—")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Crucible report export")
    parser.add_argument("--db", default="runs/m2-methods/crucible.db")
    parser.add_argument("--out", default="report.md")
    parser.add_argument("--format", choices=("md", "json"), default=None)
    args = parser.parse_args()

    fmt = args.format or ("json" if args.out.endswith(".json") else "md")
    store = RunStore(args.db)
    report = build_report(store, source=args.db)
    store.close()
    text = (
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
        if fmt == "json"
        else render_markdown(report)
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"[report] {out} ({len(text.encode('utf-8'))} B, {len(report['matrix'])} rows)")


if __name__ == "__main__":
    main()
