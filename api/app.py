"""L5 FastAPI service: Run Records over HTTP (design doc §6).

The frontend only sees JSON produced by :mod:`api.contract`; it never opens the
SQLite file. ``CRUCIBLE_DB`` (or the ``db`` query parameter) selects the store.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from api.contract import chart_payload, record_dict, runs_payload
from core.store import RunStore

DEFAULT_DB = Path("runs/m2-methods/crucible.db")

app = FastAPI(title="Crucible panel API", version="0.4.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)


def _db_path(db: str | None) -> Path:
    return Path(db) if db else Path(os.environ.get("CRUCIBLE_DB", str(DEFAULT_DB)))


@app.get("/runs")
def list_runs(
    stage: str | None = Query(None),
    status: str | None = Query(None),
    limit: int | None = Query(None, ge=1),
    db: str | None = Query(None),
) -> dict[str, Any]:
    with RunStore(_db_path(db)) as store:
        records = store.list_runs(stage=stage, status=status, limit=limit)
    return runs_payload(records)


@app.get("/runs/{run_id}")
def get_run(run_id: str, db: str | None = Query(None)) -> dict[str, Any]:
    with RunStore(_db_path(db)) as store:
        record = store.get(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    return record_dict(record)


@app.get("/charts")
def charts(
    stage: str | None = Query(None),
    status: str | None = Query(None),
    limit: int | None = Query(None, ge=1),
    db: str | None = Query(None),
) -> dict[str, Any]:
    with RunStore(_db_path(db)) as store:
        records = store.list_runs(stage=stage, status=status, limit=limit)
    return chart_payload(records)
