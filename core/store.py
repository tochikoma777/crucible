"""SQLite-backed Run Record store (design doc §3.4: L4, append-only)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from core.errors import DuplicateRunError
from core.hashing import canonical_json
from core.records import RunRecord

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id          TEXT PRIMARY KEY,
    stage           TEXT NOT NULL,
    status          TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    artifact_sha256 TEXT,
    payload         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_stage  ON runs(stage);
CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);
CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at);
"""


class RunStore:
    """Append-only store. There is deliberately no delete method.

    Failed and interrupted runs are kept; retention is part of the contract,
    not a housekeeping detail.
    """

    def __init__(self, path: str | Path = "crucible.db") -> None:
        self.path = str(path)
        self._is_memory = self.path == ":memory:"
        self._conn = sqlite3.connect(self.path)
        self._conn.row_factory = sqlite3.Row
        if not self._is_memory:
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    # -- lifecycle ---------------------------------------------------------
    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> RunStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- writes ------------------------------------------------------------
    def save(self, record: RunRecord) -> None:
        """Persist a record. Re-saving the identical payload is a no-op."""
        record.validate()
        payload = canonical_json(record.to_dict())
        artifact_sha = (
            record.artifacts[0].artifact_sha256 if record.artifacts else None
        )
        with self._conn:
            cursor = self._conn.execute(
                """
                INSERT OR IGNORE INTO runs
                    (run_id, stage, status, created_at, artifact_sha256, payload)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    record.run_id,
                    record.execution.stage,
                    record.execution.status,
                    record.created_at,
                    artifact_sha,
                    payload,
                ),
            )
            if cursor.rowcount == 1:
                return
        row = self._conn.execute(
            "SELECT payload FROM runs WHERE run_id = ?", (record.run_id,)
        ).fetchone()
        if row is None:  # pragma: no cover - defensive
            raise DuplicateRunError(f"run_id {record.run_id} vanished during save")
        if row["payload"] != payload:
            raise DuplicateRunError(
                f"run_id {record.run_id} already exists with different content"
            )

    # -- reads -------------------------------------------------------------
    def get(self, run_id: str) -> RunRecord | None:
        row = self._conn.execute(
            "SELECT payload FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is None:
            return None
        return RunRecord.from_json(row["payload"])

    def list_runs(
        self,
        *,
        stage: str | None = None,
        status: str | None = None,
        limit: int | None = None,
    ) -> list[RunRecord]:
        clauses: list[str] = []
        params: list[object] = []
        if stage is not None:
            clauses.append("stage = ?")
            params.append(stage)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT payload FROM runs {where} ORDER BY created_at ASC, run_id ASC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        rows = self._conn.execute(sql, params).fetchall()
        return [RunRecord.from_json(row["payload"]) for row in rows]

    def count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS n FROM runs").fetchone()
        return int(row["n"])
