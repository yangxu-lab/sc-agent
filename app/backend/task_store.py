"""SQLite task persistence for the SC-MAS API."""
from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any


class TaskStore:
    """Small SQLite store for task status and results."""

    UPDATABLE_FIELDS = {
        "status",
        "error",
        "report_path",
        "result_json",
        "dataset_path",
        "user_query",
    }

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    def _init_db(self) -> None:
        with closing(self._connect()) as connection:
            with connection:
                connection.execute("PRAGMA journal_mode=WAL")
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS tasks (
                        task_id TEXT PRIMARY KEY,
                        user_query TEXT NOT NULL,
                        dataset_path TEXT,
                        status TEXT NOT NULL,
                        error TEXT,
                        report_path TEXT,
                        result_json TEXT,
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL
                    )
                    """
                )

    def create_task(
        self,
        task_id: str,
        user_query: str,
        *,
        dataset_path: str | None = None,
        status: str = "queued",
    ) -> None:
        now = time.time()
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    """
                    INSERT INTO tasks (
                        task_id, user_query, dataset_path, status,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        task_id,
                        user_query,
                        dataset_path,
                        status,
                        now,
                        now,
                    ),
                )

    def update_task(self, task_id: str, **fields: Any) -> None:
        updates = {
            key: value
            for key, value in fields.items()
            if key in self.UPDATABLE_FIELDS
        }
        if not updates:
            return
        updates["updated_at"] = time.time()
        assignments = ", ".join(f"{key} = ?" for key in updates)
        values = [*updates.values(), task_id]
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    f"UPDATE tasks SET {assignments} WHERE task_id = ?",
                    values,
                )

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
        return dict(row) if row is not None else None

    def list_tasks(self, limit: int = 20) -> list[dict[str, Any]]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [dict(row) for row in rows]
