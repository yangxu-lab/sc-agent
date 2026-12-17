"""FastAPI backend for SC-MAS.

Responsibilities:
- accept .h5ad uploads and natural-language task requests;
- run the LangGraph workflow in a background task;
- persist task status/results in SQLite;
- expose task status, report, and figure endpoints.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

import h5py
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from ..workflows import SCMASWorkflow
from .task_store import TaskStore

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MAX_UPLOAD_BYTES = 500 * 1024 * 1024
ALLOWED_FIGURE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def _validate_h5ad(path: Path) -> None:
    try:
        with h5py.File(path, "r") as handle:
            missing = [key for key in ("X", "obs", "var") if key not in handle]
    except OSError as exc:
        raise ValueError(f"Not a valid HDF5/.h5ad file: {exc}") from exc
    if missing:
        raise ValueError(
            "Not a valid AnnData .h5ad file: missing " + ", ".join(missing)
        )


async def _save_upload(
    upload: UploadFile, destination: Path, max_bytes: int
) -> int:
    destination.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with destination.open("wb") as handle:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(
                    "Uploaded file exceeds the "
                    f"{max_bytes // (1024 * 1024)} MB limit."
                )
            handle.write(chunk)
    return total


def run_task(
    task_id: str,
    user_query: str,
    dataset_path: str | None,
    store: TaskStore,
    workflow_factory: Callable[[], Any],
) -> None:
    try:
        store.update_task(task_id, status="running", error=None)
        workflow = workflow_factory()
        state = workflow.run(
            user_query,
            dataset_uri=dataset_path,
            task_id=task_id,
        )
        status = str(state.get("status") or "completed")
        error = (
            "; ".join(str(item) for item in state.get("errors") or [])
            or None
        )
        store.update_task(
            task_id,
            status=status,
            error=error,
            report_path=state.get("report_path"),
            result_json=json.dumps(state, ensure_ascii=False, default=str),
        )
    except Exception as exc:  # noqa: BLE001 - stored as task error
        store.update_task(task_id, status="failed", error=str(exc))


def create_app(
    *,
    db_path: str | Path | None = None,
    uploads_root: str | Path | None = None,
    reports_root: str | Path | None = None,
    workflow_factory: Callable[[], Any] | None = None,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
) -> FastAPI:
    db_path = Path(db_path or PROJECT_ROOT / "data" / "scmas.sqlite3")
    uploads_root = Path(uploads_root or PROJECT_ROOT / "data" / "uploads")
    reports_root = Path(reports_root or PROJECT_ROOT / "reports")
    uploads_root.mkdir(parents=True, exist_ok=True)
    reports_root.mkdir(parents=True, exist_ok=True)

    store = TaskStore(db_path)

    if workflow_factory is None:

        def workflow_factory() -> Any:
            return SCMASWorkflow(reports_root=reports_root)

    app = FastAPI(title="SC-MAS API", version="0.1.0")

    def _figure_entries(task_id: str) -> list[dict[str, str]]:
        figures_dir = reports_root / "figures" / task_id
        if not figures_dir.exists():
            return []
        return [
            {
                "name": path.name,
                "url": f"/tasks/{task_id}/figures/{path.name}",
            }
            for path in sorted(figures_dir.iterdir())
            if path.is_file()
            and path.suffix.lower() in ALLOWED_FIGURE_SUFFIXES
        ]

    @app.get("/")
    def root() -> dict[str, str]:
        return {"name": "SC-MAS API", "docs": "/docs", "health": "/health"}

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/tasks", status_code=202)
    async def create_task(
        background_tasks: BackgroundTasks,
        user_query: str = Form(...),
        file: UploadFile | None = File(default=None),
    ) -> dict[str, str]:
        query = user_query.strip()
        if not query:
            raise HTTPException(
                status_code=400, detail="user_query must not be empty."
            )

        task_id = uuid4().hex[:12]
        task_upload_dir = uploads_root / task_id
        dataset_path: str | None = None

        if file is not None:
            try:
                if file.filename:
                    filename = Path(file.filename).name
                    if not filename.lower().endswith(".h5ad"):
                        raise ValueError("Only .h5ad files are accepted.")
                    destination = task_upload_dir / "dataset.h5ad"
                    await _save_upload(file, destination, max_upload_bytes)
                    _validate_h5ad(destination)
                    dataset_path = str(destination)
            except Exception as exc:  # noqa: BLE001 - return 400
                shutil.rmtree(task_upload_dir, ignore_errors=True)
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            finally:
                await file.close()

        try:
            store.create_task(
                task_id, query, dataset_path=dataset_path, status="queued"
            )
        except Exception:
            shutil.rmtree(task_upload_dir, ignore_errors=True)
            raise

        background_tasks.add_task(
            run_task, task_id, query, dataset_path, store, workflow_factory
        )
        return {"task_id": task_id, "status": "queued"}

    @app.get("/tasks")
    def list_tasks(limit: int = 20) -> list[dict[str, Any]]:
        tasks = store.list_tasks(limit=limit)
        return [
            {
                "task_id": task["task_id"],
                "user_query": task["user_query"],
                "status": task["status"],
                "error": task["error"],
                "report_path": task["report_path"],
                "created_at": task["created_at"],
                "updated_at": task["updated_at"],
            }
            for task in tasks
        ]

    @app.get("/tasks/{task_id}")
    def get_task(task_id: str) -> dict[str, Any]:
        task = store.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="Task not found.")
        state = None
        if task.get("result_json"):
            try:
                state = json.loads(task["result_json"])
            except json.JSONDecodeError:
                state = None
        return {
            "task_id": task["task_id"],
            "status": task["status"],
            "user_query": task["user_query"],
            "error": task["error"],
            "report_url": (
                f"/tasks/{task_id}/report"
                if task.get("report_path")
                else None
            ),
            "figures": _figure_entries(task_id),
            "state": state,
            "created_at": task["created_at"],
            "updated_at": task["updated_at"],
        }

    @app.get("/tasks/{task_id}/report")
    def get_report(task_id: str) -> FileResponse:
        task = store.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="Task not found.")
        report_path = task.get("report_path")
        if not report_path:
            raise HTTPException(status_code=404, detail="Report not available.")
        path = Path(report_path).resolve()
        if not path.is_relative_to(reports_root.resolve()) or not path.is_file():
            raise HTTPException(status_code=404, detail="Report not available.")
        return FileResponse(
            path,
            media_type="text/markdown",
            filename=f"{task_id}.md",
        )

    @app.get("/tasks/{task_id}/figures/{filename}")
    def get_figure(task_id: str, filename: str) -> FileResponse:
        if Path(filename).name != filename:
            raise HTTPException(status_code=404, detail="Figure not found.")
        figures_dir = (reports_root / "figures" / task_id).resolve()
        path = (figures_dir / filename).resolve()
        if (
            not path.is_relative_to(figures_dir)
            or not path.is_file()
            or path.suffix.lower() not in ALLOWED_FIGURE_SUFFIXES
        ):
            raise HTTPException(status_code=404, detail="Figure not found.")
        return FileResponse(path)

    return app


app = create_app()
