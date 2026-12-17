"""API tests using a fake workflow (no LLM/PubMed calls)."""
from __future__ import annotations

import time
from pathlib import Path

import anndata as ad
import numpy as np
import scipy.sparse as sp
from fastapi.testclient import TestClient

from app.backend.main import create_app
from app.backend.task_store import TaskStore


def _tiny_h5ad(tmp_path: Path) -> Path:
    adata = ad.AnnData(
        X=sp.csr_matrix(np.ones((2, 2), dtype=np.float32))
    )
    path = tmp_path / "tiny.h5ad"
    adata.write_h5ad(path)
    return path


class FakeWorkflow:
    def __init__(self, reports_root: Path):
        self.reports_root = reports_root
        self.calls: list[tuple] = []

    def run(self, user_query, *, dataset_uri=None, task_id=None, task_dir=None):
        self.calls.append((user_query, dataset_uri, task_id))
        report_path = self.reports_root / f"{task_id}.md"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("# fake report\n", encoding="utf-8")
        figures_dir = self.reports_root / "figures" / task_id
        figures_dir.mkdir(parents=True, exist_ok=True)
        (figures_dir / "qc.png").write_bytes(b"fake-png")
        return {
            "task_id": task_id,
            "status": "completed",
            "user_query": user_query,
            "dataset_uri": dataset_uri,
            "workflow_plan": {"task_type": "data_only"},
            "analysis_result": {"status": "success"},
            "literature_result": None,
            "review_result": {
                "status": "passed",
                "issues": [],
                "summary": "ok",
                "revision_target": "none",
            },
            "errors": [],
            "report_path": str(report_path),
        }


class FailingWorkflow:
    def run(self, user_query, *, dataset_uri=None, task_id=None, task_dir=None):
        raise RuntimeError("boom")


def _make_app(tmp_path: Path):
    reports_root = tmp_path / "reports"
    created: list[FakeWorkflow] = []

    def factory():
        workflow = FakeWorkflow(reports_root)
        created.append(workflow)
        return workflow

    app = create_app(
        db_path=tmp_path / "tasks.sqlite3",
        uploads_root=tmp_path / "uploads",
        reports_root=reports_root,
        workflow_factory=factory,
    )
    return app, reports_root, created


def _wait_for_task(
    client: TestClient, task_id: str, timeout: float = 5.0
) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        response = client.get(f"/tasks/{task_id}")
        assert response.status_code == 200
        payload = response.json()
        if payload["status"] in {
            "completed",
            "completed_with_issues",
            "blocked",
            "failed",
        }:
            return payload
        time.sleep(0.05)
    raise AssertionError("task did not finish in time")


def test_health(tmp_path: Path) -> None:
    app, _, _ = _make_app(tmp_path)
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}


def test_create_task_with_h5ad_and_artifacts(tmp_path: Path) -> None:
    app, _, created = _make_app(tmp_path)
    client = TestClient(app)
    h5ad = _tiny_h5ad(tmp_path)

    response = client.post(
        "/tasks",
        data={"user_query": "Run QC"},
        files={
            "file": (
                "tiny.h5ad",
                h5ad.read_bytes(),
                "application/octet-stream",
            )
        },
    )
    assert response.status_code == 202
    task_id = response.json()["task_id"]
    task = _wait_for_task(client, task_id)

    assert task["status"] == "completed"
    assert task["state"]["user_query"] == "Run QC"
    assert task["state"]["dataset_uri"].endswith("dataset.h5ad")
    assert task["report_url"] == f"/tasks/{task_id}/report"
    assert any(figure["name"] == "qc.png" for figure in task["figures"])
    assert created and created[0].calls

    report = client.get(task["report_url"])
    assert report.status_code == 200
    assert "# fake report" in report.text

    figure = client.get(f"/tasks/{task_id}/figures/qc.png")
    assert figure.status_code == 200
    assert figure.content == b"fake-png"

    tasks = client.get("/tasks").json()
    assert any(item["task_id"] == task_id for item in tasks)


def test_create_task_without_file(tmp_path: Path) -> None:
    app, _, _ = _make_app(tmp_path)
    client = TestClient(app)
    response = client.post(
        "/tasks", data={"user_query": "What does the literature say?"}
    )
    assert response.status_code == 202
    task = _wait_for_task(client, response.json()["task_id"])
    assert task["status"] == "completed"
    assert task["state"]["dataset_uri"] is None


def test_rejects_non_h5ad_and_invalid_h5ad(tmp_path: Path) -> None:
    app, _, _ = _make_app(tmp_path)
    client = TestClient(app)

    response = client.post(
        "/tasks",
        data={"user_query": "Run QC"},
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 400

    response = client.post(
        "/tasks",
        data={"user_query": "Run QC"},
        files={
            "file": (
                "broken.h5ad",
                b"not hdf5",
                "application/octet-stream",
            )
        },
    )
    assert response.status_code == 400


def test_rejects_empty_query(tmp_path: Path) -> None:
    app, _, _ = _make_app(tmp_path)
    client = TestClient(app)
    response = client.post("/tasks", data={"user_query": "   "})
    assert response.status_code == 400


def test_report_path_outside_reports_root_is_rejected(
    tmp_path: Path,
) -> None:
    app, reports_root, _ = _make_app(tmp_path)
    client = TestClient(app)
    outside = tmp_path / "outside.md"
    outside.write_text("# secret", encoding="utf-8")
    store = TaskStore(tmp_path / "tasks.sqlite3")
    store.create_task("outside", "q", status="completed")
    store.update_task("outside", report_path=str(outside), status="completed")
    response = client.get("/tasks/outside/report")
    assert response.status_code == 404


def test_failed_workflow_is_recorded(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "fail" / "tasks.sqlite3",
        uploads_root=tmp_path / "fail" / "uploads",
        reports_root=tmp_path / "fail" / "reports",
        workflow_factory=lambda: FailingWorkflow(),
    )
    client = TestClient(app)
    response = client.post("/tasks", data={"user_query": "Run QC"})
    assert response.status_code == 202
    task = _wait_for_task(client, response.json()["task_id"])
    assert task["status"] == "failed"
    assert "boom" in (task["error"] or "")


def test_task_store_roundtrip(tmp_path: Path) -> None:
    store = TaskStore(tmp_path / "store.sqlite3")
    store.create_task("t1", "query", status="queued")
    task = store.get_task("t1")
    assert task is not None
    assert task["status"] == "queued"
    assert task["dataset_path"] is None

    store.update_task("t1", status="running", dataset_path="x.h5ad")
    task = store.get_task("t1")
    assert task["status"] == "running"
    assert task["dataset_path"] == "x.h5ad"
    assert store.list_tasks()[0]["task_id"] == "t1"
