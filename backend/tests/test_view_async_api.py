from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from app.models.schemas import AnnotationRecord, ImageRecord
from app.repositories import get_repo, set_repo
from app.repositories.duckdb_repo import DuckDBRepository


def test_async_view_query_reports_progress_and_pages(tmp_path: Path) -> None:
    previous = get_repo()
    repository = DuckDBRepository(str(tmp_path / "views.duckdb"))
    set_repo(repository)
    try:
        dataset = repository.create_dataset(
            name="async-view",
            source_uri="async.json",
            images=[
                ImageRecord(
                    id=1,
                    file_path="/tmp/a.jpg",
                    directory_name="cam",
                    width=20,
                    height=10,
                    aspect_ratio=2.0,
                ),
                ImageRecord(
                    id=2,
                    file_path="/tmp/b.jpg",
                    directory_name="cam",
                    width=20,
                    height=10,
                    aspect_ratio=2.0,
                ),
            ],
            annotations=[
                AnnotationRecord(
                    id=1,
                    image_id=1,
                    class_id=1,
                    class_name="car",
                    bbox_xywh=(0.0, 0.0, 4.0, 4.0),
                    area=16.0,
                    aspect_ratio=1.0,
                )
            ],
        )
        client = TestClient(app)
        started = client.post(
            f"/api/v1/views/{dataset.id}/query/async",
            json={"filters": [], "page": 1, "page_size": 1},
        )
        assert started.status_code == 200
        task_id = started.json()["task_id"]
        deadline = time.time() + 3.0
        status = started.json()
        while time.time() < deadline and status["state"] not in {"done", "failed"}:
            status = client.get(f"/api/v1/tasks/{task_id}").json()
            time.sleep(0.05)
        assert status["state"] == "done", status.get("message")
        assert status["result"]["total"] == 2
        assert len(status["result"]["images"]) == 1
        steps = {step["id"]: step for step in status.get("steps") or []}
        assert "filter" in steps
        sync = client.post(
            f"/api/v1/views/{dataset.id}/query",
            json={"filters": [], "page": 2, "page_size": 1},
        )
        assert sync.status_code == 200
        assert sync.json()["images"][0]["id"] == 2
        assert sync.json()["total"] == 2
    finally:
        set_repo(previous)
        repository.close()
