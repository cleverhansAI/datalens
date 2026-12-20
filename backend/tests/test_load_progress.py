from __future__ import annotations

import json
from pathlib import Path

from app import repositories as repositories_module
from app.models.schemas import DatasetCreateRequest
from app.repositories import set_repo
from app.repositories.duckdb_repo import DuckDBRepository
from app.services.dataset_service import DatasetService
from app.services.load_progress import DATASET_LOAD_STEPS, VIEW_QUERY_STEPS, LoadProgress


def test_load_progress_shares_counts_with_later_steps() -> None:
    emitted: list[list[dict[str, object]]] = []

    def record(
        progress: float,
        message: str,
        completed: int | None = None,
        total: int | None = None,
        step: str | None = None,
        steps: list[dict[str, object]] | None = None,
    ) -> None:
        del progress, message, completed, total, step
        assert steps is not None
        emitted.append(steps)

    tracker = LoadProgress(record)
    tracker.define(DATASET_LOAD_STEPS)
    tracker.update("read", 1, 1)
    tracker.update("prepare_images", 0, 4)
    tracker.update("prepare_images", 4, 4)
    tracker.update("prepare_annotations", 3, 3)
    by_id = {str(step["id"]): step for step in emitted[-1]}
    assert by_id["prepare_images"]["state"] == "done"
    assert by_id["prepare_images"]["completed"] == 4
    assert by_id["measure"]["state"] == "pending"
    assert by_id["measure"]["total"] == 4
    assert by_id["write_images"]["total"] == 4
    assert by_id["prepare_annotations"]["state"] == "done"
    assert by_id["write_annotations"]["total"] == 3


def test_dataset_create_reports_each_step(tmp_path: Path) -> None:
    previous = repositories_module._repo
    repository = DuckDBRepository(str(tmp_path / "load.duckdb"))
    set_repo(repository)
    coco = {
        "images": [
            {"id": 0, "file_name": "missing.jpg", "width": 10, "height": 10},
            {"id": 1, "file_name": "also-missing.jpg", "width": 10, "height": 10},
        ],
        "annotations": [
            {"id": 1, "image_id": 0, "category_id": 1, "bbox": [0, 0, 1, 1]},
            {"id": 2, "image_id": 0, "category_id": 1, "bbox": [1, 1, 1, 1]},
            {"id": 3, "image_id": 1, "category_id": 1, "bbox": [0, 0, 2, 2]},
        ],
        "categories": [{"id": 1, "name": "car"}],
    }
    path = tmp_path / "annotations.json"
    path.write_text(json.dumps(coco), encoding="utf-8")
    seen: list[dict[str, dict[str, object]]] = []

    def record(
        progress: float,
        message: str,
        completed: int | None = None,
        total: int | None = None,
        step: str | None = None,
        steps: list[dict[str, object]] | None = None,
    ) -> None:
        del progress, message, completed, total, step
        if not steps:
            return
        seen.append({str(item["id"]): item for item in steps})

    try:
        dataset = DatasetService().create(
            DatasetCreateRequest(name="steps", coco_json_path=str(path)), progress_callback=record
        )
    finally:
        repository.close()
        set_repo(previous)
    assert dataset.image_count == 2
    assert dataset.annotation_count == 3
    final = seen[-1]
    for step_id in (
        "read",
        "prepare_images",
        "prepare_annotations",
        "measure",
        "write_images",
        "write_annotations",
    ):
        assert final[step_id]["state"] == "done"
    assert final["prepare_images"]["completed"] == 2
    assert final["prepare_annotations"]["completed"] == 3
    assert final["write_annotations"]["completed"] == 3
    assert any(
        snapshot["write_annotations"]["state"] == "pending"
        and snapshot["write_annotations"]["total"] == 3
        for snapshot in seen
    )
    assert any(snapshot["measure"]["state"] == "running" for snapshot in seen)


def test_view_query_steps_report_filter_progress() -> None:
    emitted: list[list[dict[str, object]]] = []

    def record(
        progress: float,
        message: str,
        completed: int | None = None,
        total: int | None = None,
        step: str | None = None,
        steps: list[dict[str, object]] | None = None,
    ) -> None:
        del progress, message, completed, total, step
        assert steps is not None
        emitted.append(steps)

    tracker = LoadProgress(record)
    tracker.define(VIEW_QUERY_STEPS)
    tracker.update("load", 1, 1)
    tracker.start("filter")
    tracker.update("filter", 40, 100)
    by_id = {str(step["id"]): step for step in tracker.steps}
    assert by_id["load"]["state"] == "done"
    assert by_id["filter"]["state"] == "running"
    assert by_id["filter"]["completed"] == 40
    assert by_id["filter"]["total"] == 100
    assert by_id["stats"]["state"] == "pending"
    assert emitted
