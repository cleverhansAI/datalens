from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from app.models.schemas import (
    AnnotationRecord,
    FilterClause,
    ImageRecord,
    PredictionFilter,
    PredictionLoadRequest,
    PredictionSummaryRequest,
    ViewSpec,
)
from app.repositories import get_repo, set_repo
from app.repositories.duckdb_repo import DuckDBRepository
from app.services import prediction_service as prediction_module
from app.services.detection_eval import Box, match_predictions
from app.services.prediction_service import prediction_service
from app.services.view_service import QueryCancelled, view_service


def _use_repo(tmp_path: Path):
    repository = DuckDBRepository(str(tmp_path / "predictions.duckdb"))
    previous = get_repo()
    set_repo(repository)
    prediction_service._invalidate("unused")
    return repository, previous


def _restore(previous) -> None:
    set_repo(previous)


def test_load_summary_and_worst_slice(tmp_path: Path) -> None:
    repository, previous = _use_repo(tmp_path)
    try:
        coco_path = tmp_path / "annotations.json"
        coco_path.write_text(
            json.dumps({"categories": [{"id": 1, "name": "drone"}, {"id": 2, "name": "ignore"}]}),
            encoding="utf-8",
        )
        images = []
        annotations = []
        for image_id in range(1, 11):
            images.append(
                ImageRecord(
                    id=image_id,
                    file_path=f"/tmp/{image_id}.jpg",
                    directory_name="tmp",
                    width=100,
                    height=100,
                    aspect_ratio=1.0,
                )
            )
            annotations.append(
                AnnotationRecord(
                    id=image_id,
                    image_id=image_id,
                    class_id=1,
                    class_name="drone",
                    bbox_xywh=(0.0, 0.0, 10.0, 10.0),
                    area=100.0,
                    aspect_ratio=1.0,
                )
            )
        dataset = repository.create_dataset(
            name="preds", source_uri=str(coco_path), images=images, annotations=annotations
        )
        detections = [
            {"image_id": image_id, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9}
            for image_id in range(1, 10)
        ]
        detections.append({"image_id": 99, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.4})
        detection_path = tmp_path / "detections.json"
        detection_path.write_text(json.dumps(detections), encoding="utf-8")
        run = prediction_service.load(
            dataset.id, PredictionLoadRequest(path=str(detection_path), name="sky")
        )
        assert run.detection_count == 9
        assert run.unknown_image_count == 1
        assert prediction_service.list_runs(dataset.id)[0].name == "sky"

        summary = prediction_service.summary(
            dataset.id,
            PredictionSummaryRequest(
                run_ids=[run.id], score_threshold=0.3, iou_threshold=0.5, class_name="drone"
            ),
        )
        assert summary.runs[0].tp == 9
        assert summary.runs[0].fn == 1
        assert summary.runs[0].pr_curve
        assert len(summary.runs[0].calibration) == 15
        assert "starts at score" in summary.note

        view = view_service.query(
            dataset.id,
            ViewSpec(page=1, page_size=20),
            prediction_filter=PredictionFilter(
                active_run_id=run.id,
                visible_run_ids=[run.id],
                classes=["drone"],
                max_side=50,
                percentile=10,
                metric="miss_rate",
                worst=True,
            ),
        )
        assert [image.id for image in view.images] == [10]
        assert view.predictions == []
        assert view.gt_matches[0].outcome == "fn"
    finally:
        repository.close()
        _restore(previous)


def test_open_run_draws_visible_boxes_without_ranking_the_dataset(
    tmp_path: Path, monkeypatch
) -> None:
    repository, previous = _use_repo(tmp_path)
    try:
        dataset = repository.create_dataset(
            name="page",
            source_uri=str(tmp_path / "annotations.json"),
            images=[
                ImageRecord(
                    id=1,
                    file_path="/tmp/1.jpg",
                    directory_name="tmp",
                    width=100,
                    height=100,
                    aspect_ratio=1.0,
                ),
                ImageRecord(
                    id=2,
                    file_path="/tmp/2.jpg",
                    directory_name="tmp",
                    width=100,
                    height=100,
                    aspect_ratio=1.0,
                ),
            ],
            annotations=[
                AnnotationRecord(
                    id=1,
                    image_id=1,
                    class_id=1,
                    class_name="car",
                    bbox_xywh=(0.0, 0.0, 10.0, 10.0),
                    area=100.0,
                    aspect_ratio=1.0,
                )
            ],
        )
        detection_path = tmp_path / "detections.json"
        detection_path.write_text(
            json.dumps(
                [
                    {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.95},
                    {"image_id": 2, "category_id": 1, "bbox": [5, 5, 8, 8], "score": 0.4},
                ]
            ),
            encoding="utf-8",
        )
        run = prediction_service.load(
            dataset.id, PredictionLoadRequest(path=str(detection_path), name="page")
        )

        def explode(*_args, **_kwargs):
            raise AssertionError("ranked the whole dataset")

        monkeypatch.setattr(prediction_service, "_slice_map", explode)
        monkeypatch.setattr(prediction_service, "_matches_for", explode)
        view = view_service.query(
            dataset.id,
            ViewSpec(page=1, page_size=1),
            prediction_filter=PredictionFilter(active_run_id=run.id, visible_run_ids=[run.id]),
        )
        assert [image.id for image in view.images] == [1]
        assert [(box.image_id, box.class_name, box.score) for box in view.predictions] == [
            (1, "car", 0.95)
        ]
    finally:
        repository.close()
        _restore(previous)


def test_class_slice_draws_selected_predictions_and_combines_metrics(tmp_path: Path) -> None:
    repository, previous = _use_repo(tmp_path)
    try:
        images = [
            ImageRecord(
                id=1,
                file_path="/tmp/1.jpg",
                directory_name="tmp",
                width=200,
                height=200,
                aspect_ratio=1.0,
            )
        ]
        annotations = [
            AnnotationRecord(
                id=1,
                image_id=1,
                class_id=1,
                class_name="drone",
                bbox_xywh=(0.0, 0.0, 10.0, 10.0),
                area=100.0,
                aspect_ratio=1.0,
            ),
            AnnotationRecord(
                id=2,
                image_id=1,
                class_id=2,
                class_name="bird",
                bbox_xywh=(40.0, 40.0, 10.0, 10.0),
                area=100.0,
                aspect_ratio=1.0,
            ),
        ]
        dataset = repository.create_dataset(
            name="mixed",
            source_uri=str(tmp_path / "annotations.json"),
            images=images,
            annotations=annotations,
        )
        detection_path = tmp_path / "detections.json"
        detection_path.write_text(
            json.dumps(
                [
                    {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9},
                    {"image_id": 1, "category_id": 2, "bbox": [40, 40, 10, 10], "score": 0.8},
                ]
            ),
            encoding="utf-8",
        )
        run = prediction_service.load(
            dataset.id, PredictionLoadRequest(path=str(detection_path), name="mixed")
        )
        summary = prediction_service.summary(
            dataset.id,
            PredictionSummaryRequest(
                run_ids=[run.id], score_threshold=0.3, iou_threshold=0.5, class_names=["drone"]
            ),
        )
        assert summary.class_names == ["drone"]
        assert summary.runs[0].tp == 1
        assert summary.runs[0].fn == 0
        assert summary.runs[0].fp == 0
        by_class = {row.class_name: row for row in summary.runs[0].per_class}
        assert set(by_class) == {"drone", "bird"}
        assert by_class["drone"].tp == 1
        assert by_class["bird"].tp == 1

        view = view_service.query(
            dataset.id,
            ViewSpec(page=1, page_size=20),
            prediction_filter=PredictionFilter(
                active_run_id=run.id, visible_run_ids=[run.id], classes=["drone"]
            ),
        )
        assert {annotation.class_name for annotation in view.annotations} == {"drone", "bird"}
        assert {box.class_name for box in view.predictions} == {"drone"}
    finally:
        repository.close()
        _restore(previous)


def test_save_progress_tracks_each_batch(tmp_path: Path) -> None:
    repository, previous = _use_repo(tmp_path)
    repository._prediction_insert_batch = 2
    try:
        images = [
            ImageRecord(
                id=image_id,
                file_path=f"/tmp/{image_id}.jpg",
                directory_name="tmp",
                width=100,
                height=100,
                aspect_ratio=1.0,
            )
            for image_id in range(1, 7)
        ]
        dataset = repository.create_dataset(
            name="preds",
            source_uri=str(tmp_path / "annotations.json"),
            images=images,
            annotations=[],
        )
        detections = [
            {"image_id": image_id, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9}
            for image_id in range(1, 7)
        ]
        detection_path = tmp_path / "detections.json"
        detection_path.write_text(json.dumps(detections), encoding="utf-8")
        updates: list[tuple[float, int | None, int | None, str]] = []

        def record(
            progress: float, message: str, completed: int | None = None, total: int | None = None
        ) -> None:
            updates.append((progress, completed, total, message))

        run = prediction_service.load(
            dataset.id,
            PredictionLoadRequest(path=str(detection_path), name="sky"),
            progress_callback=record,
        )
        saving = [item for item in updates if item[3].startswith("Saving boxes")]
        assert run.detection_count == 6
        assert saving[0] == (0.25, 0, 6, "Saving boxes (0 / 6)")
        assert saving[-1][0] == 1.0
        assert saving[-1][1:3] == (6, 6)
        assert all(item[1] is not None and item[1] < 6 for item in saving[:-1])
        reported = [item[1] for item in saving]
        assert reported == sorted(reported)
        assert all(
            item[0] <= 0.25
            for item in updates
            if not item[3].startswith("Saving") and not item[3].startswith("Loaded")
        )
    finally:
        repository.close()
        _restore(previous)


def test_failure_crop_embedding_projects_parent_image(tmp_path: Path, monkeypatch) -> None:
    from PIL import Image

    from app.models.schemas import EmbeddingModelSpec, EmbeddingRunRequest, FailureCropSpec
    from app.services.embedding_service import embedding_service

    repository, previous = _use_repo(tmp_path)
    monkeypatch.setattr(
        embedding_service,
        "_output_dir",
        lambda dataset_id, model_id, run_id: tmp_path / "embeddings" / run_id,
    )
    try:
        image_path = tmp_path / "frame.png"
        Image.new("RGB", (64, 64), (20, 40, 80)).save(image_path)
        dataset = repository.create_dataset(
            name="crops",
            source_uri=str(tmp_path / "missing.json"),
            images=[
                ImageRecord(
                    id=1,
                    file_path=str(image_path),
                    directory_name="tmp",
                    width=64,
                    height=64,
                    aspect_ratio=1.0,
                )
            ],
            annotations=[],
        )
        detection_path = tmp_path / "detections.json"
        detection_path.write_text(
            json.dumps([{"image_id": 1, "category_id": 1, "bbox": [4, 4, 12, 12], "score": 0.8}]),
            encoding="utf-8",
        )
        run = prediction_service.load(
            dataset.id, PredictionLoadRequest(path=str(detection_path), name="sky")
        )
        embedded = embedding_service.run(
            EmbeddingRunRequest(
                dataset_id=dataset.id,
                model=EmbeddingModelSpec(
                    provider="custom", model_id="crop-test", mode="crop", batch_size=2
                ),
                failure_crops=FailureCropSpec(
                    prediction_filter=PredictionFilter(
                        active_run_id=run.id, visible_run_ids=[run.id], false_alarms=True
                    ),
                    outcomes=["background"],
                    max_crops=10,
                ),
            )
        )
        projection = embedding_service.get_projection(embedded.id)
        assert len(projection["points"]) == 1
        point = projection["points"][0]
        assert point["image_id"] == 1
        assert point["outcome"] == "background"
        assert point["class_name"] == "class_1"
    finally:
        repository.close()
        _restore(previous)


def test_match_predictions_reports_box_progress() -> None:
    ground_truth = [
        Box(id=1, image_id=1, class_id=1, class_name="car", bbox=(0.0, 0.0, 10.0, 10.0))
    ]
    predictions = [
        Box(id=2, image_id=1, class_id=1, class_name="car", bbox=(0.0, 0.0, 10.0, 10.0), score=0.9)
    ]
    seen: list[tuple[int, int]] = []
    match_predictions(
        ground_truth,
        predictions,
        iou_threshold=0.5,
        ignored_classes=set(),
        on_progress=lambda done, total: seen.append((done, total)),
    )
    assert seen[0] == (0, 2)
    assert seen[-1] == (2, 2)


def test_summary_progress_skips_an_unfiltered_view(tmp_path: Path) -> None:
    repository, previous = _use_repo(tmp_path)
    try:
        images = [
            ImageRecord(
                id=1,
                file_path="/tmp/1.jpg",
                directory_name="tmp",
                width=100,
                height=100,
                aspect_ratio=1.0,
            )
        ]
        annotations = [
            AnnotationRecord(
                id=1,
                image_id=1,
                class_id=1,
                class_name="drone",
                bbox_xywh=(0.0, 0.0, 10.0, 10.0),
                area=100.0,
                aspect_ratio=1.0,
            )
        ]
        dataset = repository.create_dataset(
            name="progress",
            source_uri=str(tmp_path / "annotations.json"),
            images=images,
            annotations=annotations,
        )
        detection_path = tmp_path / "detections.json"
        detection_path.write_text(
            json.dumps([{"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9}]),
            encoding="utf-8",
        )
        run = prediction_service.load(
            dataset.id, PredictionLoadRequest(path=str(detection_path), name="sky")
        )
        seen: list[list[dict]] = []

        def record(_progress: float, _message: str, **kwargs) -> None:
            steps = kwargs.get("steps")
            if steps:
                seen.append(steps)

        def fail_resolve(*_args, **_kwargs):
            raise AssertionError("an unfiltered view should not be resolved")

        original = view_service.resolve
        view_service.resolve = fail_resolve
        try:
            summary = prediction_service.summary(
                dataset.id,
                PredictionSummaryRequest(
                    run_ids=[run.id],
                    score_threshold=0.3,
                    iou_threshold=0.5,
                    view=ViewSpec(),
                ),
                progress_callback=record,
            )
        finally:
            view_service.resolve = original
        assert summary.runs[0].tp == 1
        last = {step["id"]: step for step in seen[-1]}
        assert last["match"]["state"] == "done"
        assert last["match"]["total"] == 2
        assert last["ap"]["state"] == "done"
        assert last["ap"]["total"] > last["match"]["total"]
        assert last["view"]["total"] == 0

        limited = prediction_service.summary(
            dataset.id,
            PredictionSummaryRequest(
                run_ids=[run.id],
                score_threshold=0.3,
                iou_threshold=0.5,
                view=ViewSpec(
                    filters=[FilterClause(field="directory", operator="eq", value="missing")]
                ),
            ),
        )
        assert limited.runs[0].tp == 0
        assert "current view" in limited.note
    finally:
        repository.close()
        _restore(previous)


def _metric_dataset(tmp_path: Path):
    images = [
        ImageRecord(
            id=1,
            file_path="/tmp/1.jpg",
            directory_name="cam",
            width=100,
            height=100,
            aspect_ratio=1.0,
        ),
        ImageRecord(
            id=2,
            file_path="/tmp/2.jpg",
            directory_name="other",
            width=100,
            height=100,
            aspect_ratio=1.0,
        ),
    ]
    annotations = [
        AnnotationRecord(
            id=1,
            image_id=1,
            class_id=1,
            class_name="drone",
            bbox_xywh=(0.0, 0.0, 10.0, 10.0),
            area=100.0,
            aspect_ratio=1.0,
        ),
        AnnotationRecord(
            id=2,
            image_id=2,
            class_id=1,
            class_name="drone",
            bbox_xywh=(0.0, 0.0, 10.0, 10.0),
            area=100.0,
            aspect_ratio=1.0,
        ),
    ]
    repository = DuckDBRepository(str(tmp_path / "metrics.duckdb"))
    previous = get_repo()
    set_repo(repository)
    dataset = repository.create_dataset(
        name="metrics",
        source_uri=str(tmp_path / "annotations.json"),
        images=images,
        annotations=annotations,
    )
    detection_path = tmp_path / "detections.json"
    detection_path.write_text(
        json.dumps(
            [
                {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9},
                {"image_id": 2, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.8},
            ]
        ),
        encoding="utf-8",
    )
    run = prediction_service.load(
        dataset.id, PredictionLoadRequest(path=str(detection_path), name="sky")
    )
    return repository, previous, dataset, run


def _wait_for_task(client: TestClient, task_id: str) -> dict:
    deadline = time.time() + 3.0
    status = client.get(f"/api/v1/tasks/{task_id}").json()
    while time.time() < deadline and status["state"] not in {"done", "failed"}:
        time.sleep(0.02)
        status = client.get(f"/api/v1/tasks/{task_id}").json()
    return status


def test_view_query_does_not_cancel_metric_summary(tmp_path: Path) -> None:
    repository, previous, dataset, run = _metric_dataset(tmp_path)
    gate = threading.Event()
    original = prediction_service.summary

    def blocked_summary(*args, **kwargs):
        gate.wait(2.0)
        return original(*args, **kwargs)

    prediction_service.summary = blocked_summary  # type: ignore[method-assign]
    try:
        client = TestClient(app)
        started = client.post(
            f"/api/v1/datasets/{dataset.id}/predictions/summary/async",
            json={"run_ids": [run.id], "score_threshold": 0.3, "iou_threshold": 0.5},
        )
        assert started.status_code == 200
        view = client.post(
            f"/api/v1/views/{dataset.id}/query/async",
            json={"filters": [], "page": 1, "page_size": 1},
        )
        assert view.status_code == 200
        gate.set()
        status = _wait_for_task(client, started.json()["task_id"])
        assert status["state"] == "done", status.get("message")
        assert status["result"]["runs"][0]["tp"] == 2
    finally:
        gate.set()
        prediction_service.summary = original  # type: ignore[method-assign]
        repository.close()
        _restore(previous)


def test_identical_metric_requests_share_one_task(tmp_path: Path) -> None:
    repository, previous, dataset, run = _metric_dataset(tmp_path)
    gate = threading.Event()
    original = prediction_service.summary

    def blocked_summary(*args, **kwargs):
        gate.wait(2.0)
        return original(*args, **kwargs)

    prediction_service.summary = blocked_summary  # type: ignore[method-assign]
    try:
        client = TestClient(app)
        payload = {"run_ids": [run.id], "score_threshold": 0.3, "iou_threshold": 0.5}
        first = client.post(
            f"/api/v1/datasets/{dataset.id}/predictions/summary/async",
            json=payload,
        )
        second = client.post(
            f"/api/v1/datasets/{dataset.id}/predictions/summary/async",
            json=payload,
        )
        assert first.json()["task_id"] == second.json()["task_id"]
        gate.set()
        status = _wait_for_task(client, first.json()["task_id"])
        assert status["state"] == "done", status.get("message")
    finally:
        gate.set()
        prediction_service.summary = original  # type: ignore[method-assign]
        repository.close()
        _restore(previous)


def test_changed_metric_scope_cancels_the_previous_summary(tmp_path: Path) -> None:
    repository, previous, dataset, run = _metric_dataset(tmp_path)
    try:
        request = PredictionSummaryRequest(
            run_ids=[run.id],
            score_threshold=0.3,
            iou_threshold=0.5,
        )
        prediction_service.enqueue_summary(dataset.id, request)
        generation = prediction_service.current_metric_generation(dataset.id)

        def bump_on_progress(_progress: float, _message: str, **_kwargs) -> None:
            with prediction_service._job_lock:
                prediction_service._metric_generation[dataset.id] = generation + 1

        try:
            prediction_service.summary(
                dataset.id,
                request,
                progress_callback=bump_on_progress,
                generation=generation,
            )
        except QueryCancelled as exc:
            assert str(exc) == "Metric calculation cancelled"
        else:
            raise AssertionError("a superseded metric job should cancel")
    finally:
        repository.close()
        _restore(previous)


def test_score_change_reuses_in_flight_average_precision(tmp_path: Path) -> None:
    repository, previous, dataset, run = _metric_dataset(tmp_path)
    calls = {"count": 0}
    original = prediction_module.class_average_precision
    started = threading.Event()
    release = threading.Event()

    def slow_ap(*args, **kwargs):
        calls["count"] += 1
        started.set()
        release.wait(2.0)
        return original(*args, **kwargs)

    prediction_module.class_average_precision = slow_ap
    results: list[object] = []
    errors: list[BaseException] = []

    def run_summary(score: float) -> None:
        try:
            results.append(
                prediction_service.summary(
                    dataset.id,
                    PredictionSummaryRequest(
                        run_ids=[run.id],
                        score_threshold=score,
                        iou_threshold=0.5,
                    ),
                )
            )
        except BaseException as exc:
            errors.append(exc)

    try:
        first = threading.Thread(target=run_summary, args=(0.3,))
        second = threading.Thread(target=run_summary, args=(0.5,))
        first.start()
        assert started.wait(2.0)
        second.start()
        time.sleep(0.05)
        release.set()
        first.join(2.0)
        second.join(2.0)
        assert errors == []
        assert len(results) == 2
        assert calls["count"] == 1
    finally:
        release.set()
        prediction_module.class_average_precision = original
        repository.close()
        _restore(previous)
