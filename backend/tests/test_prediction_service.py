from __future__ import annotations

import json
from pathlib import Path

from app.models.schemas import (
    AnnotationRecord,
    ImageRecord,
    PredictionFilter,
    PredictionLoadRequest,
    PredictionSummaryRequest,
    ViewSpec,
)
from app.repositories import get_repo, set_repo
from app.repositories.duckdb_repo import DuckDBRepository
from app.services.prediction_service import prediction_service
from app.services.view_service import view_service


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
            json.dumps(
                {
                    "categories": [
                        {"id": 1, "name": "drone"},
                        {"id": 2, "name": "ignore"}
                    ]
                }
            ),
            encoding="utf-8"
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
                    aspect_ratio=1.0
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
                    aspect_ratio=1.0
                )
            )
        dataset = repository.create_dataset(
            name="preds",
            source_uri=str(coco_path),
            images=images,
            annotations=annotations
        )
        detections = [
            {"image_id": image_id, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9}
            for image_id in range(1, 10)
        ]
        detections.append({"image_id": 99, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.4})
        detection_path = tmp_path / "detections.json"
        detection_path.write_text(json.dumps(detections), encoding="utf-8")
        run = prediction_service.load(
            dataset.id,
            PredictionLoadRequest(path=str(detection_path), name="sky")
        )
        assert run.detection_count == 9
        assert run.unknown_image_count == 1
        assert prediction_service.list_runs(dataset.id)[0].name == "sky"

        summary = prediction_service.summary(
            dataset.id,
            PredictionSummaryRequest(run_ids=[run.id], score_threshold=0.3, iou_threshold=0.5, class_name="drone")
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
                worst=True
            )
        )
        assert [image.id for image in view.images] == [10]
        assert view.predictions == []
        assert view.gt_matches[0].outcome == "fn"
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
                aspect_ratio=1.0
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
                aspect_ratio=1.0
            ),
            AnnotationRecord(
                id=2,
                image_id=1,
                class_id=2,
                class_name="bird",
                bbox_xywh=(40.0, 40.0, 10.0, 10.0),
                area=100.0,
                aspect_ratio=1.0
            )
        ]
        dataset = repository.create_dataset(
            name="mixed",
            source_uri=str(tmp_path / "annotations.json"),
            images=images,
            annotations=annotations
        )
        detection_path = tmp_path / "detections.json"
        detection_path.write_text(
            json.dumps(
                [
                    {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9},
                    {"image_id": 1, "category_id": 2, "bbox": [40, 40, 10, 10], "score": 0.8}
                ]
            ),
            encoding="utf-8"
        )
        run = prediction_service.load(dataset.id, PredictionLoadRequest(path=str(detection_path), name="mixed"))
        summary = prediction_service.summary(
            dataset.id,
            PredictionSummaryRequest(
                run_ids=[run.id],
                score_threshold=0.3,
                iou_threshold=0.5,
                class_names=["drone"]
            )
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
                active_run_id=run.id,
                visible_run_ids=[run.id],
                classes=["drone"]
            )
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
                aspect_ratio=1.0
            )
            for image_id in range(1, 7)
        ]
        dataset = repository.create_dataset(
            name="preds",
            source_uri=str(tmp_path / "annotations.json"),
            images=images,
            annotations=[]
        )
        detections = [
            {"image_id": image_id, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9}
            for image_id in range(1, 7)
        ]
        detection_path = tmp_path / "detections.json"
        detection_path.write_text(json.dumps(detections), encoding="utf-8")
        updates: list[tuple[float, int | None, int | None, str]] = []

        def record(progress: float, message: str, completed: int | None = None, total: int | None = None) -> None:
            updates.append((progress, completed, total, message))

        run = prediction_service.load(
            dataset.id,
            PredictionLoadRequest(path=str(detection_path), name="sky"),
            progress_callback=record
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
        lambda dataset_id, model_id, run_id: tmp_path / "embeddings" / run_id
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
                    aspect_ratio=1.0
                )
            ],
            annotations=[]
        )
        detection_path = tmp_path / "detections.json"
        detection_path.write_text(
            json.dumps([{"image_id": 1, "category_id": 1, "bbox": [4, 4, 12, 12], "score": 0.8}]),
            encoding="utf-8"
        )
        run = prediction_service.load(dataset.id, PredictionLoadRequest(path=str(detection_path), name="sky"))
        embedded = embedding_service.run(
            EmbeddingRunRequest(
                dataset_id=dataset.id,
                model=EmbeddingModelSpec(provider="custom", model_id="crop-test", mode="crop", batch_size=2),
                failure_crops=FailureCropSpec(
                    prediction_filter=PredictionFilter(
                        active_run_id=run.id,
                        visible_run_ids=[run.id],
                        false_alarms=True
                    ),
                    outcomes=["background"],
                    max_crops=10
                )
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
