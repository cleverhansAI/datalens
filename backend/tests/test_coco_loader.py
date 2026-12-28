from __future__ import annotations

import json
from pathlib import Path

from app.loaders.coco_loader import CocoDatasetLoader


def test_coco_loader_validate_and_load(tmp_path: Path) -> None:
    coco = {
        "images": [{"id": 1, "file_name": "images/sample.jpg", "width": 800, "height": 600}],
        "annotations": [{"id": 10, "image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40]}],
        "categories": [{"id": 1, "name": "car"}],
    }
    coco_path = tmp_path / "sample.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")

    loader = CocoDatasetLoader()
    result = loader.validate(str(coco_path), {"protocol": "file", "options": {}})
    assert result.valid
    progress_updates: list[tuple[float, str]] = []
    loaded = loader.load(
        str(coco_path),
        {"protocol": "file", "image_root": "/tmp/data", "options": {}},
        progress_callback=lambda progress, message: progress_updates.append((progress, message)),
    )
    assert loaded.dataset_name == "sample"
    assert len(loaded.images) == 1
    assert len(loaded.annotations) == 1
    assert loaded.images[0].directory_name == "images"
    assert progress_updates[0] == (1.0, "Reading annotations 1 of 1")
    assert progress_updates[-1] == (1.0, "Preparing annotations 1 of 1")
    assert any(message == "Preparing images 1 of 1" for _, message in progress_updates)


def test_coco_loader_reads_image_metadata(tmp_path: Path) -> None:
    coco = {
        "images": [
            {
                "id": 1,
                "file_name": "images/sample.jpg",
                "width": 800,
                "height": 600,
                "camera_id": 3,
                "metadata": {
                    "video_flags": ["ANNOTATION DRONE_COMPLETE"],
                    "scene_flags": ["EXTERN UAV_THERMAL_VAL", "LIGHTING DAY"],
                    "scene_id": 180880,
                    "camera_name": "UNKNOWN_THERMAL",
                    "thermal": True,
                    "origin": "external_dataset",
                    "source": "UAV_THERMAL_VAL",
                    "classes_not_present": [1],
                },
            }
        ],
        "annotations": [{"id": 10, "image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40]}],
        "categories": [{"id": 1, "name": "car"}],
    }
    coco_path = tmp_path / "metadata.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")

    loaded = CocoDatasetLoader().load(
        str(coco_path),
        {"protocol": "file", "image_root": "/tmp/data", "options": {}},
    )
    attributes = loaded.images[0].attributes
    assert attributes["camera_id"] == 3
    assert attributes["metadata.thermal"] == "true"
    assert attributes["metadata.origin"] == "external_dataset"
    assert attributes["metadata.source"] == "UAV_THERMAL_VAL"
    assert attributes["metadata.scene_id"] == 180880
    assert attributes["metadata.scene_flags"] == ["EXTERN UAV_THERMAL_VAL", "LIGHTING DAY"]
    assert attributes["metadata.classes_not_present"] == ["car"]
