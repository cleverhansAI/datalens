from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from app import repositories as repositories_module
from app.models.schemas import DatasetCreateRequest, StorageOptions
from app.repositories import set_repo
from app.repositories.duckdb_repo import DuckDBRepository
from app.services.dataset_service import DatasetService
from app.services.quality_service import quality_service


def test_import_skips_image_measurement_until_score_images(tmp_path: Path) -> None:
    image_root = tmp_path / "images"
    image_root.mkdir()
    Image.new("RGB", (16, 12), (40, 90, 160)).save(image_root / "a.jpg", quality=90)
    coco_path = tmp_path / "annotations.json"
    coco_path.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "a.jpg", "width": 16, "height": 12}],
                "annotations": [],
                "categories": []
            }
        ),
        encoding="utf-8"
    )
    previous = repositories_module._repo
    repository = DuckDBRepository(str(tmp_path / "quality.duckdb"))
    set_repo(repository)
    try:
        dataset = DatasetService().create(
            DatasetCreateRequest(
                name="quality",
                coco_json_path=str(coco_path),
                storage=StorageOptions(protocol="file", image_root=str(image_root))
            )
        )
        imported = repository.get_dataset_bundle(dataset.id).images[0]
        assert imported.avg_hue is None
        assert imported.phash is None
        assert imported.blur is None
        assert imported.brightness is None

        progress: list[tuple[int | None, int | None]] = []

        def record(
            fraction: float,
            message: str,
            completed: int | None = None,
            total: int | None = None,
            step: str | None = None,
            steps: list | None = None
        ) -> None:
            del fraction, message, step, steps
            progress.append((completed, total))

        result = quality_service.score_appearance(dataset.id, progress_callback=record)
        scored = repository.get_dataset_bundle(dataset.id).images[0]
        assert result["updated"] == 1
        assert scored.avg_hue is not None
        assert scored.phash
        assert scored.blur is not None
        assert scored.brightness is not None
        assert progress[-1] == (1, 1)
    finally:
        repository.close()
        set_repo(previous)
