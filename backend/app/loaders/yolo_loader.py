from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image

from app.loaders.base import DatasetLoader, DatasetLoadResult, ValidationResult
from app.models.schemas import AnnotationRecord, ImageRecord


class YoloDatasetLoader(DatasetLoader):
    def can_load(self, source: str) -> bool:
        path = Path(source)
        if not path.is_dir():
            return False
        return (path / "labels").is_dir() or any(path.glob("*.txt"))

    def validate(self, source: str, options: dict[str, Any]) -> ValidationResult:
        path = Path(source)
        if not path.is_dir():
            return ValidationResult(valid=False, errors=[f"YOLO source is not a directory: {source}"])
        labels = _labels_dir(path)
        if not any(labels.glob("*.txt")):
            return ValidationResult(valid=False, errors=[f"No YOLO label files in {labels}"])
        return ValidationResult(valid=True)

    def load(
        self,
        source: str,
        options: dict[str, Any],
        progress_callback: Callable[[float, str], None] | None = None
    ) -> DatasetLoadResult:
        root = Path(source)
        labels_dir = _labels_dir(root)
        images_dir = _images_dir(root, options.get("image_root"))
        names = _class_names(root)
        images: list[ImageRecord] = []
        annotations: list[AnnotationRecord] = []
        label_files = sorted(labels_dir.glob("*.txt"))
        next_annotation = 1
        for index, label_path in enumerate(label_files, start=1):
            image_path = _find_image(images_dir, label_path.stem)
            if image_path is None:
                continue
            width, height = _image_size(image_path)
            image_id = index
            images.append(
                ImageRecord(
                    id=image_id,
                    file_path=str(image_path),
                    directory_name=image_path.parent.name,
                    width=width,
                    height=height,
                    aspect_ratio=float(width / height) if height else 0.0
                )
            )
            annotations.extend(_boxes(label_path, image_id, width, height, names, next_annotation))
            next_annotation = (annotations[-1].id + 1) if annotations else next_annotation
            if progress_callback and (index == 1 or index == len(label_files) or index % 20 == 0):
                progress_callback(index / max(len(label_files), 1), f"Read YOLO labels {index} of {len(label_files)}")
        return DatasetLoadResult(
            dataset_name=root.name,
            source_uri=str(root),
            images=images,
            annotations=annotations
        )


def _labels_dir(root: Path) -> Path:
    labels = root / "labels"
    return labels if labels.is_dir() else root


def _images_dir(root: Path, image_root: str | None) -> Path:
    if image_root:
        return Path(image_root)
    images = root / "images"
    return images if images.is_dir() else root


def _class_names(root: Path) -> dict[int, str]:
    for candidate in (root / "classes.txt", root / "labels" / "classes.txt"):
        if not candidate.is_file():
            continue
        names = {}
        for index, line in enumerate(candidate.read_text(encoding="utf-8").splitlines()):
            cleaned = line.strip()
            if cleaned:
                names[index] = cleaned
        if names:
            return names
    return {}


def _find_image(images_dir: Path, stem: str) -> Path | None:
    for suffix in (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"):
        candidate = images_dir / f"{stem}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def _image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.size


def _boxes(
    label_path: Path,
    image_id: int,
    width: int,
    height: int,
    names: dict[int, str],
    next_id: int
) -> list[AnnotationRecord]:
    records = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        class_id = int(float(parts[0]))
        cx, cy, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        box_width = bw * width
        box_height = bh * height
        x = cx * width - box_width / 2
        y = cy * height - box_height / 2
        records.append(
            AnnotationRecord(
                id=next_id,
                image_id=image_id,
                class_id=class_id,
                class_name=names.get(class_id, f"class_{class_id}"),
                bbox_xywh=(x, y, box_width, box_height),
                area=box_width * box_height,
                aspect_ratio=float(box_width / box_height) if box_height else 0.0
            )
        )
        next_id += 1
    return records
