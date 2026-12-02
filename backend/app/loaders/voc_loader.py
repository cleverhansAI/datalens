from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.loaders.base import DatasetLoader, DatasetLoadResult, ValidationResult
from app.models.schemas import AnnotationRecord, ImageRecord


class VocDatasetLoader(DatasetLoader):
    def can_load(self, source: str) -> bool:
        path = Path(source)
        if path.suffix.lower() == ".xml":
            return True
        return path.is_dir() and any(path.glob("*.xml"))

    def validate(self, source: str, options: dict[str, Any]) -> ValidationResult:
        files = _xml_files(Path(source))
        if not files:
            return ValidationResult(valid=False, errors=[f"No VOC XML files in {source}"])
        return ValidationResult(valid=True)

    def load(
        self,
        source: str,
        options: dict[str, Any],
        progress_callback: Callable[[float, str], None] | None = None
    ) -> DatasetLoadResult:
        root = Path(source)
        files = _xml_files(root)
        image_root = Path(options["image_root"]) if options.get("image_root") else None
        images: list[ImageRecord] = []
        annotations: list[AnnotationRecord] = []
        next_annotation = 1
        for index, xml_path in enumerate(files, start=1):
            image, boxes, next_annotation = _read_xml(xml_path, index, next_annotation, image_root)
            if image is None:
                continue
            images.append(image)
            annotations.extend(boxes)
            if progress_callback and (index == 1 or index == len(files) or index % 20 == 0):
                progress_callback(index / max(len(files), 1), f"Read VOC files {index} of {len(files)}")
        return DatasetLoadResult(
            dataset_name=root.stem,
            source_uri=str(root),
            images=images,
            annotations=annotations
        )


def _xml_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(path.glob("*.xml"))


def _read_xml(
    path: Path,
    image_id: int,
    next_annotation: int,
    image_root: Path | None
) -> tuple[ImageRecord | None, list[AnnotationRecord], int]:
    tree = ET.parse(path)
    root = tree.getroot()
    filename = (root.findtext("filename") or "").strip()
    if not filename:
        return None, [], next_annotation
    width = int(float(root.findtext("size/width") or 0))
    height = int(float(root.findtext("size/height") or 0))
    file_path = str((image_root / filename) if image_root is not None else path.parent / filename)
    image = ImageRecord(
        id=image_id,
        file_path=file_path,
        directory_name=Path(file_path).parent.name,
        width=width,
        height=height,
        aspect_ratio=float(width / height) if height else 0.0
    )
    boxes: list[AnnotationRecord] = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "object").strip()
        box = obj.find("bndbox")
        if box is None:
            continue
        xmin = float(box.findtext("xmin") or 0)
        ymin = float(box.findtext("ymin") or 0)
        xmax = float(box.findtext("xmax") or 0)
        ymax = float(box.findtext("ymax") or 0)
        box_width = max(0.0, xmax - xmin)
        box_height = max(0.0, ymax - ymin)
        boxes.append(
            AnnotationRecord(
                id=next_annotation,
                image_id=image_id,
                class_id=0,
                class_name=name,
                bbox_xywh=(xmin, ymin, box_width, box_height),
                area=box_width * box_height,
                aspect_ratio=float(box_width / box_height) if box_height else 0.0
            )
        )
        next_annotation += 1
    return image, boxes, next_annotation
