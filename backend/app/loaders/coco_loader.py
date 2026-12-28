from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.loaders.base import DatasetLoader, DatasetLoadResult, ValidationResult
from app.models.schemas import AnnotationRecord, ImageRecord
from app.services.load_progress import notify_progress
from app.storage.fsspec_adapter import StorageAdapter


class CocoDatasetLoader(DatasetLoader):
    def can_load(self, source: str) -> bool:
        return source.endswith(".json")

    def validate(self, source: str, options: dict[str, Any]) -> ValidationResult:
        storage = StorageAdapter(
            protocol=options.get("protocol", "file"), options=options.get("options")
        )
        if not storage.exists(source):
            return ValidationResult(valid=False, errors=[f"COCO file not found: {source}"])
        try:
            with storage.open(source, "r") as f:
                payload = json.load(f)
        except Exception as exc:
            return ValidationResult(valid=False, errors=[f"Invalid COCO JSON: {exc}"])

        required = {"images", "annotations", "categories"}
        missing = required.difference(set(payload.keys()))
        if missing:
            return ValidationResult(valid=False, errors=[f"Missing keys: {sorted(missing)}"])
        return ValidationResult(valid=True)

    def load(
        self,
        source: str,
        options: dict[str, Any],
        progress_callback: Callable[..., None] | None = None,
    ) -> DatasetLoadResult:
        storage = StorageAdapter(
            protocol=options.get("protocol", "file"), options=options.get("options")
        )
        image_root = options.get("image_root")
        with storage.open(source, "r") as f:
            payload = json.load(f)

        image_count = len(payload["images"])
        annotation_count = len(payload["annotations"])
        if hasattr(progress_callback, "reserve"):
            progress_callback.reserve("prepare_images", image_count)
            progress_callback.reserve("prepare_annotations", annotation_count)
            progress_callback.reserve("write_images", image_count)
            progress_callback.reserve("write_annotations", annotation_count)
        _report(progress_callback, "read", "Reading annotations", 1, 1)

        categories = {
            cat["id"]: cat.get("name", f"class_{cat['id']}") for cat in payload["categories"]
        }
        attribute_keys = _attribute_keys(payload["images"])
        category_names = {int(cat_id): name for cat_id, name in categories.items()}
        images: list[ImageRecord] = []
        annotations: list[AnnotationRecord] = []
        image_stride = _stride(image_count)
        annotation_stride = _stride(annotation_count)
        _report(progress_callback, "prepare_images", "Preparing images", 0, image_count)

        for index, image in enumerate(payload["images"], start=1):
            file_path = storage.join(image_root, image["file_name"])
            width = int(image.get("width", 0))
            height = int(image.get("height", 0))
            aspect_ratio = float(width / height) if height > 0 else 0.0
            images.append(
                ImageRecord(
                    id=int(image["id"]),
                    file_path=file_path,
                    directory_name=StorageAdapter.last_directory_name(file_path),
                    width=width,
                    height=height,
                    aspect_ratio=aspect_ratio,
                    tags=_tag_list(image),
                    attributes=_image_attributes(image, attribute_keys, category_names),
                )
            )
            if index == 1 or index == image_count or index % image_stride == 0:
                _report(progress_callback, "prepare_images", "Preparing images", index, image_count)

        _report(
            progress_callback, "prepare_annotations", "Preparing annotations", 0, annotation_count
        )
        for index, ann in enumerate(payload["annotations"], start=1):
            x, y, w, h = [float(v) for v in ann.get("bbox", [0, 0, 0, 0])]
            area = float(ann.get("area", w * h))
            aspect_ratio = float(w / h) if h > 0 else 0.0
            class_id = int(ann["category_id"])
            annotations.append(
                AnnotationRecord(
                    id=int(ann["id"]),
                    image_id=int(ann["image_id"]),
                    class_id=class_id,
                    class_name=categories.get(class_id, f"class_{class_id}"),
                    bbox_xywh=(x, y, w, h),
                    area=area,
                    aspect_ratio=aspect_ratio,
                    tags=_tag_list(ann),
                    polygon=_polygon(ann),
                )
            )
            if index == 1 or index == annotation_count or index % annotation_stride == 0:
                _report(
                    progress_callback,
                    "prepare_annotations",
                    "Preparing annotations",
                    index,
                    annotation_count,
                )

        dataset_name = Path(source).stem
        return DatasetLoadResult(
            dataset_name=dataset_name, source_uri=source, images=images, annotations=annotations
        )


def _stride(count: int) -> int:
    if count <= 200:
        return 1
    return max(1, count // 200)


def _report(
    callback: Callable[..., None] | None, step: str, label: str, completed: int, total: int
) -> None:
    if total <= 0 and completed <= 0:
        message = label
        fraction = 1.0
    else:
        message = f"{label} {completed} of {total}"
        fraction = 0.0 if total <= 0 else completed / total
    notify_progress(callback, fraction, message, completed=completed, total=total, step=step)


_SKIP_IMAGE_KEYS = {
    "id",
    "file_name",
    "width",
    "height",
    "coco_url",
    "flickr_url",
    "license",
    "dataset_id",
    "tags",
    "datalens_tags",
    "metadata",
}
_MAX_ATTRIBUTE_KEYS = 16


def _attribute_keys(images: list[dict[str, Any]]) -> list[str]:
    keys: list[str] = []
    for image in images:
        for key, value in image.items():
            if key in _SKIP_IMAGE_KEYS or not _is_scalar(value) or key in keys:
                continue
            keys.append(str(key))
            if len(keys) == _MAX_ATTRIBUTE_KEYS:
                return keys
    return keys


def _image_attributes(
    image: dict[str, Any], keys: list[str], category_names: dict[int, str]
) -> dict[str, Any]:
    values = _attributes(image, keys)
    metadata = image.get("metadata")
    if isinstance(metadata, dict):
        values.update(_flatten_metadata(metadata, category_names))
    return values


def _attributes(image: dict[str, Any], keys: list[str]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for key in keys:
        value = image.get(key)
        scalar = _metadata_scalar(value)
        if scalar is not None:
            values[key] = scalar
    return values


def _flatten_metadata(
    metadata: dict[str, Any],
    category_names: dict[int, str],
    prefix: str = "metadata",
) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for raw_key, value in metadata.items():
        key = str(raw_key)
        path = f"{prefix}.{key}"
        if isinstance(value, dict):
            flat.update(_flatten_metadata(value, category_names, path))
            continue
        if isinstance(value, list):
            items = [
                item
                for item in (_metadata_list_item(key, entry, category_names) for entry in value)
                if item is not None
            ]
            flat[path] = items
            continue
        scalar = _metadata_scalar(value)
        if scalar is not None:
            flat[path] = scalar
    return flat


def _metadata_list_item(key: str, value: Any, category_names: dict[int, str]) -> Any:
    if key == "classes_not_present" and isinstance(value, int) and not isinstance(value, bool):
        return category_names.get(value, str(value))
    return _metadata_scalar(value)


def _metadata_scalar(value: Any) -> Any:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str) and value:
        return value
    return None


def _is_scalar(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    return isinstance(value, (str, int, float))


def _tag_list(record: dict[str, Any]) -> list[str]:
    raw = record.get("tags", record.get("datalens_tags", []))
    if not isinstance(raw, list):
        return []
    tags = []
    for tag in raw:
        if isinstance(tag, (str, int)) and str(tag).strip():
            tags.append(str(tag).strip())
    return tags


def _polygon(annotation: dict[str, Any]) -> list[list[float]] | None:
    segmentation = annotation.get("segmentation")
    if not isinstance(segmentation, list):
        return None
    rings: list[list[float]] = []
    for ring in segmentation:
        if not isinstance(ring, list) or not ring:
            continue
        if not all(
            isinstance(value, (int, float)) and not isinstance(value, bool) for value in ring
        ):
            continue
        rings.append([float(value) for value in ring])
    return rings or None
