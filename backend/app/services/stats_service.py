from __future__ import annotations

from collections import Counter

from app.repositories import repo


class StatsService:
    def image_stats(self, dataset_id: str) -> dict:
        bundle = repo.get_dataset_bundle(dataset_id)
        widths = [img.width for img in bundle.images]
        heights = [img.height for img in bundle.images]
        aspects = [img.aspect_ratio for img in bundle.images]
        directory_counts = Counter(img.directory_name for img in bundle.images)
        tags = {tag for image in bundle.images for tag in image.tags}
        tags.update(tag for annotation in bundle.annotations for tag in annotation.tags)
        blur_values = [image.blur for image in bundle.images if image.blur is not None]
        brightness_values = [image.brightness for image in bundle.images if image.brightness is not None]
        catalog = _attribute_catalog(bundle.images)
        return {
            "image_count": len(bundle.images),
            "avg_width": sum(widths) / len(widths) if widths else 0,
            "avg_height": sum(heights) / len(heights) if heights else 0,
            "avg_aspect_ratio": sum(aspects) / len(aspects) if aspects else 0,
            "directory_distribution": dict(sorted(directory_counts.items())),
            "tags": sorted(tags),
            "attributes": [item for item in catalog if not _is_metadata_key(item["key"])],
            "metadata": [item for item in catalog if _is_metadata_key(item["key"])],
            "blur_min": min(blur_values) if blur_values else None,
            "blur_max": max(blur_values) if blur_values else None,
            "brightness_min": min(brightness_values) if brightness_values else None,
            "brightness_max": max(brightness_values) if brightness_values else None
        }

    def object_stats(self, dataset_id: str) -> dict:
        bundle = repo.get_dataset_bundle(dataset_id)
        areas = [ann.area for ann in bundle.annotations]
        bbox_widths = [ann.bbox_xywh[2] for ann in bundle.annotations]
        bbox_heights = [ann.bbox_xywh[3] for ann in bundle.annotations]
        class_counts = Counter(ann.class_name for ann in bundle.annotations)
        return {
            "object_count": len(bundle.annotations),
            "avg_area": sum(areas) / len(areas) if areas else 0,
            "class_distribution": dict(class_counts),
            "bbox_width_min": min(bbox_widths) if bbox_widths else 0,
            "bbox_width_max": max(bbox_widths) if bbox_widths else 0,
            "bbox_height_min": min(bbox_heights) if bbox_heights else 0,
            "bbox_height_max": max(bbox_heights) if bbox_heights else 0
        }


_METADATA_KEY_ORDER = (
    "camera_id",
    "metadata.thermal",
    "metadata.origin",
    "metadata.source",
    "metadata.camera_name",
    "metadata.scene_id",
    "metadata.scene_flags",
    "metadata.video_flags",
    "metadata.classes_not_present",
)
_CHIP_VALUE_LIMIT = 24


def _is_metadata_key(key: str) -> bool:
    return key == "camera_id" or key.startswith("metadata.")


def _attribute_catalog(images) -> list[dict]:
    grouped: dict[str, list] = {}
    image_counts: dict[str, int] = {}
    list_keys: set[str] = set()
    for image in images:
        for key, value in image.attributes.items():
            image_counts[key] = image_counts.get(key, 0) + 1
            if isinstance(value, list):
                list_keys.add(key)
                grouped.setdefault(key, []).extend(value)
            else:
                grouped.setdefault(key, []).append(value)
    catalog = []
    for key in _catalog_keys(grouped):
        values = grouped.get(key, [])
        catalog.append(_catalog_entry(key, values, image_counts.get(key, 0), key in list_keys))
    return catalog


def _catalog_keys(grouped: dict[str, list]) -> list[str]:
    remaining = sorted(key for key in grouped if key not in _METADATA_KEY_ORDER)
    ordered = [key for key in _METADATA_KEY_ORDER if key in grouped]
    return ordered + remaining


def _catalog_entry(key: str, values: list, image_count: int, is_list: bool) -> dict:
    counts = Counter(_catalog_value(value) for value in values if _catalog_value(value) is not None)
    unique_values = sorted(counts)
    numbers = [
        float(value)
        for value in values
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    all_numeric = bool(values) and len(numbers) == len(values)
    if is_list:
        return {
            "key": key,
            "kind": "list",
            "values": unique_values,
            "counts": dict(counts),
            "image_count": image_count,
        }
    if unique_values and set(unique_values) <= {"true", "false"}:
        return {
            "key": key,
            "kind": "boolean",
            "values": unique_values,
            "counts": dict(counts),
            "image_count": image_count,
        }
    if all_numeric and len(unique_values) > _CHIP_VALUE_LIMIT:
        return {
            "key": key,
            "kind": "number",
            "min": min(numbers),
            "max": max(numbers),
            "image_count": image_count,
        }
    if all_numeric:
        return {
            "key": key,
            "kind": "text",
            "values": unique_values,
            "counts": dict(counts),
            "min": min(numbers) if numbers else None,
            "max": max(numbers) if numbers else None,
            "image_count": image_count,
        }
    return {
        "key": key,
        "kind": "text",
        "values": unique_values,
        "counts": dict(counts),
        "image_count": image_count,
    }


def _catalog_value(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


stats_service = StatsService()
