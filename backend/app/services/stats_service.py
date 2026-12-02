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
        return {
            "image_count": len(bundle.images),
            "avg_width": sum(widths) / len(widths) if widths else 0,
            "avg_height": sum(heights) / len(heights) if heights else 0,
            "avg_aspect_ratio": sum(aspects) / len(aspects) if aspects else 0,
            "directory_distribution": dict(sorted(directory_counts.items())),
            "tags": sorted(tags),
            "attributes": _attribute_catalog(bundle.images),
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


def _attribute_catalog(images) -> list[dict]:
    grouped: dict[str, list] = {}
    for image in images:
        for key, value in image.attributes.items():
            grouped.setdefault(key, []).append(value)
    catalog = []
    for key, values in sorted(grouped.items()):
        numbers = [float(value) for value in values if isinstance(value, (int, float)) and not isinstance(value, bool)]
        if numbers and len(numbers) == len(values):
            catalog.append({"key": key, "kind": "number", "min": min(numbers), "max": max(numbers)})
        else:
            catalog.append({"key": key, "kind": "text", "values": sorted({str(value) for value in values})})
    return catalog


stats_service = StatsService()
