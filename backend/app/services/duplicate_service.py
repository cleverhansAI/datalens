from __future__ import annotations

from app.repositories import repo
from app.services.embedding_service import embedding_service


class DuplicateService:
    def find_visual_duplicates(self, dataset_id: str) -> list[dict]:
        bundle = repo.get_dataset_bundle(dataset_id)
        by_hash: dict[str, list[int]] = {}
        for image in bundle.images:
            if image.phash is None:
                continue
            by_hash.setdefault(image.phash, []).append(image.id)
        groups = []
        for phash, ids in by_hash.items():
            if len(ids) > 1:
                groups.append({"kind": "phash", "key": phash, "image_ids": ids})
        return groups

    def find_embedding_duplicates(self, dataset_id: str, threshold: float = 0.98) -> list[dict]:
        run = embedding_service.latest_run_for_dataset(dataset_id)
        if run is None:
            return []
        similar = embedding_service.find_similar_pairs(run.id, threshold=threshold, limit=100)
        return [{"kind": "embedding", "pair": item["pair"], "score": item["score"]} for item in similar]

    def find_split_leaks(self, dataset_id: str, threshold: float = 0.98, run_id: str | None = None) -> list[dict]:
        run = embedding_service._get_embedding_run(run_id) if run_id else embedding_service.latest_run_for_dataset(dataset_id)
        if run is None:
            return []
        bundle = repo.get_dataset_bundle(dataset_id)
        tags_by_image = {image.id: _split_tags(image.tags) for image in bundle.images}
        neighbors = embedding_service.find_similar_pairs(run.id, threshold=threshold, limit=500)
        crops = embedding_service._crop_metadata(run)
        leaks = []
        for item in neighbors:
            left_id, right_id = item["pair"]
            left_image = _entity_image(left_id, crops)
            right_image = _entity_image(right_id, crops)
            left_splits = tags_by_image.get(left_image, set())
            right_splits = tags_by_image.get(right_image, set())
            if left_splits and right_splits and left_splits != right_splits:
                leaks.append(
                    {
                        "image_ids": [left_image, right_image],
                        "splits": sorted(left_splits | right_splits),
                        "score": item["score"]
                    }
                )
        return leaks


def _entity_image(entity_id: int, crops: dict[int, dict]) -> int:
    crop = crops.get(int(entity_id))
    if crop is None:
        return int(entity_id)
    return int(crop["image_id"])


def _split_tags(tags: list[str]) -> set[str]:
    splits = set()
    for tag in tags:
        cleaned = tag.strip().lower()
        if cleaned in {"train", "val", "validation", "test"}:
            splits.add("val" if cleaned == "validation" else cleaned)
        elif cleaned.startswith("split:"):
            name = cleaned.removeprefix("split:")
            splits.add("val" if name == "validation" else name)
    return splits


duplicate_service = DuplicateService()
