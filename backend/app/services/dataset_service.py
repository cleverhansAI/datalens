from __future__ import annotations

from collections.abc import Callable

from app.loaders.registry import loader_registry
from app.models.schemas import DatasetCreateRequest
from app.repositories import repo
from app.services.load_progress import DATASET_LOAD_STEPS, LoadProgress
from app.services.quality_service import quality_service


class DatasetService:
    def create(
        self, request: DatasetCreateRequest, progress_callback: Callable[..., None] | None = None
    ):
        loader = loader_registry.resolve(request.coco_json_path)
        options = {
            "protocol": request.storage.protocol,
            "image_root": request.storage.image_root,
            "options": request.storage.options,
        }
        tracker = LoadProgress(progress_callback)
        if request.storage.protocol == "file":
            finder = getattr(repo, "find_by_source", None)
            if callable(finder):
                existing = finder(request.coco_json_path, request.storage.image_root)
                if existing is not None:
                    tracker.define([("saved", "Opening saved dataset")])
                    tracker.update("saved", 1, 1)
                    return existing
        tracker.define(DATASET_LOAD_STEPS)
        tracker.update("read", 0, 1)
        validation = loader.validate(request.coco_json_path, options)
        if not validation.valid:
            raise ValueError("; ".join(validation.errors))
        result = loader.load(request.coco_json_path, options, progress_callback=tracker)
        image_count = len(result.images)
        annotation_count = len(result.annotations)
        tracker.reserve("measure", image_count)
        tracker.reserve("write_images", image_count)
        tracker.reserve("write_annotations", annotation_count)
        if image_count:
            tracker.update("measure", 0, image_count)
            quality_service.fill_basic(
                result.images,
                on_progress=lambda done, total: tracker.update("measure", done, total),
            )
        tracker.update("measure", image_count, image_count)
        if image_count:
            tracker.update("write_images", 0, image_count)
        else:
            tracker.update("write_images", 0, 0)
        if annotation_count == 0:
            tracker.update("write_annotations", 0, 0)
        dataset = repo.create_dataset(
            name=request.name or result.dataset_name,
            source_uri=result.source_uri,
            images=result.images,
            annotations=result.annotations,
            progress_callback=tracker,
        )
        if image_count:
            tracker.update("write_images", image_count, image_count)
        if annotation_count:
            tracker.update("write_annotations", annotation_count, annotation_count)
        if request.storage.protocol == "file":
            writer = getattr(repo, "write_fingerprint", None)
            if callable(writer):
                writer(dataset.id, request.coco_json_path, request.storage.image_root)
        return dataset

    def list(self):
        return repo.list_datasets()


dataset_service = DatasetService()
