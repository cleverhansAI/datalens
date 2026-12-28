from __future__ import annotations

import hashlib
import json
import statistics
import threading
from collections import Counter
from collections.abc import Callable

from app.core.config import settings
from app.models.schemas import (
    AnnotationRecord,
    BoxCenterHeatmap,
    FilterClause,
    GroupCount,
    GtMatchRecord,
    ImageRecord,
    ObjectCountBin,
    PredictionBoxRecord,
    PredictionFilter,
    SavedView,
    SavedViewCreateRequest,
    SavedViewUpdateRequest,
    ViewResult,
    ViewSpec,
)
from app.repositories import DatasetBundle, repo
from app.services.load_progress import VIEW_QUERY_STEPS, LoadProgress
from app.services.prediction_service import prediction_service


class QueryCancelled(Exception):
    pass

_SMALL_OBJECT_AREA = 32.0 * 32.0
_MEDIUM_OBJECT_AREA = 96.0 * 96.0
_OBJECT_SIZE_BUCKETS = ("small", "medium", "large")
_HEATMAP_COLUMNS = 20
_HEATMAP_ROWS = 12
_OBJECT_COUNT_BREAKS = (0, 1, 2, 3, 4, 5, 6, 11, 21, 51, 101, 201, 501, 1001, 2001, 5001, 10001)


def _object_size_bucket(area: float) -> str:
    if area < _SMALL_OBJECT_AREA:
        return "small"
    if area < _MEDIUM_OBJECT_AREA:
        return "medium"
    return "large"


def _box_center_heatmap(images: list[ImageRecord], annotations: list[AnnotationRecord]) -> BoxCenterHeatmap:
    width_by_id = {image.id: image.width for image in images}
    height_by_id = {image.id: image.height for image in images}
    counts = [0] * (_HEATMAP_COLUMNS * _HEATMAP_ROWS)
    for annotation in annotations:
        image_width = width_by_id.get(annotation.image_id, 0)
        image_height = height_by_id.get(annotation.image_id, 0)
        if image_width <= 0 or image_height <= 0:
            continue
        x, y, box_width, box_height = annotation.bbox_xywh
        center_x = min(max((x + box_width / 2.0) / image_width, 0.0), 0.999999)
        center_y = min(max((y + box_height / 2.0) / image_height, 0.0), 0.999999)
        column = min(_HEATMAP_COLUMNS - 1, int(center_x * _HEATMAP_COLUMNS))
        row = min(_HEATMAP_ROWS - 1, int(center_y * _HEATMAP_ROWS))
        counts[row * _HEATMAP_COLUMNS + column] += 1
    return BoxCenterHeatmap(columns=_HEATMAP_COLUMNS, rows=_HEATMAP_ROWS, counts=counts)


def _count_token(value: int) -> str:
    if value < 1000:
        return str(value)
    if value % 1000 == 0:
        return f"{value // 1000}k"
    scaled = f"{value / 1000:.1f}".rstrip("0").rstrip(".")
    return f"{scaled}k"


def _object_count_spans(low: int, high: int) -> list[tuple[int, int]]:
    if high - low <= 24:
        return [(value, value) for value in range(low, high + 1)]
    breaks = [point for point in _OBJECT_COUNT_BREAKS if point <= high]
    if not breaks or breaks[0] > low:
        breaks.insert(0, low)
    spans: list[tuple[int, int]] = []
    for index, start in enumerate(breaks):
        next_start = breaks[index + 1] if index + 1 < len(breaks) else high + 1
        clipped_start = max(start, low)
        end = min(high, next_start - 1)
        if clipped_start <= end:
            spans.append((clipped_start, end))
    return spans


def _object_count_label(start: int, end: int, *, tail: bool) -> str:
    if start == end:
        return str(start)
    if tail and end >= 1000:
        return f"{_count_token(start)}+"
    return f"{_count_token(start)}-{_count_token(end)}"


def _objects_per_image_summary(
    images: list[ImageRecord],
    annotations: list[AnnotationRecord]
) -> tuple[list[ObjectCountBin], float, float]:
    counts_by_image = Counter(annotation.image_id for annotation in annotations)
    counts = [counts_by_image[image.id] for image in images]
    if not counts:
        return [], 0.0, 0.0
    low = min(counts)
    high = max(counts)
    spans = _object_count_spans(low, high)
    bins: list[ObjectCountBin] = []
    for index, (start, end) in enumerate(spans):
        image_count = sum(1 for count in counts if start <= count <= end)
        bins.append(
            ObjectCountBin(
                label=_object_count_label(start, end, tail=index == len(spans) - 1),
                min_count=start,
                max_count=end,
                image_count=image_count,
            )
        )
    return bins, round(statistics.fmean(counts), 2), round(float(statistics.median(counts)), 2)


def _size_buckets_per_class(annotations: list[AnnotationRecord]) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter[str]] = {}
    for annotation in annotations:
        class_counts = counts.setdefault(annotation.class_name, Counter())
        class_counts[_object_size_bucket(annotation.area)] += 1
    ordered = sorted(counts.items(), key=lambda item: (-sum(item[1].values()), item[0]))
    return {
        name: {bucket: int(class_counts.get(bucket, 0)) for bucket in _OBJECT_SIZE_BUCKETS}
        for name, class_counts in ordered
    }


def _attribute_text(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _sql_supported(spec: ViewSpec) -> bool:
    if spec.similarity is not None:
        return False
    for clause in spec.filters:
        if clause.field == "object_count":
            continue
        if clause.field == "tag" and clause.operator not in {"eq", "in"}:
            return False
        if clause.field in {
            "directory",
            "id",
            "blur",
            "brightness",
            "avg_hue",
            "class",
            "area",
            "bbox_width",
            "bbox_height",
            "tag",
        } or clause.field.startswith("attr."):
            continue
        return False
    return True


def _membership_key(
    dataset_id: str,
    spec: ViewSpec,
    prediction_filter: PredictionFilter | None,
    epoch: int,
) -> str:
    payload = {
        "dataset_id": dataset_id,
        "epoch": epoch,
        "filters": [clause.model_dump(mode="json") for clause in spec.filters],
        "sort_by": spec.sort_by,
        "sort_desc": spec.sort_desc,
        "unit": spec.unit,
        "similarity": spec.similarity.model_dump(mode="json") if spec.similarity else None,
        "prediction_filter": prediction_filter.model_dump(mode="json") if prediction_filter else None,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(encoded.encode("utf-8")).hexdigest()


class ViewService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._membership: dict[str, ViewResult] = {}
        self._generation: dict[str, int] = {}

    def bump_generation(self, dataset_id: str) -> int:
        with self._lock:
            next_generation = self._generation.get(dataset_id, 0) + 1
            self._generation[dataset_id] = next_generation
            return next_generation

    def current_generation(self, dataset_id: str) -> int:
        with self._lock:
            return self._generation.get(dataset_id, 0)

    def _check_cancel(
        self,
        dataset_id: str,
        generation: int | None,
        cancel_event: threading.Event | None,
    ) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise QueryCancelled("View query cancelled")
        if generation is not None and generation != self.current_generation(dataset_id):
            raise QueryCancelled("View query cancelled")

    def _bundle_epoch(self, dataset_id: str) -> int:
        getter = getattr(repo, "bundle_epoch", None)
        if callable(getter):
            return int(getter(dataset_id))
        return 0

    def list_saved_views(self, dataset_id: str) -> list[SavedView]:
        repo.get_dataset_bundle(dataset_id)
        return repo.list_saved_views(dataset_id)

    def create_saved_view(self, dataset_id: str, request: SavedViewCreateRequest) -> SavedView:
        repo.get_dataset_bundle(dataset_id)
        return repo.create_saved_view(
            dataset_id=dataset_id,
            name=request.name,
            description=request.description,
            spec=request.spec
        )

    def get_saved_view(self, saved_view_id: str) -> SavedView:
        return repo.get_saved_view(saved_view_id)

    def update_saved_view(self, saved_view_id: str, request: SavedViewUpdateRequest) -> SavedView:
        return repo.update_saved_view(
            saved_view_id,
            name=request.name,
            description=request.description,
            spec=request.spec
        )

    def delete_saved_view(self, saved_view_id: str) -> None:
        repo.delete_saved_view(saved_view_id)

    def resolve_spec(
        self,
        dataset_id: str,
        *,
        view_spec: ViewSpec | None = None,
        saved_view_id: str | None = None
    ) -> ViewSpec:
        if saved_view_id is None:
            return view_spec.model_copy(deep=True) if view_spec is not None else ViewSpec()

        saved_view = repo.get_saved_view(saved_view_id)
        if saved_view.dataset_id != dataset_id:
            raise KeyError(f"Saved view {saved_view_id} does not belong to dataset {dataset_id}")

        resolved_spec = saved_view.spec.model_copy(deep=True)
        if view_spec is not None:
            resolved_spec = resolved_spec.model_copy(
                update={
                    "page": view_spec.page,
                    "page_size": view_spec.page_size
                }
            )
        return resolved_spec

    def resolve(
        self,
        dataset_id: str,
        spec: ViewSpec | None = None,
        *,
        saved_view_id: str | None = None,
        progress: LoadProgress | None = None,
        generation: int | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ViewResult:
        resolved_spec = self.resolve_spec(dataset_id, view_spec=spec, saved_view_id=saved_view_id)
        self._check_cancel(dataset_id, generation, cancel_event)
        cache_key = _membership_key(dataset_id, resolved_spec, None, self._bundle_epoch(dataset_id))
        with self._lock:
            cached = self._membership.get(cache_key)
        if cached is not None:
            if progress is not None:
                progress.update("load", 1, 1)
                progress.update("filter", 1, 1)
            return cached
        if progress is not None:
            progress.start("load")
        bundle = repo.get_dataset_bundle(dataset_id)
        if progress is not None:
            progress.update("load", 1, 1)
            progress.start("filter")
            progress.reserve("filter", max(len(bundle.images), 1))
        self._check_cancel(dataset_id, generation, cancel_event)
        view = self._build_full_view(bundle, resolved_spec, dataset_id=dataset_id)
        if progress is not None:
            progress.update("filter", max(len(bundle.images), 1), max(len(bundle.images), 1))
        with self._lock:
            self._membership[cache_key] = view
        return view

    def query(
        self,
        dataset_id: str,
        spec: ViewSpec | None = None,
        *,
        saved_view_id: str | None = None,
        prediction_filter: PredictionFilter | None = None,
        progress_callback: Callable[..., None] | None = None,
        generation: int | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ViewResult:
        tracker = LoadProgress(progress_callback) if progress_callback is not None else None
        if tracker is not None:
            tracker.define(VIEW_QUERY_STEPS)
        resolved_spec = self.resolve_spec(dataset_id, view_spec=spec, saved_view_id=saved_view_id)
        self._check_cancel(dataset_id, generation, cancel_event)
        cache_key = _membership_key(
            dataset_id,
            resolved_spec,
            prediction_filter,
            self._bundle_epoch(dataset_id),
        )
        with self._lock:
            cached = self._membership.get(cache_key)
        if cached is None:
            resolved_view = self._resolve_membership(
                dataset_id,
                resolved_spec,
                prediction_filter,
                tracker,
                generation,
                cancel_event,
            )
            with self._lock:
                self._membership[cache_key] = resolved_view
                if len(self._membership) > 32:
                    oldest = next(iter(self._membership))
                    if oldest != cache_key:
                        self._membership.pop(oldest, None)
        else:
            resolved_view = cached
            if tracker is not None:
                tracker.update("load", 1, 1)
                tracker.update("filter", 1, 1)
                tracker.update("rank", 1, 1)
                tracker.update("stats", 1, 1)
        self._check_cancel(dataset_id, generation, cancel_event)
        if tracker is not None:
            tracker.start("page")
        paged = self._page_view(dataset_id, resolved_view, resolved_spec, prediction_filter)
        if tracker is not None:
            tracker.update("page", 1, 1)
            tracker.update("overlays", 1, 1)
        return paged

    def _resolve_membership(
        self,
        dataset_id: str,
        resolved_spec: ViewSpec,
        prediction_filter: PredictionFilter | None,
        tracker: LoadProgress | None,
        generation: int | None,
        cancel_event: threading.Event | None,
    ) -> ViewResult:
        count_filters = [clause for clause in resolved_spec.filters if clause.field == "object_count"]
        base_spec = resolved_spec.model_copy(
            update={"filters": [clause for clause in resolved_spec.filters if clause.field != "object_count"]}
        )
        resolved_view = self.resolve(
            dataset_id,
            base_spec,
            progress=tracker,
            generation=generation,
            cancel_event=cancel_event,
        )
        if prediction_filter is not None:
            if tracker is not None:
                tracker.start("rank")
            self._check_cancel(dataset_id, generation, cancel_event)
            ordered_ids = prediction_service.filter_image_ids(
                dataset_id,
                [image.id for image in resolved_view.images],
                prediction_filter
            )
            if ordered_ids is not None:
                resolved_view = self._restrict_view(resolved_view, ordered_ids, resolved_spec)
            if tracker is not None:
                tracker.update("rank", 1, 1)
        elif tracker is not None:
            tracker.update("rank", 0, 0)
        if count_filters:
            bins = resolved_view.objects_per_image
            mean = resolved_view.objects_per_image_mean
            median = resolved_view.objects_per_image_median
            images, annotations = self._filter_by_object_count(
                resolved_view.images,
                resolved_view.annotations,
                count_filters
            )
            resolved_view = self._assemble_view(images, annotations, bins=bins, mean=mean, median=median)
        if tracker is not None:
            tracker.start("stats")
            tracker.update("stats", 1, 1)
        return resolved_view

    def _page_view(
        self,
        dataset_id: str,
        resolved_view: ViewResult,
        resolved_spec: ViewSpec,
        prediction_filter: PredictionFilter | None,
    ) -> ViewResult:
        page_size = max(1, min(resolved_spec.page_size, settings.max_page_size))
        page_start = max(resolved_spec.page - 1, 0) * page_size
        page_end = page_start + page_size
        if resolved_spec.unit == "object":
            page_annotations = resolved_view.annotations[page_start:page_end]
            page_image_ids = {ann.image_id for ann in page_annotations}
            page_images = [image for image in resolved_view.images if image.id in page_image_ids]
        else:
            page_images = resolved_view.images[page_start:page_end]
            page_image_ids = {img.id for img in page_images}
            page_annotations = [ann for ann in resolved_view.annotations if ann.image_id in page_image_ids]
        predictions: list[PredictionBoxRecord] = []
        gt_matches: list[GtMatchRecord] = []
        if prediction_filter is not None and prediction_filter.active_run_id:
            predictions, gt_matches = prediction_service.overlays_for_images(
                dataset_id,
                [image.id for image in page_images],
                prediction_filter,
                page_annotations
            )
        return ViewResult(
            total=resolved_view.total,
            unit=resolved_spec.unit,
            total_annotations=resolved_view.total_annotations,
            class_distribution=resolved_view.class_distribution,
            size_buckets_per_class=resolved_view.size_buckets_per_class,
            objects_per_image=resolved_view.objects_per_image,
            objects_per_image_mean=resolved_view.objects_per_image_mean,
            objects_per_image_median=resolved_view.objects_per_image_median,
            box_centers=resolved_view.box_centers,
            groups=resolved_view.groups,
            avg_width=resolved_view.avg_width,
            avg_height=resolved_view.avg_height,
            avg_aspect_ratio=resolved_view.avg_aspect_ratio,
            images=page_images,
            annotations=page_annotations,
            predictions=predictions,
            gt_matches=gt_matches
        )

    def _restrict_view(self, view: ViewResult, ordered_ids: list[int], spec: ViewSpec) -> ViewResult:
        by_id = {image.id: image for image in view.images}
        images = [by_id[image_id] for image_id in ordered_ids if image_id in by_id]
        image_ids = {image.id for image in images}
        annotations = [ann for ann in view.annotations if ann.image_id in image_ids]
        bins, mean, median = _objects_per_image_summary(images, annotations)
        return self._assemble_view(images, annotations, bins=bins, mean=mean, median=median)

    def _sql_image_ids(self, dataset_id: str | None, spec: ViewSpec) -> list[int] | None:
        if dataset_id is None or not _sql_supported(spec):
            return None
        getter = getattr(repo, "list_view_image_ids", None)
        if not callable(getter):
            return None
        sql_spec = spec.model_copy(
            update={"filters": [clause for clause in spec.filters if clause.field != "object_count"]}
        )
        try:
            return list(getter(dataset_id, sql_spec))
        except Exception:
            return None

    def _build_full_view(
        self,
        bundle: DatasetBundle,
        spec: ViewSpec,
        dataset_id: str | None = None,
    ) -> ViewResult:
        image_by_id = {img.id: img for img in bundle.images}
        image_filters = self._image_filters(spec.filters)
        annotation_filters = self._annotation_filters(spec.filters)
        sql_ids = self._sql_image_ids(dataset_id, spec)

        if sql_ids is not None:
            filtered_images = [image_by_id[image_id] for image_id in sql_ids if image_id in image_by_id]
        else:
            filtered_images = self._filter_images(bundle.images, image_filters)
        filtered_image_ids = {img.id for img in filtered_images}

        if annotation_filters:
            annotations = [
                ann for ann in self._filter_annotations(bundle.annotations, annotation_filters) if ann.image_id in filtered_image_ids
            ]
            image_ids = {ann.image_id for ann in annotations}
        else:
            image_ids = filtered_image_ids
            annotations = [ann for ann in bundle.annotations if ann.image_id in image_ids]

        images = [image_by_id[i] for i in image_ids if i in image_by_id]
        if sql_ids is None:
            images, annotations = self._filter_by_tags(images, annotations, spec.filters)
            images = self._sort_images(images, spec.sort_by, spec.sort_desc)
        else:
            rank = {image_id: index for index, image_id in enumerate(sql_ids)}
            images.sort(key=lambda image: rank.get(image.id, len(rank)))
        images, annotations = self._apply_similarity(images, annotations, spec)
        bins, mean, median = _objects_per_image_summary(images, annotations)
        count_filters = [clause for clause in spec.filters if clause.field == "object_count"]
        if count_filters:
            images, annotations = self._filter_by_object_count(images, annotations, count_filters)
        return self._assemble_view(images, annotations, bins=bins, mean=mean, median=median)

    def _assemble_view(
        self,
        images: list[ImageRecord],
        annotations: list[AnnotationRecord],
        *,
        bins: list[ObjectCountBin],
        mean: float,
        median: float
    ) -> ViewResult:
        groups = self._group_counts(images, annotations)
        class_distribution = dict(
            sorted(Counter(ann.class_name for ann in annotations).items(), key=lambda item: (-item[1], item[0]))
        )
        size_buckets = _size_buckets_per_class(annotations)
        image_count = len(images)
        if image_count:
            avg_width = sum(image.width for image in images) / image_count
            avg_height = sum(image.height for image in images) / image_count
            avg_aspect_ratio = sum(image.aspect_ratio for image in images) / image_count
        else:
            avg_width = 0.0
            avg_height = 0.0
            avg_aspect_ratio = 0.0
        return ViewResult(
            total=image_count,
            total_annotations=len(annotations),
            class_distribution=class_distribution,
            size_buckets_per_class=size_buckets,
            objects_per_image=bins,
            objects_per_image_mean=mean,
            objects_per_image_median=median,
            box_centers=_box_center_heatmap(images, annotations),
            groups=groups,
            avg_width=avg_width,
            avg_height=avg_height,
            avg_aspect_ratio=avg_aspect_ratio,
            images=images,
            annotations=annotations
        )

    def _filter_by_object_count(
        self,
        images: list[ImageRecord],
        annotations: list[AnnotationRecord],
        filters: list[FilterClause]
    ) -> tuple[list[ImageRecord], list[AnnotationRecord]]:
        counts = Counter(annotation.image_id for annotation in annotations)
        kept = [image for image in images if all(self._matches(counts[image.id], clause) for clause in filters)]
        kept_ids = {image.id for image in kept}
        kept_annotations = [annotation for annotation in annotations if annotation.image_id in kept_ids]
        return kept, kept_annotations

    def _filter_images(self, images: list[ImageRecord], filters: list[FilterClause]) -> list[ImageRecord]:
        filtered = images
        for clause in filters:
            if clause.field == "directory":
                filtered = [img for img in filtered if self._matches(img.directory_name, clause)]
            elif clause.field == "id":
                filtered = [img for img in filtered if self._matches(img.id, clause)]
            elif clause.field in {"blur", "brightness", "avg_hue"}:
                filtered = [
                    img for img in filtered
                    if getattr(img, clause.field) is not None and self._matches(getattr(img, clause.field), clause)
                ]
            elif clause.field.startswith("attr."):
                key = clause.field.removeprefix("attr.")
                filtered = [
                    img for img in filtered if self._matches_attribute(img.attributes.get(key), clause)
                ]
        return filtered

    def _filter_annotations(self, annotations: list[AnnotationRecord], filters: list[FilterClause]) -> list[AnnotationRecord]:
        filtered = annotations
        for clause in filters:
            if clause.field == "class":
                filtered = [ann for ann in filtered if self._matches(ann.class_name, clause)]
            elif clause.field == "area":
                filtered = [ann for ann in filtered if self._matches(ann.area, clause)]
            elif clause.field == "bbox_width":
                filtered = [ann for ann in filtered if self._matches(ann.bbox_xywh[2], clause)]
            elif clause.field == "bbox_height":
                filtered = [ann for ann in filtered if self._matches(ann.bbox_xywh[3], clause)]
        return filtered

    def _image_filters(self, filters: list[FilterClause]) -> list[FilterClause]:
        return [
            clause for clause in filters
            if clause.field in {"directory", "id", "blur", "brightness", "avg_hue"} or clause.field.startswith("attr.")
        ]

    def _annotation_filters(self, filters: list[FilterClause]) -> list[FilterClause]:
        return [
            clause for clause in filters
            if clause.field in {"class", "area", "bbox_width", "bbox_height"}
        ]

    def _filter_by_tags(
        self,
        images: list[ImageRecord],
        annotations: list[AnnotationRecord],
        filters: list[FilterClause]
    ) -> tuple[list[ImageRecord], list[AnnotationRecord]]:
        tag_filters = [clause for clause in filters if clause.field == "tag"]
        if not tag_filters:
            return images, annotations
        annotations_by_image: dict[int, list[AnnotationRecord]] = {}
        for annotation in annotations:
            annotations_by_image.setdefault(annotation.image_id, []).append(annotation)
        kept_images = []
        for image in images:
            image_tags = set(image.tags)
            box_tags = {tag for annotation in annotations_by_image.get(image.id, []) for tag in annotation.tags}
            if all(self._matches_tag(image_tags | box_tags, clause) for clause in tag_filters):
                kept_images.append(image)
        kept_ids = {image.id for image in kept_images}
        kept_annotations = [annotation for annotation in annotations if annotation.image_id in kept_ids]
        return kept_images, kept_annotations

    def _matches_tag(self, tags: set[str], clause: FilterClause) -> bool:
        if clause.operator == "eq":
            return str(clause.value) in tags
        if clause.operator == "in":
            values = clause.value if isinstance(clause.value, (list, tuple)) else [clause.value]
            return any(str(value) in tags for value in values)
        if clause.operator == "contains":
            needle = str(clause.value).lower()
            return any(needle in tag.lower() for tag in tags)
        return self._matches(next(iter(tags), ""), clause)

    def _apply_similarity(
        self,
        images: list[ImageRecord],
        annotations: list[AnnotationRecord],
        spec: ViewSpec
    ) -> tuple[list[ImageRecord], list[AnnotationRecord]]:
        if spec.similarity is None:
            return images, annotations
        from app.services.embedding_service import embedding_service

        neighbors = embedding_service.neighbors(
            spec.similarity.run_id,
            spec.similarity.entity_id,
            spec.similarity.limit
        )
        rank: dict[int, int] = {}
        for index, item in enumerate(neighbors):
            image_id = int(item["image_id"])
            rank.setdefault(image_id, index)
        ordered = [image for image in images if image.id in rank]
        ordered.sort(key=lambda image: rank[image.id])
        kept_ids = {image.id for image in ordered}
        kept_annotations = [annotation for annotation in annotations if annotation.image_id in kept_ids]
        if spec.unit == "object":
            ranked_boxes: dict[tuple[int, tuple[float, ...]], int] = {}
            for index, item in enumerate(neighbors):
                bbox = item.get("bbox")
                if not bbox:
                    continue
                key = (int(item["image_id"]), tuple(round(float(value), 3) for value in bbox))
                ranked_boxes.setdefault(key, index)
            if ranked_boxes:
                matched = []
                for annotation in kept_annotations:
                    key = (annotation.image_id, tuple(round(float(value), 3) for value in annotation.bbox_xywh))
                    rank_index = ranked_boxes.get(key)
                    if rank_index is not None:
                        matched.append((rank_index, annotation))
                if matched:
                    matched.sort(key=lambda item: item[0])
                    kept_annotations = [annotation for _rank, annotation in matched]
        return ordered, kept_annotations

    def _matches_attribute(self, value, clause: FilterClause) -> bool:
        if isinstance(value, list):
            if clause.operator == "eq":
                return any(_attribute_text(item) == _attribute_text(clause.value) for item in value)
            if clause.operator == "neq":
                return all(_attribute_text(item) != _attribute_text(clause.value) for item in value)
            if clause.operator == "in":
                wanted = clause.value if isinstance(clause.value, (list, tuple)) else [clause.value]
                wanted_text = {_attribute_text(item) for item in wanted}
                return any(_attribute_text(item) in wanted_text for item in value)
            if clause.operator == "contains":
                needle = str(clause.value).lower()
                return any(needle in _attribute_text(item).lower() for item in value)
            if clause.operator in {"gte", "lte"}:
                return any(self._matches(item, clause) for item in value)
            return False
        if value is None:
            return False
        if clause.operator in {"eq", "neq", "in"}:
            if clause.operator == "in":
                wanted = clause.value if isinstance(clause.value, (list, tuple)) else [clause.value]
                return any(
                    _attribute_text(value) == _attribute_text(item) for item in wanted
                )
            matched = _attribute_text(value) == _attribute_text(clause.value)
            return matched if clause.operator == "eq" else not matched
        return self._matches(value, clause)

    def _matches(self, value, clause: FilterClause) -> bool:
        if clause.operator == "eq":
            return value == clause.value
        if clause.operator == "neq":
            return value != clause.value
        if clause.operator == "in":
            return value in clause.value
        if clause.operator == "gte":
            return value >= clause.value
        if clause.operator == "lte":
            return value <= clause.value
        if clause.operator == "contains":
            return str(clause.value).lower() in str(value).lower()
        return True

    def _sort_images(self, images, sort_by: str | None, sort_desc: bool):
        if sort_by is None:
            return images
        try:
            return sorted(images, key=lambda img: getattr(img, sort_by), reverse=sort_desc)
        except AttributeError:
            return images

    def _group_counts(self, images, annotations: list[AnnotationRecord]) -> list[GroupCount]:
        directories = Counter(img.directory_name for img in images)
        directory_groups = [
            GroupCount(kind="directory", key=key, count=count)
            for key, count in sorted(directories.items())
        ]
        classes = Counter(ann.class_name for ann in annotations)
        class_groups = [
            GroupCount(kind="class", key=key, count=count)
            for key, count in sorted(classes.items(), key=lambda item: (-item[1], item[0]))[:5]
        ]
        size_counts = {"small": 0, "medium": 0, "large": 0}
        for img in images:
            area = img.width * img.height
            if area < 512 * 512:
                size_counts["small"] += 1
            elif area < 1280 * 720:
                size_counts["medium"] += 1
            else:
                size_counts["large"] += 1
        size_groups = [
            GroupCount(kind="image_size", key=key, count=size_counts[key])
            for key in ("small", "medium", "large")
            if size_counts[key] > 0
        ]
        return directory_groups + class_groups + size_groups


view_service = ViewService()
