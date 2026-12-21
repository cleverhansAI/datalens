from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path

from app.core.workspace import load_stored_path
from app.models.schemas import (
    AnnotationRecord,
    CalibrationBinRecord,
    ClassMetricRecord,
    ConfusionCellRecord,
    GtMatchRecord,
    PredictionBoxRecord,
    PredictionFilter,
    PredictionLoadRequest,
    PredictionRun,
    PredictionSummary,
    PredictionSummaryRequest,
    PRPointRecord,
    RunMetricRecord,
    SizeBinRecord,
    ViewSpec,
)
from app.repositories import repo
from app.services.detection_eval import (
    Box,
    ImageEval,
    SizeWindow,
    class_average_precision,
    collect_failure_targets,
    display_gt_outcome,
    gt_mistake_score,
    images_for_confusion,
    images_in_score_bin,
    match_predictions,
    mean_ap,
    operating_metrics,
    select_image_ids,
    size_window_from,
    slice_stats,
)
from app.services.load_progress import LoadProgress


class PredictionService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._job_lock = threading.Lock()
        self._boxes: dict[tuple[str, str], list[Box]] = {}
        self._ground_truth: dict[str, list[Box]] = {}
        self._image_ids: dict[str, set[int]] = {}
        self._categories: dict[str, dict[int, str]] = {}
        self._matches: dict[tuple[str, str, float, tuple[str, ...]], dict[int, ImageEval]] = {}
        self._ap: dict[
            tuple[str, str, tuple[str, ...]], dict[str, tuple[float | None, float | None]]
        ] = {}
        self._compute_locks: dict[tuple, threading.Lock] = {}
        self._metric_generation: dict[str, int] = {}
        self._metric_scope: dict[str, str] = {}
        self._summary_tasks: dict[tuple[str, str], str] = {}

    def current_metric_generation(self, dataset_id: str) -> int:
        with self._job_lock:
            return self._metric_generation.get(dataset_id, 0)

    def enqueue_summary(self, dataset_id: str, request: PredictionSummaryRequest):
        from app.services.task_service import task_service

        identity = (dataset_id, _summary_identity(dataset_id, request))
        scope = _metric_scope_key(dataset_id, request)
        with self._job_lock:
            existing_id = self._summary_tasks.get(identity)
            if existing_id is not None:
                try:
                    existing = task_service.get_task(existing_id)
                except KeyError:
                    existing = None
                if existing is not None and existing.state != "failed":
                    return existing
            generation = self._generation_for_scope(dataset_id, scope)

            def job(progress_callback):
                from app.services.view_service import QueryCancelled

                try:
                    return self.summary(
                        dataset_id,
                        request,
                        progress_callback=progress_callback,
                        generation=generation,
                    ).model_dump(mode="json")
                except QueryCancelled as exc:
                    raise RuntimeError(str(exc)) from exc

            task = task_service.create_task(job)
            self._summary_tasks[identity] = task.task_id
            return task

    def _generation_for_scope(self, dataset_id: str, scope: str) -> int:
        if self._metric_scope.get(dataset_id) != scope:
            self._metric_scope[dataset_id] = scope
            self._metric_generation[dataset_id] = self._metric_generation.get(dataset_id, 0) + 1
        return self._metric_generation.get(dataset_id, 0)

    def _compute_lock(self, key: tuple) -> threading.Lock:
        with self._lock:
            lock = self._compute_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._compute_locks[key] = lock
            return lock

    def load(
        self,
        dataset_id: str,
        request: PredictionLoadRequest,
        progress_callback: Callable[..., None] | None = None,
    ) -> PredictionRun:
        bundle = repo.get_dataset_bundle(dataset_id)
        source = self._resolve_path(request.path)
        if not Path(source).is_file():
            raise ValueError(f"Prediction file not found: {source}")
        known_ids = {image.id for image in bundle.images}
        categories = self._category_names(dataset_id, bundle.dataset.source_uri, bundle.annotations)
        report = _ProgressReport(progress_callback)
        rows, unknown_count = _parse_detection_file(source, categories, known_ids, report)
        name = request.name or Path(source).stem

        def on_saved(done: int, total: int) -> None:
            fraction = (
                _SAVE_START if total == 0 else _SAVE_START + (1.0 - _SAVE_START) * (done / total)
            )
            report(
                fraction,
                f"Saving boxes ({done:,} / {total:,})",
                completed=done,
                total=total,
                force=done in (0, total),
            )

        run = repo.replace_prediction_run(
            dataset_id=dataset_id,
            name=name,
            source_path=source,
            rows=rows,
            unknown_image_count=unknown_count,
            progress=on_saved,
        )
        self._invalidate(dataset_id, run.id)
        report(1.0, f"Loaded {run.detection_count:,} boxes", force=True)
        return run

    def list_runs(self, dataset_id: str) -> list[PredictionRun]:
        return repo.list_prediction_runs(dataset_id)

    def delete_run(self, dataset_id: str, run_id: str) -> None:
        repo.delete_prediction_run(dataset_id, run_id)
        self._invalidate(dataset_id, run_id)

    def summary(
        self,
        dataset_id: str,
        request: PredictionSummaryRequest,
        progress_callback: Callable[..., None] | None = None,
        generation: int | None = None,
    ) -> PredictionSummary:
        tracker = LoadProgress(progress_callback)
        tracker.define(
            [
                ("view", "Applying the current view"),
                ("load_gt", "Loading ground truth"),
                ("load_detections", "Loading detections"),
                ("match", "Matching boxes"),
                ("ap", "Average precision"),
                ("summarize", "Summarizing metrics"),
            ]
        )
        from app.services.view_service import QueryCancelled

        expected = self.current_metric_generation(dataset_id) if generation is None else generation

        def check_cancel() -> None:
            if expected != self.current_metric_generation(dataset_id):
                raise QueryCancelled("Metric calculation cancelled")

        runs = self.list_runs(dataset_id)
        by_id = {run.id: run for run in runs}
        selected = request.run_ids or [run.id for run in runs]
        ignored = set(request.ignored_classes)
        check_cancel()
        if _view_limits_images(request.view):
            tracker.start("view")
            tracker.reserve("view", 1)
            image_ids = self._view_image_ids(dataset_id, request)
            tracker.update("view", 1, 1)
        else:
            image_ids = None
            tracker.update("view", 0, 0)
        check_cancel()
        records: list[RunMetricRecord] = []
        notes: list[str] = []

        def report_ap(done: int, total: int) -> None:
            check_cancel()
            tracker.update("ap", done, total)

        for run_id in selected:
            check_cancel()
            run = by_id.get(run_id)
            if run is None:
                raise KeyError(f"Prediction run not found: {run_id}")
            matches = self._matches_for(
                dataset_id,
                run_id,
                request.iou_threshold,
                ignored,
                tracker=tracker,
                check_cancel=check_cancel,
            )
            if image_ids is not None:
                matches = {
                    image_id: image for image_id, image in matches.items() if image_id in image_ids
                }
                ap_by_class = class_average_precision(
                    [
                        box
                        for box in self._ground_truth_boxes(dataset_id)
                        if box.image_id in image_ids
                    ],
                    [
                        box
                        for box in self._prediction_boxes(dataset_id, run_id)
                        if box.image_id in image_ids
                    ],
                    ignored_classes=ignored,
                    on_progress=report_ap,
                )
            else:
                ap_by_class = self._ap_for(
                    dataset_id,
                    run_id,
                    ignored,
                    on_progress=report_ap,
                    check_cancel=check_cancel,
                )
            tracker.start("summarize")
            size = _size_window(request)
            selected_classes = _selected_classes(request)
            scoped_ap = ap_by_class
            if selected_classes is not None:
                scoped_ap = {
                    name: value for name, value in ap_by_class.items() if name in selected_classes
                }
            headline = operating_metrics(
                matches,
                score_threshold=request.score_threshold,
                iou_threshold=request.iou_threshold,
                classes=selected_classes,
                ap_by_class=scoped_ap,
                size=size,
            )
            class_rows = (
                headline.per_class
                if selected_classes is None
                else operating_metrics(
                    matches,
                    score_threshold=request.score_threshold,
                    iou_threshold=request.iou_threshold,
                    classes=None,
                    ap_by_class=ap_by_class,
                    size=size,
                ).per_class
            )
            ap50, ap5095 = mean_ap(scoped_ap)
            records.append(
                RunMetricRecord(
                    run_id=run.id,
                    run_name=run.name,
                    detection_count=run.detection_count,
                    unknown_image_count=run.unknown_image_count,
                    score_min=run.score_min,
                    score_max=run.score_max,
                    precision=headline.precision,
                    recall=headline.recall,
                    f1=headline.f1,
                    tp=headline.tp,
                    fp=headline.fp,
                    fn=headline.fn,
                    ap50=ap50,
                    ap50_95=ap5095,
                    per_class=[
                        ClassMetricRecord(
                            class_name=item.class_name,
                            precision=item.precision,
                            recall=item.recall,
                            f1=item.f1,
                            tp=item.tp,
                            fp=item.fp,
                            fn=item.fn,
                            ap50=item.ap50,
                            ap50_95=item.ap50_95,
                        )
                        for item in class_rows
                    ],
                    pr_curve=[
                        PRPointRecord(
                            score=point.score, precision=point.precision, recall=point.recall
                        )
                        for point in headline.pr_curve
                    ],
                    calibration=[
                        CalibrationBinRecord(
                            index=item.index,
                            low=item.low,
                            high=item.high,
                            count=item.count,
                            mean_score=item.mean_score,
                            precision=item.precision,
                        )
                        for item in headline.calibration
                    ],
                    ece=headline.ece,
                    size_bins=[
                        SizeBinRecord(
                            label=item.label,
                            low=item.low,
                            high=item.high,
                            gt_count=item.gt_count,
                            matched=item.matched,
                            recall=item.recall,
                        )
                        for item in headline.size_bins
                    ],
                    confusion=[
                        ConfusionCellRecord(
                            gt_class=cell.gt_class, pred_class=cell.pred_class, count=cell.count
                        )
                        for cell in headline.confusion[:24]
                    ],
                )
            )
            tracker.update("summarize", 1, 1)
            if run.score_min >= 0.05:
                notes.append(
                    f"{run.name} starts at score {run.score_min:.2f}, "
                    "so AP only reflects the loaded boxes."
                )
        selected_classes = _selected_classes(request)
        if selected_classes is not None:
            names = ", ".join(sorted(selected_classes))
            notes.append(
                f"Metrics combine the selected classes ({names}) "
                "at the current score, IoU, and box size."
            )
        if _size_window(request) is not None:
            notes.append(
                "Precision, recall, and F1 count boxes inside the selected width and height. "
                "AP still uses every box size."
            )
        if image_ids is not None:
            notes.append("Metrics use the images in the current view.")
        return PredictionSummary(
            runs=records,
            score_threshold=request.score_threshold,
            iou_threshold=request.iou_threshold,
            class_name=request.class_name,
            class_names=sorted(selected_classes) if selected_classes is not None else [],
            min_width=request.min_width,
            max_width=request.max_width,
            min_height=request.min_height,
            max_height=request.max_height,
            note=" ".join(notes),
        )

    def filter_image_ids(
        self, dataset_id: str, candidate_ids: list[int], prediction_filter: PredictionFilter
    ) -> list[int] | None:
        if not prediction_filter.active_run_id or not _image_selection_active(prediction_filter):
            return None
        ignored = set(prediction_filter.ignored_classes)
        classes = set(prediction_filter.classes)
        active = self._slice_map(
            dataset_id, prediction_filter.active_run_id, prediction_filter, ignored, classes
        )
        other = None
        if prediction_filter.compare_run_id:
            other = self._slice_map(
                dataset_id, prediction_filter.compare_run_id, prediction_filter, ignored, classes
            )
        matches = None
        bin_ids = None
        if prediction_filter.score_bin is not None:
            matches = self._matches_for(
                dataset_id,
                prediction_filter.active_run_id,
                prediction_filter.iou_threshold,
                ignored,
            )
            bin_ids = images_in_score_bin(
                matches, bin_index=prediction_filter.score_bin, classes=classes
            )
        confusion_ids = None
        if prediction_filter.confusion_gt and prediction_filter.confusion_pred:
            if matches is None:
                matches = self._matches_for(
                    dataset_id,
                    prediction_filter.active_run_id,
                    prediction_filter.iou_threshold,
                    ignored,
                )
            confusion_ids = images_for_confusion(
                matches,
                gt_class=prediction_filter.confusion_gt,
                pred_class=prediction_filter.confusion_pred,
                score_threshold=prediction_filter.score_threshold,
                classes=classes or None,
                size=_size_window(prediction_filter),
            )
        return select_image_ids(
            candidate_ids,
            active,
            other=other,
            metric=prediction_filter.metric,
            percentile=prediction_filter.percentile,
            worst=prediction_filter.worst,
            false_alarms=prediction_filter.false_alarms,
            compare=prediction_filter.compare_run_id is not None,
            class_or_size=_has_size_constraint(prediction_filter),
            bin_ids=bin_ids,
            confusion_ids=confusion_ids,
        )

    def overlays_for_images(
        self,
        dataset_id: str,
        image_ids: list[int],
        prediction_filter: PredictionFilter,
        annotations: list[AnnotationRecord] | None = None,
    ) -> tuple[list[PredictionBoxRecord], list[GtMatchRecord]]:
        if not prediction_filter.active_run_id or not image_ids:
            return [], []
        ignored = set(prediction_filter.ignored_classes)
        classes = set(prediction_filter.classes)
        visible = prediction_filter.visible_run_ids or [prediction_filter.active_run_id]
        runs = {run.id: run for run in self.list_runs(dataset_id)}
        wanted_ids = list(dict.fromkeys(image_ids))
        wanted = set(wanted_ids)
        ground_truth = [
            Box(
                id=annotation.id,
                image_id=annotation.image_id,
                class_id=annotation.class_id,
                class_name=annotation.class_name,
                bbox=annotation.bbox_xywh,
                score=1.0,
            )
            for annotation in (annotations or [])
            if annotation.image_id in wanted
        ]
        boxes: list[PredictionBoxRecord] = []
        gt_matches: list[GtMatchRecord] = []
        for run_id in visible:
            run = runs.get(run_id)
            if run is None:
                continue
            predictions = [
                Box(
                    id=row[0],
                    image_id=row[1],
                    class_id=row[2],
                    class_name=row[3],
                    bbox=(row[4], row[5], row[6], row[7]),
                    score=row[8],
                )
                for row in repo.list_prediction_rows_for_images(dataset_id, run_id, wanted_ids)
            ]
            matches = match_predictions(
                ground_truth,
                predictions,
                iou_threshold=prediction_filter.iou_threshold,
                ignored_classes=ignored,
            )
            for image_id in image_ids:
                image = matches.get(image_id)
                if image is None:
                    continue
                for pred in image.preds:
                    if pred.score < prediction_filter.score_threshold or pred.outcome == "ignored":
                        continue
                    if classes and pred.class_name not in classes:
                        continue
                    boxes.append(
                        PredictionBoxRecord(
                            id=pred.id,
                            run_id=run.id,
                            run_name=run.name,
                            image_id=image_id,
                            class_id=pred.class_id,
                            class_name=pred.class_name,
                            bbox_xywh=pred.bbox,
                            score=pred.score,
                            outcome=pred.outcome,
                            iou=pred.iou,
                            matched_gt_id=pred.matched_gt_id,
                        )
                    )
                if run_id != prediction_filter.active_run_id:
                    continue
                for gt in image.gts:
                    outcome, iou, matched_id = display_gt_outcome(
                        gt,
                        image.preds,
                        score_threshold=prediction_filter.score_threshold,
                        iou_threshold=prediction_filter.iou_threshold,
                    )
                    gt_matches.append(
                        GtMatchRecord(
                            annotation_id=gt.id,
                            image_id=image_id,
                            outcome=outcome,
                            iou=iou,
                            matched_prediction_id=matched_id,
                            mistake_score=gt_mistake_score(
                                gt,
                                image.preds,
                                iou_threshold=prediction_filter.iou_threshold,
                                score_threshold=prediction_filter.score_threshold,
                            ),
                        )
                    )
        boxes = [box for box in boxes if box.image_id in wanted]
        return boxes, gt_matches

    def failure_targets(
        self,
        dataset_id: str,
        prediction_filter: PredictionFilter,
        candidate_ids: list[int],
        *,
        outcomes: set[str],
        max_crops: int,
    ):
        restricted = self.filter_image_ids(dataset_id, candidate_ids, prediction_filter)
        image_ids = restricted if restricted is not None else candidate_ids
        ignored = set(prediction_filter.ignored_classes)
        matches = self._matches_for(
            dataset_id, prediction_filter.active_run_id, prediction_filter.iou_threshold, ignored
        )
        return collect_failure_targets(
            matches,
            image_ids,
            score_threshold=prediction_filter.score_threshold,
            iou_threshold=prediction_filter.iou_threshold,
            classes=set(prediction_filter.classes),
            max_side=prediction_filter.max_side,
            outcomes=outcomes,
            max_crops=max_crops,
            size=_size_window(prediction_filter),
            min_side=prediction_filter.min_side,
        )

    def _view_image_ids(
        self, dataset_id: str, request: PredictionSummaryRequest
    ) -> set[int] | None:
        if not _view_limits_images(request.view):
            return None
        from app.services.view_service import view_service

        resolved = view_service.resolve(dataset_id, request.view)
        return {image.id for image in resolved.images}

    def _slice_map(self, dataset_id, run_id, prediction_filter, ignored, classes):
        matches = self._matches_for(dataset_id, run_id, prediction_filter.iou_threshold, ignored)
        return {
            image_id: slice_stats(
                image,
                image_id=image_id,
                score_threshold=prediction_filter.score_threshold,
                iou_threshold=prediction_filter.iou_threshold,
                classes=classes,
                max_side=prediction_filter.max_side,
                size=_size_window(prediction_filter),
                min_side=prediction_filter.min_side,
            )
            for image_id, image in matches.items()
        }

    def _matches_for(
        self,
        dataset_id: str,
        run_id: str,
        iou_threshold: float,
        ignored: set[str],
        tracker: LoadProgress | None = None,
        check_cancel: Callable[[], None] | None = None,
    ) -> dict[int, ImageEval]:
        key = (dataset_id, run_id, round(float(iou_threshold), 4), tuple(sorted(ignored)))
        cached = self._cached_matches(key, tracker)
        if cached is not None:
            return cached
        with self._compute_lock(("match", *key)):
            cached = self._cached_matches(key, tracker)
            if cached is not None:
                return cached
            if check_cancel is not None:
                check_cancel()
            if tracker is not None:
                tracker.start("load_gt")
            ground_truth = self._ground_truth_boxes(dataset_id)
            if tracker is not None:
                tracker.update("load_gt", len(ground_truth), len(ground_truth))
                tracker.start("load_detections")
            predictions = self._prediction_boxes(dataset_id, run_id)
            if tracker is not None:
                tracker.update("load_detections", len(predictions), len(predictions))

            def on_match(done: int, total: int) -> None:
                if check_cancel is not None:
                    check_cancel()
                if tracker is not None:
                    tracker.update("match", done, total)

            matched = match_predictions(
                ground_truth,
                predictions,
                iou_threshold=iou_threshold,
                ignored_classes=ignored,
                on_progress=on_match,
            )
            if check_cancel is not None:
                check_cancel()
            with self._lock:
                self._matches[key] = matched
            return matched

    def _cached_matches(
        self,
        key: tuple[str, str, float, tuple[str, ...]],
        tracker: LoadProgress | None,
    ) -> dict[int, ImageEval] | None:
        with self._lock:
            cached = self._matches.get(key)
        if cached is None:
            return None
        if tracker is not None:
            gt_count = sum(len(image.gts) for image in cached.values())
            pred_count = sum(len(image.preds) for image in cached.values())
            tracker.update("load_gt", gt_count, gt_count)
            tracker.update("load_detections", pred_count, pred_count)
            tracker.update("match", gt_count + pred_count, gt_count + pred_count)
        return cached

    def _ap_for(
        self,
        dataset_id: str,
        run_id: str,
        ignored: set[str],
        on_progress: Callable[[int, int], None] | None = None,
        check_cancel: Callable[[], None] | None = None,
    ):
        key = (dataset_id, run_id, tuple(sorted(ignored)))
        cached = self._cached_ap(key, on_progress)
        if cached is not None:
            return cached
        with self._compute_lock(("ap", *key)):
            cached = self._cached_ap(key, on_progress)
            if cached is not None:
                return cached
            if check_cancel is not None:
                check_cancel()
            scores = class_average_precision(
                self._ground_truth_boxes(dataset_id),
                self._prediction_boxes(dataset_id, run_id),
                ignored_classes=ignored,
                on_progress=on_progress,
            )
            if check_cancel is not None:
                check_cancel()
            with self._lock:
                self._ap[key] = scores
            return scores

    def _cached_ap(
        self,
        key: tuple[str, str, tuple[str, ...]],
        on_progress: Callable[[int, int], None] | None,
    ):
        with self._lock:
            cached = self._ap.get(key)
        if cached is None:
            return None
        if on_progress is not None:
            count = len(cached)
            on_progress(count, count)
        return cached

    def _prediction_boxes(self, dataset_id: str, run_id: str) -> list[Box]:
        key = (dataset_id, run_id)
        with self._lock:
            cached = self._boxes.get(key)
        if cached is not None:
            return cached
        rows = repo.list_prediction_rows(dataset_id, run_id)
        boxes = [
            Box(
                id=row[0],
                image_id=row[1],
                class_id=row[2],
                class_name=row[3],
                bbox=(row[4], row[5], row[6], row[7]),
                score=row[8],
            )
            for row in rows
        ]
        with self._lock:
            self._boxes[key] = boxes
        return boxes

    def _ground_truth_boxes(self, dataset_id: str) -> list[Box]:
        with self._lock:
            cached = self._ground_truth.get(dataset_id)
        if cached is not None:
            return cached
        bundle = repo.get_dataset_bundle(dataset_id)
        boxes = [
            Box(
                id=ann.id,
                image_id=ann.image_id,
                class_id=ann.class_id,
                class_name=ann.class_name,
                bbox=ann.bbox_xywh,
                score=1.0,
            )
            for ann in bundle.annotations
        ]
        with self._lock:
            self._ground_truth[dataset_id] = boxes
            self._image_ids[dataset_id] = {image.id for image in bundle.images}
        return boxes

    def _category_names(self, dataset_id: str, source_uri: str, annotations) -> dict[int, str]:
        with self._lock:
            cached = self._categories.get(dataset_id)
        if cached is not None:
            return cached
        names = {int(ann.class_id): ann.class_name for ann in annotations}
        path = self._resolve_path(source_uri)
        if Path(path).is_file():
            try:
                with Path(path).open("r", encoding="utf-8") as handle:
                    payload = json.load(handle)
                for category in payload.get("categories") or []:
                    class_id = int(category["id"])
                    names.setdefault(class_id, str(category.get("name") or f"class_{class_id}"))
            except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
                pass
        with self._lock:
            self._categories[dataset_id] = names
        return names

    def _resolve_path(self, stored: str) -> str:
        workspace = getattr(repo, "workspace", None)
        project_root = getattr(workspace, "project_root", None)
        return load_stored_path(stored, project_root)

    def _invalidate(self, dataset_id: str, run_id: str | None = None) -> None:
        with self._lock:
            self._ground_truth.pop(dataset_id, None)
            self._image_ids.pop(dataset_id, None)
            self._categories.pop(dataset_id, None)
            for key in list(self._boxes):
                if key[0] == dataset_id and (run_id is None or key[1] == run_id):
                    self._boxes.pop(key, None)
            for key in list(self._matches):
                if key[0] == dataset_id and (run_id is None or key[1] == run_id):
                    self._matches.pop(key, None)
            for key in list(self._ap):
                if key[0] == dataset_id and (run_id is None or key[1] == run_id):
                    self._ap.pop(key, None)
            for key in list(self._compute_locks):
                if len(key) > 2 and key[1] == dataset_id and (run_id is None or key[2] == run_id):
                    self._compute_locks.pop(key, None)
        with self._job_lock:
            self._metric_generation[dataset_id] = self._metric_generation.get(dataset_id, 0) + 1
            self._metric_scope.pop(dataset_id, None)
            for key in list(self._summary_tasks):
                if key[0] == dataset_id:
                    self._summary_tasks.pop(key, None)


def _parse_detection_file(
    path: str,
    categories: dict[int, str],
    known_image_ids: set[int],
    report: _ProgressReport | None = None,
) -> tuple[list[tuple[int, int, int, str, float, float, float, float, float]], int]:
    reporter = report or _ProgressReport(None)
    text = _read_text(path, reporter)
    reporter(_READ_END, "Parsing detections", force=True)
    index = _skip_ws(text, 0)
    if index >= len(text):
        raise ValueError("Prediction file is empty.")
    if text[index] == "[":
        return _rows_from_detection_stream(text, index + 1, categories, known_image_ids, reporter)
    if text[index] != "{":
        raise TypeError("Prediction file must be a COCO results list or a COCO dict.")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Prediction file is not valid JSON: {exc}") from exc
    file_categories = dict(categories)
    for category in payload.get("categories") or []:
        class_id = int(category["id"])
        name = str(category.get("name") or file_categories.get(class_id) or f"class_{class_id}")
        file_categories[class_id] = name
    detections = payload.get("annotations") or payload.get("detections") or []
    rows, unknown = _rows_from_detections(
        detections, file_categories, known_image_ids, reporter, _READ_END, _PARSE_END
    )
    return rows, unknown


def _read_text(path: str, report: _ProgressReport) -> str:
    source = Path(path)
    size = max(source.stat().st_size, 1)
    chunks: list[bytes] = []
    read = 0
    with source.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
            read += len(chunk)
            report(
                _READ_END * read / size,
                f"Reading file ({_format_bytes(read)} / {_format_bytes(size)})",
                completed=read,
                total=size,
            )
    try:
        return b"".join(chunks).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Prediction file must be UTF-8 JSON.") from exc


def _rows_from_detection_stream(
    text: str,
    start: int,
    categories: dict[int, str],
    known_image_ids: set[int],
    report: _ProgressReport,
) -> tuple[list[tuple[int, int, int, str, float, float, float, float, float]], int]:
    decoder = json.JSONDecoder()
    length = max(len(text), 1)
    index = start
    rows: list[tuple[int, int, int, str, float, float, float, float, float]] = []
    unknown = 0
    seen = 0
    while index < len(text):
        index = _skip_ws(text, index)
        if index >= len(text) or text[index] == "]":
            break
        if text[index] == ",":
            index += 1
            continue
        try:
            item, end = decoder.raw_decode(text, index)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Prediction file is not valid JSON: {exc}") from exc
        index = end
        seen += 1
        if isinstance(item, dict):
            row, skipped = _detection_row(item, seen, categories, known_image_ids)
            if skipped:
                unknown += 1
            elif row is not None:
                rows.append(row)
        if seen % 2000 == 0:
            report(
                _READ_END + (_PARSE_END - _READ_END) * (index / length),
                f"Parsing detections ({seen:,} boxes)",
            )
    report(_PARSE_END, f"Parsed {seen:,} boxes", force=True)
    return rows, unknown


def _rows_from_detections(
    detections: list,
    categories: dict[int, str],
    known_image_ids: set[int],
    report: _ProgressReport,
    start_fraction: float,
    end_fraction: float,
) -> tuple[list[tuple[int, int, int, str, float, float, float, float, float]], int]:
    rows: list[tuple[int, int, int, str, float, float, float, float, float]] = []
    unknown = 0
    total = len(detections)
    for index, item in enumerate(detections, start=1):
        if not isinstance(item, dict):
            continue
        row, skipped = _detection_row(item, index, categories, known_image_ids)
        if skipped:
            unknown += 1
        elif row is not None:
            rows.append(row)
        if total and (index == total or index % 2000 == 0):
            fraction = start_fraction + (end_fraction - start_fraction) * (index / total)
            report(fraction, f"Reading boxes ({index:,} / {total:,})", completed=index, total=total)
    return rows, unknown


def _detection_row(
    item: dict, index: int, categories: dict[int, str], known_image_ids: set[int]
) -> tuple[tuple[int, int, int, str, float, float, float, float, float] | None, bool]:
    image_id = int(item["image_id"])
    if image_id not in known_image_ids:
        return None, True
    class_id = int(item["category_id"])
    bbox = item.get("bbox") or [0, 0, 0, 0]
    x, y, width, height = (float(value) for value in bbox[:4])
    score = float(item.get("score", 1.0))
    return (
        index,
        image_id,
        class_id,
        categories.get(class_id, f"class_{class_id}"),
        x,
        y,
        width,
        height,
        score,
    ), False


def _skip_ws(text: str, index: int) -> int:
    length = len(text)
    while index < length and text[index] in " \t\r\n":
        index += 1
    return index


_READ_END = 0.08
_PARSE_END = 0.25
_SAVE_START = 0.25


def _selected_classes(source) -> set[str] | None:
    names = [
        str(name) for name in (getattr(source, "class_names", None) or []) if str(name).strip()
    ]
    single = getattr(source, "class_name", None)
    if single and single not in names:
        names.append(str(single))
    if not names:
        return None
    return set(names)


def _size_window(source) -> SizeWindow | None:
    return size_window_from(
        min_width=source.min_width,
        max_width=source.max_width,
        min_height=source.min_height,
        max_height=source.max_height,
    )


def _view_limits_images(view: ViewSpec | None) -> bool:
    if view is None:
        return False
    return bool(view.filters) or view.similarity is not None


def _metric_scope_key(dataset_id: str, request: PredictionSummaryRequest) -> str:
    view = request.view
    payload = {
        "dataset_id": dataset_id,
        "run_ids": list(request.run_ids),
        "iou_threshold": round(float(request.iou_threshold), 4),
        "ignored_classes": sorted(request.ignored_classes),
        "view": None
        if view is None or not _view_limits_images(view)
        else {
            "filters": [clause.model_dump(mode="json") for clause in view.filters],
            "similarity": None
            if view.similarity is None
            else view.similarity.model_dump(mode="json"),
            "unit": view.unit,
        },
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _summary_identity(dataset_id: str, request: PredictionSummaryRequest) -> str:
    payload = json.loads(_metric_scope_key(dataset_id, request))
    payload.update(
        {
            "score_threshold": request.score_threshold,
            "class_name": request.class_name,
            "class_names": sorted(request.class_names),
            "min_width": request.min_width,
            "max_width": request.max_width,
            "min_height": request.min_height,
            "max_height": request.max_height,
        }
    )
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _image_selection_active(prediction_filter: PredictionFilter) -> bool:
    return any(
        (
            _has_size_constraint(prediction_filter),
            prediction_filter.percentile is not None,
            prediction_filter.false_alarms,
            prediction_filter.compare_run_id is not None,
            prediction_filter.score_bin is not None,
            bool(prediction_filter.confusion_gt and prediction_filter.confusion_pred),
            prediction_filter.metric == "mistakenness",
        )
    )


def _has_size_constraint(prediction_filter: PredictionFilter) -> bool:
    return (
        prediction_filter.max_side is not None
        or prediction_filter.min_side is not None
        or _size_window(prediction_filter) is not None
    )


def _format_bytes(size: int) -> str:
    if size < 1024 * 1024:
        return f"{size / 1024:.0f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


class _ProgressReport:
    def __init__(self, callback: Callable[..., None] | None) -> None:
        self._callback = callback
        self._last = 0.0

    def __call__(
        self,
        fraction: float,
        message: str,
        *,
        force: bool = False,
        completed: int | None = None,
        total: int | None = None,
    ) -> None:
        if self._callback is None:
            return
        now = time.monotonic()
        if not force and self._last and now - self._last < 0.2:
            return
        self._last = now
        bounded = max(0.0, min(float(fraction), 1.0))
        if completed is None:
            self._callback(bounded, message)
            return
        self._callback(bounded, message, completed=completed, total=total)


prediction_service = PredictionService()
