from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field

FP_OUTCOMES = {"background", "class_confusion", "duplicate"}
_CROP_OUTCOME_ORDER = (
    "tp",
    "background",
    "class_confusion",
    "duplicate",
    "fn",
    "localization_miss",
)
SIZE_EDGES = (0.0, 8.0, 16.0, 32.0, 64.0, 128.0, math.inf)
CALIBRATION_BINS = 15
PR_POINT_LIMIT = 200
AP_IOU_THRESHOLDS = tuple(0.5 + 0.05 * index for index in range(10))
MAX_DETECTIONS_PER_IMAGE = 100


@dataclass(slots=True)
class Box:
    id: int
    image_id: int
    class_id: int
    class_name: str
    bbox: tuple[float, float, float, float]
    score: float = 1.0


@dataclass(slots=True)
class PredEval:
    id: int
    class_id: int
    class_name: str
    bbox: tuple[float, float, float, float]
    score: float
    outcome: str
    iou: float
    matched_gt_id: int | None
    overlap_gt_class: str | None


@dataclass(slots=True)
class GtEval:
    id: int
    class_id: int
    class_name: str
    bbox: tuple[float, float, float, float]
    outcome: str
    iou: float
    matched_pred_id: int | None
    matched_score: float


@dataclass(slots=True)
class ImageEval:
    preds: list[PredEval] = field(default_factory=list)
    gts: list[GtEval] = field(default_factory=list)


@dataclass(slots=True)
class SliceStats:
    image_id: int
    gt_count: int
    tp_count: int
    fn_count: int
    fp_count: int
    matched_gt_ids: tuple[int, ...]
    sliced_gt_ids: tuple[int, ...]
    miss_rate: float
    mean_iou: float
    f1: float
    has_sliced_gt: bool
    has_false_alarm: bool
    mistakenness: float = 0.0


@dataclass(slots=True)
class PRPoint:
    score: float
    precision: float
    recall: float


@dataclass(slots=True)
class CalibrationBin:
    index: int
    low: float
    high: float
    count: int
    mean_score: float | None
    precision: float | None


@dataclass(slots=True)
class ClassMetrics:
    class_name: str
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int
    ap50: float | None
    ap50_95: float | None


@dataclass(slots=True)
class SizeBinRecall:
    label: str
    low: float
    high: float | None
    gt_count: int
    matched: int
    recall: float | None


@dataclass(slots=True)
class ConfusionCell:
    gt_class: str
    pred_class: str
    count: int


@dataclass(frozen=True, slots=True)
class SizeWindow:
    min_width: float | None = None
    max_width: float | None = None
    min_height: float | None = None
    max_height: float | None = None

    def active(self) -> bool:
        return any(
            value is not None
            for value in (self.min_width, self.max_width, self.min_height, self.max_height)
        )


def size_window_from(
    *,
    min_width: float | None,
    max_width: float | None,
    min_height: float | None,
    max_height: float | None,
) -> SizeWindow | None:
    window = SizeWindow(
        min_width=min_width, max_width=max_width, min_height=min_height, max_height=max_height
    )
    if not window.active():
        return None
    return window


@dataclass(slots=True)
class OperatingMetrics:
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int
    per_class: list[ClassMetrics]
    pr_curve: list[PRPoint]
    calibration: list[CalibrationBin]
    ece: float | None
    size_bins: list[SizeBinRecall]
    confusion: list[ConfusionCell]


def box_iou(
    left: tuple[float, float, float, float], right: tuple[float, float, float, float]
) -> float:
    left_x2 = left[0] + left[2]
    left_y2 = left[1] + left[3]
    right_x2 = right[0] + right[2]
    right_y2 = right[1] + right[3]
    inter_w = min(left_x2, right_x2) - max(left[0], right[0])
    inter_h = min(left_y2, right_y2) - max(left[1], right[1])
    if inter_w <= 0 or inter_h <= 0:
        return 0.0
    intersection = inter_w * inter_h
    union = left[2] * left[3] + right[2] * right[3] - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def match_predictions(
    ground_truth: list[Box],
    predictions: list[Box],
    *,
    iou_threshold: float,
    ignored_classes: set[str],
    on_progress: Callable[[int, int], None] | None = None,
) -> dict[int, ImageEval]:
    gt_by_image: dict[int, list[Box]] = defaultdict(list)
    pred_by_image: dict[int, list[Box]] = defaultdict(list)
    for box in ground_truth:
        gt_by_image[box.image_id].append(box)
    for box in predictions:
        pred_by_image[box.image_id].append(box)
    total = len(ground_truth) + len(predictions)
    ordered = list(set(gt_by_image) | set(pred_by_image))
    if on_progress is not None:
        on_progress(0, total)
    if not ordered:
        return {}
    stride = 1 if len(ordered) <= 400 else max(1, len(ordered) // 200)
    matched: dict[int, ImageEval] = {}
    done = 0
    for index, image_id in enumerate(ordered):
        gt = gt_by_image.get(image_id, [])
        preds = pred_by_image.get(image_id, [])
        matched[image_id] = _match_image(
            gt,
            preds,
            iou_threshold=iou_threshold,
            ignored_classes=ignored_classes,
        )
        done += len(gt) + len(preds)
        if on_progress is not None and (index + 1 == len(ordered) or index % stride == 0):
            on_progress(done, total)
        if index % 24 == 0:
            time.sleep(0)
    return matched


def operating_metrics(
    matches: dict[int, ImageEval],
    *,
    score_threshold: float,
    iou_threshold: float,
    class_name: str | None = None,
    classes: set[str] | None = None,
    ap_by_class: dict[str, tuple[float | None, float | None]] | None = None,
    size: SizeWindow | None = None,
) -> OperatingMetrics:
    selected = set(classes) if classes else ({class_name} if class_name else None)
    if selected is not None and not selected:
        selected = None
    totals = _count_detections(matches, score_threshold, selected, size)
    per_class = _per_class_metrics(matches, score_threshold, ap_by_class or {}, size, selected)
    return OperatingMetrics(
        precision=totals[0],
        recall=totals[1],
        f1=totals[2],
        tp=totals[3],
        fp=totals[4],
        fn=totals[5],
        per_class=per_class,
        pr_curve=_precision_recall_curve(matches, size, selected),
        calibration=_calibration(matches, selected, size),
        ece=_expected_calibration_error(matches, selected, size),
        size_bins=_size_bin_recall(matches, score_threshold, selected, size),
        confusion=_confusion(matches, score_threshold, size, selected),
    )


def class_average_precision(
    ground_truth: list[Box],
    predictions: list[Box],
    *,
    ignored_classes: set[str],
    on_progress: Callable[[int, int], None] | None = None,
) -> dict[str, tuple[float | None, float | None]]:
    gt_by_class: dict[str, list[Box]] = defaultdict(list)
    pred_by_class: dict[str, list[Box]] = defaultdict(list)
    for box in ground_truth:
        if box.class_name not in ignored_classes:
            gt_by_class[box.class_name].append(box)
    for box in predictions:
        if box.class_name not in ignored_classes:
            pred_by_class[box.class_name].append(box)
    class_names = sorted(set(gt_by_class) | set(pred_by_class))
    passes = 1 + len(AP_IOU_THRESHOLDS)
    weights = {name: max(len(pred_by_class.get(name, [])), 1) for name in class_names}
    total = sum(weights.values()) * passes
    if on_progress is not None:
        on_progress(0, total)

    def report(done: int, count: int, origin: int, weight: int) -> None:
        if on_progress is None or total <= 0:
            return
        if count <= 0:
            on_progress(min(total, origin + weight), total)
            return
        on_progress(min(total, origin + int(weight * done / count)), total)

    scores: dict[str, tuple[float | None, float | None]] = {}
    cursor = 0
    for class_name in class_names:
        gt_boxes = gt_by_class.get(class_name, [])
        pred_boxes = pred_by_class.get(class_name, [])
        weight = weights[class_name]
        if not gt_boxes:
            scores[class_name] = (None, None)
            cursor += weight * passes
            if on_progress is not None:
                on_progress(min(cursor, total), total)
            continue
        ap50 = _average_precision(
            gt_boxes,
            pred_boxes,
            0.5,
            on_progress=lambda done, count, origin=cursor, weight=weight: report(
                done, count, origin, weight
            ),
        )
        time.sleep(0)
        cursor += weight
        ap_values = []
        for iou_threshold in AP_IOU_THRESHOLDS:
            ap_values.append(
                _average_precision(
                    gt_boxes,
                    pred_boxes,
                    iou_threshold,
                    on_progress=lambda done, count, origin=cursor, weight=weight: report(
                        done, count, origin, weight
                    ),
                )
            )
            cursor += weight
        scores[class_name] = (ap50, sum(ap_values) / len(ap_values))
    if on_progress is not None:
        on_progress(total, total)
    return scores


def mean_ap(
    ap_by_class: dict[str, tuple[float | None, float | None]],
) -> tuple[float | None, float | None]:
    ap50_values = [value[0] for value in ap_by_class.values() if value[0] is not None]
    ap_values = [value[1] for value in ap_by_class.values() if value[1] is not None]
    ap50 = sum(ap50_values) / len(ap50_values) if ap50_values else None
    ap5095 = sum(ap_values) / len(ap_values) if ap_values else None
    return ap50, ap5095


def slice_stats(
    image: ImageEval,
    *,
    image_id: int,
    score_threshold: float,
    iou_threshold: float,
    classes: set[str],
    max_side: float | None,
    size: SizeWindow | None = None,
    min_side: float | None = None,
) -> SliceStats:
    preds_by_id = {pred.id: pred for pred in image.preds}
    sliced = [
        gt
        for gt in image.gts
        if gt.outcome != "ignored"
        and _class_selected(gt.class_name, classes)
        and _within_side(gt.bbox, max_side, min_side)
        and _bbox_in_size(gt.bbox, size)
    ]
    matched_ids: list[int] = []
    ious: list[float] = []
    for gt in sliced:
        matched_pred = (
            preds_by_id.get(gt.matched_pred_id) if gt.matched_pred_id is not None else None
        )
        detected = gt.outcome == "tp" and gt.matched_score >= score_threshold
        if detected and size is not None:
            detected = matched_pred is not None and _bbox_in_size(matched_pred.bbox, size)
        if detected:
            matched_ids.append(gt.id)
            ious.append(gt.iou)
        else:
            ious.append(0.0)
    tp_count = len(matched_ids)
    fn_count = len(sliced) - tp_count
    fp_count = 0
    for pred in image.preds:
        if pred.score < score_threshold or pred.outcome not in FP_OUTCOMES:
            continue
        if not _class_selected(pred.class_name, classes) or not _bbox_in_size(pred.bbox, size):
            continue
        fp_count += 1
    gt_count = len(sliced)
    _, _, f1 = _rates(tp_count, fp_count, fn_count)
    return SliceStats(
        image_id=image_id,
        gt_count=gt_count,
        tp_count=tp_count,
        fn_count=fn_count,
        fp_count=fp_count,
        matched_gt_ids=tuple(matched_ids),
        sliced_gt_ids=tuple(gt.id for gt in sliced),
        miss_rate=(fn_count / gt_count) if gt_count else 0.0,
        mean_iou=(sum(ious) / len(ious)) if ious else 0.0,
        f1=f1,
        has_sliced_gt=gt_count > 0,
        has_false_alarm=fp_count > 0 and gt_count == 0,
        mistakenness=max(
            (
                gt_mistake_score(
                    gt, image.preds, iou_threshold=iou_threshold, score_threshold=score_threshold
                )
                for gt in sliced
            ),
            default=0.0,
        ),
    )


def select_image_ids(
    candidate_ids: list[int],
    active: dict[int, SliceStats],
    *,
    other: dict[int, SliceStats] | None,
    metric: str,
    percentile: float | None,
    worst: bool,
    false_alarms: bool,
    compare: bool,
    class_or_size: bool,
    bin_ids: set[int] | None,
    confusion_ids: set[int] | None = None,
) -> list[int] | None:
    mistake_rank = metric == "mistakenness"
    restricts = any(
        (
            class_or_size,
            percentile is not None,
            false_alarms,
            compare,
            bin_ids is not None,
            confusion_ids is not None,
            mistake_rank,
        )
    )
    if not restricts:
        return None

    def apply_sets(ids: list[int]) -> list[int]:
        if bin_ids is not None:
            ids = [image_id for image_id in ids if image_id in bin_ids]
        if confusion_ids is not None:
            ids = [image_id for image_id in ids if image_id in confusion_ids]
        return ids

    if not any((class_or_size, percentile is not None, false_alarms, compare, mistake_rank)):
        return apply_sets(list(candidate_ids))

    with_gt: list[SliceStats] = []
    false_alarm_ids: list[int] = []
    for image_id in candidate_ids:
        stats = active.get(image_id) or _empty_stats(image_id)
        other_stats = other.get(image_id) if other else None
        if stats.has_sliced_gt:
            if compare and not _gt_disagrees(stats, other_stats):
                continue
            with_gt.append(stats)
        elif false_alarms and _include_false_alarm(stats, other_stats, compare):
            false_alarm_ids.append(image_id)

    use_gt_set = class_or_size or percentile is not None or compare or mistake_rank
    ranked: list[int] = []
    if use_gt_set:
        if percentile is not None:
            chosen = _take_percentile(with_gt, metric=metric, percentile=percentile, worst=worst)
            ranked = [stats.image_id for stats in _order_stats(chosen, metric=metric, worst=worst)]
        elif mistake_rank:
            ranked = [stats.image_id for stats in _order_stats(with_gt, metric=metric, worst=worst)]
        else:
            chosen_ids = {stats.image_id for stats in with_gt}
            ranked = [image_id for image_id in candidate_ids if image_id in chosen_ids]
    if false_alarms:
        false_alarm_ids.sort(
            key=lambda image_id: (
                -(active.get(image_id) or _empty_stats(image_id)).fp_count,
                image_id,
            )
        )
        if use_gt_set:
            seen = set(ranked)
            ranked.extend(image_id for image_id in false_alarm_ids if image_id not in seen)
        else:
            ranked = false_alarm_ids
    return apply_sets(ranked)


def display_gt_outcome(
    gt: GtEval, preds: list[PredEval], *, score_threshold: float, iou_threshold: float
) -> tuple[str, float, int | None]:
    if gt.outcome == "ignored":
        return "ignored", 0.0, None
    if gt.outcome == "tp" and gt.matched_score >= score_threshold:
        return "tp", gt.iou, gt.matched_pred_id
    best_iou = 0.0
    for pred in preds:
        if (
            pred.score < score_threshold
            or pred.class_name != gt.class_name
            or pred.outcome == "ignored"
        ):
            continue
        best_iou = max(best_iou, box_iou(gt.bbox, pred.bbox))
    if 0.1 <= best_iou < iou_threshold:
        return "localization_miss", best_iou, None
    return "fn", best_iou, None


def score_bin_index(score: float, bin_count: int = CALIBRATION_BINS) -> int:
    if score >= 1:
        return bin_count - 1
    if score <= 0:
        return 0
    return min(bin_count - 1, int(score * bin_count))


def images_in_score_bin(
    matches: dict[int, ImageEval], *, bin_index: int, classes: set[str]
) -> set[int]:
    image_ids: set[int] = set()
    for image_id, image in matches.items():
        for pred in image.preds:
            if pred.outcome == "ignored" or not _class_selected(pred.class_name, classes):
                continue
            if score_bin_index(pred.score) == bin_index:
                image_ids.add(image_id)
                break
    return image_ids


@dataclass(slots=True)
class FailureTarget:
    image_id: int
    class_name: str
    outcome: str
    score: float
    bbox: tuple[float, float, float, float]
    area: float


def collect_failure_targets(
    matches: dict[int, ImageEval],
    image_ids: list[int],
    *,
    score_threshold: float,
    iou_threshold: float,
    classes: set[str],
    max_side: float | None,
    outcomes: set[str],
    max_crops: int,
    size: SizeWindow | None = None,
    min_side: float | None = None,
) -> list[FailureTarget]:
    grouped: dict[str, list[FailureTarget]] = {outcome: [] for outcome in outcomes}
    allowed = set(image_ids)
    for image_id, image in matches.items():
        if image_id not in allowed:
            continue
        for pred in image.preds:
            if pred.score < score_threshold or pred.outcome not in outcomes or pred.outcome == "tp":
                continue
            if not _class_selected(pred.class_name, classes) or not _bbox_in_size(pred.bbox, size):
                continue
            grouped[pred.outcome].append(
                FailureTarget(
                    image_id=image_id,
                    class_name=pred.class_name,
                    outcome=pred.outcome,
                    score=pred.score,
                    bbox=pred.bbox,
                    area=pred.bbox[2] * pred.bbox[3],
                )
            )
        for gt in image.gts:
            if not _class_selected(gt.class_name, classes) or not _within_side(
                gt.bbox, max_side, min_side
            ):
                continue
            if not _bbox_in_size(gt.bbox, size):
                continue
            outcome, _iou, _pred_id = display_gt_outcome(
                gt, image.preds, score_threshold=score_threshold, iou_threshold=iou_threshold
            )
            if outcome not in outcomes:
                continue
            grouped[outcome].append(
                FailureTarget(
                    image_id=image_id,
                    class_name=gt.class_name,
                    outcome=outcome,
                    score=gt.matched_score if outcome == "tp" else 0.0,
                    bbox=gt.bbox,
                    area=gt.bbox[2] * gt.bbox[3],
                )
            )
    for outcome, items in grouped.items():
        if outcome in {"fn", "localization_miss"}:
            items.sort(key=lambda item: (-item.area, item.image_id))
        else:
            items.sort(key=lambda item: (-item.score, -item.area, item.image_id))
    return _take_even_shares(grouped, max_crops)


def _match_image(
    ground_truth: list[Box],
    predictions: list[Box],
    *,
    iou_threshold: float,
    ignored_classes: set[str],
) -> ImageEval:
    scored = [box for box in ground_truth if box.class_name not in ignored_classes]
    ignored = [box for box in ground_truth if box.class_name in ignored_classes]
    order = sorted(predictions, key=lambda box: (-box.score, box.id))
    matched_gt: set[int] = set()
    gt_assignment: dict[int, tuple[int, float, float]] = {}
    pred_rows: list[PredEval] = []
    for pred in order:
        best_gt: Box | None = None
        best_iou = 0.0
        for gt in scored:
            if gt.id in matched_gt or gt.class_name != pred.class_name:
                continue
            overlap = box_iou(pred.bbox, gt.bbox)
            if overlap >= iou_threshold and overlap > best_iou:
                best_gt = gt
                best_iou = overlap
        if best_gt is not None:
            matched_gt.add(best_gt.id)
            gt_assignment[best_gt.id] = (pred.id, best_iou, pred.score)
            pred_rows.append(
                PredEval(
                    id=pred.id,
                    class_id=pred.class_id,
                    class_name=pred.class_name,
                    bbox=pred.bbox,
                    score=pred.score,
                    outcome="tp",
                    iou=best_iou,
                    matched_gt_id=best_gt.id,
                    overlap_gt_class=best_gt.class_name,
                )
            )
            continue
        pred_rows.append(_false_positive(pred, scored, ignored, matched_gt, iou_threshold))
    gt_rows = [_gt_row(gt, gt_assignment, ignored=False) for gt in scored]
    gt_rows.extend(_gt_row(gt, {}, ignored=True) for gt in ignored)
    return ImageEval(preds=pred_rows, gts=gt_rows)


def _false_positive(
    pred: Box, scored: list[Box], ignored: list[Box], matched_gt: set[int], iou_threshold: float
) -> PredEval:
    duplicate_iou = 0.0
    duplicate_gt: Box | None = None
    confusion_iou = 0.0
    confusion_gt: Box | None = None
    ignore_iou = 0.0
    for gt in scored:
        overlap = box_iou(pred.bbox, gt.bbox)
        if overlap < iou_threshold:
            continue
        if gt.class_name == pred.class_name and gt.id in matched_gt and overlap > duplicate_iou:
            duplicate_iou = overlap
            duplicate_gt = gt
        elif gt.class_name != pred.class_name and overlap > confusion_iou:
            confusion_iou = overlap
            confusion_gt = gt
    for gt in ignored:
        ignore_iou = max(ignore_iou, box_iou(pred.bbox, gt.bbox))
    if duplicate_gt is not None:
        outcome = "duplicate"
        iou = duplicate_iou
        overlap_class = duplicate_gt.class_name
        matched_id = duplicate_gt.id
    elif confusion_gt is not None:
        outcome = "class_confusion"
        iou = confusion_iou
        overlap_class = confusion_gt.class_name
        matched_id = confusion_gt.id
    elif ignore_iou >= iou_threshold:
        outcome = "ignored"
        iou = ignore_iou
        overlap_class = None
        matched_id = None
    else:
        outcome = "background"
        iou = 0.0
        overlap_class = None
        matched_id = None
    return PredEval(
        id=pred.id,
        class_id=pred.class_id,
        class_name=pred.class_name,
        bbox=pred.bbox,
        score=pred.score,
        outcome=outcome,
        iou=iou,
        matched_gt_id=matched_id,
        overlap_gt_class=overlap_class,
    )


def _gt_row(gt: Box, assignment: dict[int, tuple[int, float, float]], *, ignored: bool) -> GtEval:
    if ignored:
        return GtEval(
            id=gt.id,
            class_id=gt.class_id,
            class_name=gt.class_name,
            bbox=gt.bbox,
            outcome="ignored",
            iou=0.0,
            matched_pred_id=None,
            matched_score=0.0,
        )
    assigned = assignment.get(gt.id)
    if assigned is None:
        return GtEval(
            id=gt.id,
            class_id=gt.class_id,
            class_name=gt.class_name,
            bbox=gt.bbox,
            outcome="fn",
            iou=0.0,
            matched_pred_id=None,
            matched_score=0.0,
        )
    pred_id, iou, score = assigned
    return GtEval(
        id=gt.id,
        class_id=gt.class_id,
        class_name=gt.class_name,
        bbox=gt.bbox,
        outcome="tp",
        iou=iou,
        matched_pred_id=pred_id,
        matched_score=score,
    )


def _count_detections(
    matches: dict[int, ImageEval],
    score_threshold: float,
    classes: set[str] | None,
    size: SizeWindow | None = None,
) -> tuple[float, float, float, int, int, int]:
    tp = fp = fn = 0
    for image in matches.values():
        preds_by_id = {pred.id: pred for pred in image.preds}
        gts_by_id = {gt.id: gt for gt in image.gts}
        for pred in image.preds:
            role = _prediction_role(pred, gts_by_id, score_threshold, classes, size)
            if role == "tp":
                tp += 1
            elif role == "fp":
                fp += 1
        for gt in image.gts:
            if gt.outcome == "ignored":
                continue
            if classes is not None and gt.class_name not in classes:
                continue
            if not _bbox_in_size(gt.bbox, size):
                continue
            matched_pred = (
                preds_by_id.get(gt.matched_pred_id) if gt.matched_pred_id is not None else None
            )
            covered = (
                gt.outcome == "tp"
                and gt.matched_score >= score_threshold
                and matched_pred is not None
                and _prediction_role(matched_pred, gts_by_id, score_threshold, classes, size)
                == "tp"
            )
            if not covered:
                fn += 1
    precision, recall, f1 = _rates(tp, fp, fn)
    return precision, recall, f1, tp, fp, fn


def _prediction_role(
    pred: PredEval,
    gts_by_id: dict[int, GtEval],
    score_threshold: float,
    classes: set[str] | None,
    size: SizeWindow | None,
) -> str | None:
    if pred.score < score_threshold or pred.outcome == "ignored":
        return None
    if classes is not None and pred.class_name not in classes:
        return None
    if not _bbox_in_size(pred.bbox, size):
        return None
    if pred.outcome == "tp":
        gt = gts_by_id.get(pred.matched_gt_id) if pred.matched_gt_id is not None else None
        if gt is None or gt.outcome == "ignored" or not _bbox_in_size(gt.bbox, size):
            return None
        if classes is not None and gt.class_name not in classes:
            return None
        return "tp"
    if pred.outcome in FP_OUTCOMES:
        return "fp"
    return None


def _per_class_metrics(
    matches: dict[int, ImageEval],
    score_threshold: float,
    ap_by_class: dict[str, tuple[float | None, float | None]],
    size: SizeWindow | None = None,
    classes: set[str] | None = None,
) -> list[ClassMetrics]:
    names: set[str] = set(ap_by_class)
    for image in matches.values():
        names.update(
            gt.class_name
            for gt in image.gts
            if gt.outcome != "ignored"
            and _bbox_in_size(gt.bbox, size)
            and _class_selected(gt.class_name, classes or set())
        )
        names.update(
            pred.class_name
            for pred in image.preds
            if pred.outcome != "ignored"
            and pred.score >= score_threshold
            and _bbox_in_size(pred.bbox, size)
            and _class_selected(pred.class_name, classes or set())
        )
    if classes:
        names = {name for name in names if name in classes}
    rows: list[ClassMetrics] = []
    for class_name in sorted(names):
        precision, recall, f1, tp, fp, fn = _count_detections(
            matches, score_threshold, {class_name}, size
        )
        ap50, ap5095 = ap_by_class.get(class_name, (None, None))
        rows.append(
            ClassMetrics(
                class_name=class_name,
                precision=precision,
                recall=recall,
                f1=f1,
                tp=tp,
                fp=fp,
                fn=fn,
                ap50=ap50,
                ap50_95=ap5095,
            )
        )
    return rows


def _precision_recall_curve(
    matches: dict[int, ImageEval], size: SizeWindow | None = None, classes: set[str] | None = None
) -> list[PRPoint]:
    pairs: list[tuple[float, int, bool]] = []
    gt_count = 0
    for image in matches.values():
        gt_count += sum(
            1
            for gt in image.gts
            if gt.outcome != "ignored"
            and _bbox_in_size(gt.bbox, size)
            and _class_selected(gt.class_name, classes or set())
        )
        gts_by_id = {gt.id: gt for gt in image.gts}
        for pred in image.preds:
            role = _prediction_role(pred, gts_by_id, 0.0, classes, size)
            if role is None:
                continue
            pairs.append((pred.score, pred.id, role == "tp"))
    if not pairs or gt_count == 0:
        return []
    pairs.sort(key=lambda item: (-item[0], item[1]))
    tp = 0
    fp = 0
    points: list[PRPoint] = []
    for score, _pred_id, is_tp in pairs:
        if is_tp:
            tp += 1
        else:
            fp += 1
        precision, recall, _f1 = _rates(tp, fp, gt_count - tp)
        points.append(PRPoint(score=score, precision=precision, recall=recall))
    return _subsample_points(points, PR_POINT_LIMIT)


def _calibration(
    matches: dict[int, ImageEval], classes: set[str] | None, size: SizeWindow | None = None
) -> list[CalibrationBin]:
    totals = [0 for _ in range(CALIBRATION_BINS)]
    score_sums = [0.0 for _ in range(CALIBRATION_BINS)]
    true_positives = [0 for _ in range(CALIBRATION_BINS)]
    for image in matches.values():
        gts_by_id = {gt.id: gt for gt in image.gts}
        for pred in image.preds:
            role = _prediction_role(pred, gts_by_id, 0.0, classes, size)
            if role is None:
                continue
            index = score_bin_index(pred.score)
            totals[index] += 1
            score_sums[index] += pred.score
            if role == "tp":
                true_positives[index] += 1
    bins: list[CalibrationBin] = []
    width = 1 / CALIBRATION_BINS
    for index, count in enumerate(totals):
        low = index * width
        high = 1.0 if index == CALIBRATION_BINS - 1 else (index + 1) * width
        if count == 0:
            bins.append(
                CalibrationBin(
                    index=index, low=low, high=high, count=0, mean_score=None, precision=None
                )
            )
            continue
        mean_score = score_sums[index] / count
        precision = true_positives[index] / count
        bins.append(
            CalibrationBin(
                index=index,
                low=low,
                high=high,
                count=count,
                mean_score=mean_score,
                precision=precision,
            )
        )
    return bins


def _expected_calibration_error(
    matches: dict[int, ImageEval], classes: set[str] | None, size: SizeWindow | None = None
) -> float | None:
    bins = _calibration(matches, classes, size)
    total = sum(item.count for item in bins)
    if total == 0:
        return None
    error = 0.0
    for item in bins:
        if item.count == 0 or item.mean_score is None or item.precision is None:
            continue
        error += item.count * abs(item.precision - item.mean_score)
    return error / total


def _size_bin_recall(
    matches: dict[int, ImageEval],
    score_threshold: float,
    classes: set[str] | None,
    size: SizeWindow | None = None,
) -> list[SizeBinRecall]:
    gt_counts = [0 for _ in SIZE_EDGES[:-1]]
    hits = [0 for _ in SIZE_EDGES[:-1]]
    for image in matches.values():
        preds_by_id = {pred.id: pred for pred in image.preds}
        for gt in image.gts:
            if gt.outcome == "ignored":
                continue
            if not _class_selected(gt.class_name, classes or set()):
                continue
            if not _bbox_in_size(gt.bbox, size):
                continue
            index = _size_index(max(gt.bbox[2], gt.bbox[3]))
            gt_counts[index] += 1
            matched_pred = (
                preds_by_id.get(gt.matched_pred_id) if gt.matched_pred_id is not None else None
            )
            covered = (
                gt.outcome == "tp"
                and gt.matched_score >= score_threshold
                and (
                    size is None
                    or (matched_pred is not None and _bbox_in_size(matched_pred.bbox, size))
                )
            )
            if covered:
                hits[index] += 1
    rows: list[SizeBinRecall] = []
    for index, low in enumerate(SIZE_EDGES[:-1]):
        high = SIZE_EDGES[index + 1]
        label = f"{int(low)}+" if math.isinf(high) else f"{int(low)}-{int(high)}"
        count = gt_counts[index]
        rows.append(
            SizeBinRecall(
                label=label,
                low=low,
                high=None if math.isinf(high) else high,
                gt_count=count,
                matched=hits[index],
                recall=(hits[index] / count) if count else None,
            )
        )
    return rows


def _confusion_pairs(
    image: ImageEval, score_threshold: float, size: SizeWindow | None, classes: set[str] | None
) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    gts_by_id = {gt.id: gt for gt in image.gts}
    preds_by_id = {pred.id: pred for pred in image.preds}
    for pred in image.preds:
        role = _prediction_role(pred, gts_by_id, score_threshold, classes, size)
        if role == "tp":
            pairs.append((pred.class_name, pred.class_name))
        elif role == "fp" and pred.outcome == "class_confusion":
            pairs.append((pred.overlap_gt_class or "background", pred.class_name))
        elif role == "fp":
            pairs.append(("background", pred.class_name))
    for gt in image.gts:
        if gt.outcome == "ignored" or not _bbox_in_size(gt.bbox, size):
            continue
        if not _class_selected(gt.class_name, classes or set()):
            continue
        matched_pred = (
            preds_by_id.get(gt.matched_pred_id) if gt.matched_pred_id is not None else None
        )
        covered = (
            gt.outcome == "tp"
            and gt.matched_score >= score_threshold
            and matched_pred is not None
            and _prediction_role(matched_pred, gts_by_id, score_threshold, None, size) == "tp"
        )
        if not covered:
            pairs.append((gt.class_name, "missed"))
    return pairs


def _confusion(
    matches: dict[int, ImageEval],
    score_threshold: float,
    size: SizeWindow | None = None,
    classes: set[str] | None = None,
) -> list[ConfusionCell]:
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for image in matches.values():
        for pair in _confusion_pairs(image, score_threshold, size, classes):
            counts[pair] += 1
    cells = [
        ConfusionCell(gt_class=gt_class, pred_class=pred_class, count=count)
        for (gt_class, pred_class), count in counts.items()
    ]
    cells.sort(key=lambda cell: (-cell.count, cell.gt_class, cell.pred_class))
    return cells


def _average_precision(
    ground_truth: list[Box],
    predictions: list[Box],
    iou_threshold: float,
    on_progress: Callable[[int, int], None] | None = None,
) -> float:
    if not ground_truth:
        return 0.0
    limited = _limit_detections(predictions)
    matches = match_predictions(
        ground_truth,
        limited,
        iou_threshold=iou_threshold,
        ignored_classes=set(),
        on_progress=on_progress,
    )
    pairs: list[tuple[float, int, bool]] = []
    for image in matches.values():
        for pred in image.preds:
            if pred.outcome == "ignored":
                continue
            pairs.append((pred.score, pred.id, pred.outcome == "tp"))
    if not pairs:
        return 0.0
    pairs.sort(key=lambda item: (-item[0], item[1]))
    tp = 0
    fp = 0
    gt_count = len(ground_truth)
    recalls: list[float] = []
    precisions: list[float] = []
    for _score, _pred_id, is_tp in pairs:
        if is_tp:
            tp += 1
        else:
            fp += 1
        recalls.append(tp / gt_count)
        precisions.append(tp / (tp + fp))
    for index in range(len(precisions) - 2, -1, -1):
        precisions[index] = max(precisions[index], precisions[index + 1])
    ap = 0.0
    for step in range(101):
        level = step / 100
        precision = 0.0
        for recall, value in zip(recalls, precisions, strict=False):
            if recall >= level:
                precision = value
                break
        ap += precision
    return ap / 101


def _limit_detections(predictions: list[Box]) -> list[Box]:
    grouped: dict[int, list[Box]] = defaultdict(list)
    for box in predictions:
        grouped[box.image_id].append(box)
    limited: list[Box] = []
    for boxes in grouped.values():
        boxes.sort(key=lambda box: (-box.score, box.id))
        limited.extend(boxes[:MAX_DETECTIONS_PER_IMAGE])
    return limited


def _subsample_points(points: list[PRPoint], limit: int) -> list[PRPoint]:
    if len(points) <= limit:
        return points
    chosen: list[PRPoint] = []
    seen: set[int] = set()
    last = len(points) - 1
    for step in range(limit):
        index = round(step * last / (limit - 1))
        if index in seen:
            continue
        seen.add(index)
        chosen.append(points[index])
    return chosen


def _take_percentile(
    stats: list[SliceStats], *, metric: str, percentile: float, worst: bool
) -> list[SliceStats]:
    if not stats or percentile <= 0:
        return []
    ordered = _order_stats(stats, metric=metric, worst=worst)
    count = max(1, math.ceil(percentile / 100 * len(ordered)))
    count = min(count, len(ordered))
    cutoff = _metric_value(ordered[count - 1], metric)
    selected: list[SliceStats] = []
    for item in ordered:
        if len(selected) < count or _metric_value(item, metric) == cutoff:
            selected.append(item)
            continue
        break
    return selected


def _order_stats(stats: list[SliceStats], *, metric: str, worst: bool) -> list[SliceStats]:
    ordered = sorted(stats, key=lambda item: _badness(item, metric))
    if worst:
        return ordered
    return list(reversed(ordered))


def _badness(stats: SliceStats, metric: str) -> tuple[float, int, float, int]:
    value = _metric_value(stats, metric)
    if metric in {"miss_rate", "fp_count", "mistakenness"}:
        value = -value
    return (value, -stats.fn_count, stats.mean_iou, stats.image_id)


def _metric_value(stats: SliceStats, metric: str) -> float:
    if metric == "mean_iou":
        return stats.mean_iou
    if metric == "fp_count":
        return float(stats.fp_count)
    if metric == "f1":
        return stats.f1
    if metric == "mistakenness":
        return stats.mistakenness
    return stats.miss_rate


def _gt_disagrees(active: SliceStats, other: SliceStats | None) -> bool:
    other_matched = set(other.matched_gt_ids) if other is not None else set()
    active_matched = set(active.matched_gt_ids)
    for gt_id in active.sliced_gt_ids:
        if (gt_id in active_matched) != (gt_id in other_matched):
            return True
    return False


def _include_false_alarm(stats: SliceStats, other: SliceStats | None, compare: bool) -> bool:
    if not compare:
        return stats.has_false_alarm
    other_alarm = other.has_false_alarm if other is not None else False
    return stats.has_false_alarm != other_alarm


def _empty_stats(image_id: int) -> SliceStats:
    return SliceStats(
        image_id=image_id,
        gt_count=0,
        tp_count=0,
        fn_count=0,
        fp_count=0,
        matched_gt_ids=(),
        sliced_gt_ids=(),
        miss_rate=0.0,
        mean_iou=0.0,
        f1=0.0,
        has_sliced_gt=False,
        has_false_alarm=False,
    )


def _take_even_shares(
    grouped: dict[str, list[FailureTarget]], max_crops: int
) -> list[FailureTarget]:
    if max_crops <= 0:
        return []
    present = [outcome for outcome in _CROP_OUTCOME_ORDER if grouped.get(outcome)]
    present.extend(outcome for outcome in grouped if outcome not in present and grouped[outcome])
    if not present:
        return []
    base, extra = divmod(max_crops, len(present))
    chosen: list[FailureTarget] = []
    leftovers: list[list[FailureTarget]] = []
    for index, outcome in enumerate(present):
        quota = base + (1 if index < extra else 0)
        items = grouped[outcome]
        chosen.extend(items[:quota])
        leftovers.append(items[quota:])
    remaining = max_crops - len(chosen)
    while remaining > 0:
        progressed = False
        for pile in leftovers:
            if pile and remaining > 0:
                chosen.append(pile.pop(0))
                remaining -= 1
                progressed = True
        if not progressed:
            break
    return chosen


def _class_selected(class_name: str, classes: set[str]) -> bool:
    return not classes or class_name in classes


def gt_mistake_score(
    gt: GtEval, preds: list[PredEval], *, iou_threshold: float, score_threshold: float
) -> float:
    if gt.outcome == "ignored":
        return 0.0
    best = 0.0
    for pred in preds:
        if pred.score < score_threshold or pred.class_name == gt.class_name:
            continue
        if box_iou(pred.bbox, gt.bbox) >= iou_threshold:
            best = max(best, pred.score)
    return best


def images_for_confusion(
    matches: dict[int, ImageEval],
    *,
    gt_class: str,
    pred_class: str,
    score_threshold: float,
    classes: set[str] | None,
    size: SizeWindow | None,
) -> set[int]:
    wanted = (gt_class, pred_class)
    return {
        image_id
        for image_id, image in matches.items()
        if wanted in _confusion_pairs(image, score_threshold, size, classes)
    }


def _within_side(
    bbox: tuple[float, float, float, float], max_side: float | None, min_side: float | None = None
) -> bool:
    side = max(bbox[2], bbox[3])
    if min_side is not None and side < min_side:
        return False
    if max_side is None:
        return True
    if min_side is not None:
        return side < max_side
    return side <= max_side


def _bbox_in_size(bbox: tuple[float, float, float, float], size: SizeWindow | None) -> bool:
    if size is None:
        return True
    width, height = bbox[2], bbox[3]
    if size.min_width is not None and width < size.min_width:
        return False
    if size.max_width is not None and width > size.max_width:
        return False
    if size.min_height is not None and height < size.min_height:
        return False
    if size.max_height is not None and height > size.max_height:
        return False
    return True


def _size_index(side: float) -> int:
    for index, high in enumerate(SIZE_EDGES[1:]):
        if side < high:
            return index
    return len(SIZE_EDGES) - 2


def _rates(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    if precision + recall == 0:
        return precision, recall, 0.0
    return precision, recall, 2 * precision * recall / (precision + recall)
