from app.services.detection_eval import (
    Box,
    SizeWindow,
    class_average_precision,
    collect_failure_targets,
    match_predictions,
    operating_metrics,
    select_image_ids,
    slice_stats,
)


def _box(
    box_id: int,
    image_id: int,
    class_name: str,
    bbox: tuple[float, float, float, float],
    score: float = 1.0,
    class_id: int = 1
) -> Box:
    return Box(
        id=box_id,
        image_id=image_id,
        class_id=class_id,
        class_name=class_name,
        bbox=bbox,
        score=score
    )


def test_true_positive_false_negative_and_background() -> None:
    ground_truth = [
        _box(1, 1, "drone", (0, 0, 10, 10)),
        _box(2, 2, "drone", (0, 0, 10, 10))
    ]
    predictions = [
        _box(10, 1, "drone", (0, 0, 10, 10), score=0.9),
        _box(11, 3, "drone", (0, 0, 10, 10), score=0.8)
    ]
    matches = match_predictions(ground_truth, predictions, iou_threshold=0.5, ignored_classes=set())
    assert matches[1].preds[0].outcome == "tp"
    assert matches[2].gts[0].outcome == "fn"
    assert matches[3].preds[0].outcome == "background"
    metrics = operating_metrics(matches, score_threshold=0.3, iou_threshold=0.5)
    assert metrics.tp == 1
    assert metrics.fn == 1
    assert metrics.fp == 1
    assert metrics.precision == 0.5
    assert metrics.recall == 0.5


def test_class_swap_and_duplicate() -> None:
    ground_truth = [_box(1, 1, "cat", (0, 0, 10, 10), class_id=1)]
    predictions = [
        _box(10, 1, "dog", (0, 0, 10, 10), score=0.95, class_id=2),
        _box(11, 2, "cat", (0, 0, 10, 10), score=0.9, class_id=1),
        _box(12, 2, "cat", (0, 0, 10, 10), score=0.4, class_id=1)
    ]
    ground_truth.append(_box(2, 2, "cat", (0, 0, 10, 10)))
    matches = match_predictions(ground_truth, predictions, iou_threshold=0.5, ignored_classes=set())
    assert matches[1].preds[0].outcome == "class_confusion"
    assert matches[1].gts[0].outcome == "fn"
    outcomes = {pred.id: pred.outcome for pred in matches[2].preds}
    assert outcomes[11] == "tp"
    assert outcomes[12] == "duplicate"


def test_ignore_region_is_not_a_false_positive() -> None:
    ground_truth = [_box(1, 1, "ignore", (0, 0, 10, 10))]
    predictions = [_box(10, 1, "drone", (0, 0, 10, 10), score=0.9)]
    matches = match_predictions(ground_truth, predictions, iou_threshold=0.5, ignored_classes={"ignore"})
    assert matches[1].preds[0].outcome == "ignored"
    assert matches[1].gts[0].outcome == "ignored"
    metrics = operating_metrics(matches, score_threshold=0.3, iou_threshold=0.5)
    assert metrics.fp == 0
    assert metrics.fn == 0
    assert metrics.tp == 0


def test_worst_ten_percent_of_small_boxes() -> None:
    ground_truth = []
    predictions = []
    for image_id in range(1, 11):
        ground_truth.append(_box(image_id, image_id, "drone", (0, 0, 10, 10)))
        if image_id < 10:
            predictions.append(_box(100 + image_id, image_id, "drone", (0, 0, 10, 10), score=0.9))
    ground_truth.append(_box(11, 11, "drone", (0, 0, 200, 200)))
    matches = match_predictions(ground_truth, predictions, iou_threshold=0.5, ignored_classes=set())
    stats = {
        image_id: slice_stats(
            image,
            image_id=image_id,
            score_threshold=0.3,
            iou_threshold=0.5,
            classes={"drone"},
            max_side=50
        )
        for image_id, image in matches.items()
    }
    selected = select_image_ids(
        list(range(1, 12)),
        stats,
        other=None,
        metric="miss_rate",
        percentile=10,
        worst=True,
        false_alarms=False,
        compare=False,
        class_or_size=True,
        bin_ids=None
    )
    assert selected == [10]


def test_two_run_disagreement() -> None:
    ground_truth = [
        _box(1, 1, "drone", (0, 0, 10, 10)),
        _box(2, 2, "drone", (0, 0, 10, 10))
    ]
    found = [_box(10, 1, "drone", (0, 0, 10, 10), score=0.9), _box(11, 2, "drone", (0, 0, 10, 10), score=0.9)]
    missed = [_box(12, 2, "drone", (0, 0, 10, 10), score=0.9)]
    active = match_predictions(ground_truth, found, iou_threshold=0.5, ignored_classes=set())
    other = match_predictions(ground_truth, missed, iou_threshold=0.5, ignored_classes=set())
    active_stats = {
        image_id: slice_stats(image, image_id=image_id, score_threshold=0.3, iou_threshold=0.5, classes=set(), max_side=None)
        for image_id, image in active.items()
    }
    other_stats = {
        image_id: slice_stats(image, image_id=image_id, score_threshold=0.3, iou_threshold=0.5, classes=set(), max_side=None)
        for image_id, image in other.items()
    }
    selected = select_image_ids(
        [1, 2],
        active_stats,
        other=other_stats,
        metric="miss_rate",
        percentile=None,
        worst=True,
        false_alarms=False,
        compare=True,
        class_or_size=False,
        bin_ids=None
    )
    assert selected == [1]


def test_slice_without_percentile_keeps_gallery_order() -> None:
    ground_truth = [
        _box(1, 1, "drone", (0, 0, 10, 10)),
        _box(2, 2, "drone", (0, 0, 10, 10))
    ]
    predictions = [_box(10, 2, "drone", (0, 0, 10, 10), score=0.9)]
    matches = match_predictions(ground_truth, predictions, iou_threshold=0.5, ignored_classes=set())
    stats = {
        image_id: slice_stats(
            image,
            image_id=image_id,
            score_threshold=0.3,
            iou_threshold=0.5,
            classes={"drone"},
            max_side=None
        )
        for image_id, image in matches.items()
    }
    selected = select_image_ids(
        [2, 1],
        stats,
        other=None,
        metric="miss_rate",
        percentile=None,
        worst=True,
        false_alarms=False,
        compare=False,
        class_or_size=True,
        bin_ids=None
    )
    assert selected == [2, 1]


def test_precision_recall_point_at_known_threshold() -> None:
    ground_truth = [_box(1, 1, "drone", (0, 0, 10, 10))]
    predictions = [
        _box(10, 1, "drone", (0, 0, 10, 10), score=0.9),
        _box(11, 1, "drone", (100, 100, 10, 10), score=0.4)
    ]
    matches = match_predictions(ground_truth, predictions, iou_threshold=0.5, ignored_classes=set())
    metrics = operating_metrics(matches, score_threshold=0.3, iou_threshold=0.5)
    by_score = {round(point.score, 1): point for point in metrics.pr_curve}
    assert by_score[0.9].precision == 1
    assert by_score[0.9].recall == 1
    assert by_score[0.4].precision == 0.5
    assert by_score[0.4].recall == 1
    ap = class_average_precision(ground_truth, predictions, ignored_classes=set())
    assert ap["drone"][0] == 1


def test_calibration_bin_precision() -> None:
    ground_truth = [_box(1, 1, "drone", (0, 0, 10, 10))]
    predictions = [
        _box(10, 1, "drone", (0, 0, 10, 10), score=0.95),
        _box(11, 2, "drone", (0, 0, 10, 10), score=0.05)
    ]
    matches = match_predictions(ground_truth, predictions, iou_threshold=0.5, ignored_classes=set())
    metrics = operating_metrics(matches, score_threshold=0.0, iou_threshold=0.5)
    assert metrics.calibration[14].precision == 1
    assert metrics.calibration[14].count == 1
    assert metrics.calibration[0].precision == 0
    assert metrics.calibration[0].count == 1
    assert metrics.ece is not None
    assert abs(metrics.ece - 0.05) < 1e-9


def test_failure_targets_prefer_highest_score_false_positives() -> None:
    ground_truth = [_box(1, 1, "drone", (0, 0, 40, 40))]
    predictions = [
        _box(10, 1, "drone", (100, 100, 10, 10), score=0.2),
        _box(11, 2, "drone", (0, 0, 8, 8), score=0.99)
    ]
    matches = match_predictions(ground_truth, predictions, iou_threshold=0.5, ignored_classes=set())
    targets = collect_failure_targets(
        matches,
        [1, 2],
        score_threshold=0.3,
        iou_threshold=0.5,
        classes={"drone"},
        max_side=50,
        outcomes={"background", "fn"},
        max_crops=1
    )
    assert len(targets) == 1
    assert targets[0].image_id == 2
    assert targets[0].outcome == "background"


def test_crop_targets_split_the_cap_across_outcomes() -> None:
    ground_truth = [
        _box(1, 1, "drone", (0, 0, 30, 30)),
        _box(2, 2, "drone", (0, 0, 20, 20)),
        _box(3, 3, "drone", (0, 0, 10, 10))
    ]
    predictions = [
        _box(10, 4, "drone", (0, 0, 10, 10), score=0.95),
        _box(11, 5, "drone", (0, 0, 10, 10), score=0.8),
        _box(12, 6, "drone", (0, 0, 10, 10), score=0.4)
    ]
    matches = match_predictions(ground_truth, predictions, iou_threshold=0.5, ignored_classes=set())
    targets = collect_failure_targets(
        matches,
        [1, 2, 3, 4, 5, 6],
        score_threshold=0.3,
        iou_threshold=0.5,
        classes=set(),
        max_side=None,
        outcomes={"background", "fn"},
        max_crops=4
    )
    assert [target.outcome for target in targets].count("background") == 2
    assert [target.outcome for target in targets].count("fn") == 2
    background_scores = [target.score for target in targets if target.outcome == "background"]
    assert background_scores == [0.95, 0.8]


def test_crop_targets_include_true_positives() -> None:
    ground_truth = [
        _box(1, 1, "drone", (0, 0, 10, 10)),
        _box(2, 2, "drone", (0, 0, 40, 40))
    ]
    predictions = [_box(10, 1, "drone", (0, 0, 10, 10), score=0.91)]
    matches = match_predictions(ground_truth, predictions, iou_threshold=0.5, ignored_classes=set())
    targets = collect_failure_targets(
        matches,
        [1, 2],
        score_threshold=0.3,
        iou_threshold=0.5,
        classes=set(),
        max_side=None,
        outcomes={"tp", "fn"},
        max_crops=2
    )
    by_outcome = {target.outcome: target for target in targets}
    assert set(by_outcome) == {"tp", "fn"}
    assert by_outcome["tp"].image_id == 1
    assert by_outcome["tp"].score == 0.91
    assert by_outcome["fn"].image_id == 2


def test_operating_metrics_follow_width_and_height() -> None:
    ground_truth = [
        _box(1, 1, "drone", (0, 0, 10, 12)),
        _box(2, 2, "drone", (0, 0, 80, 90))
    ]
    predictions = [
        _box(10, 1, "drone", (0, 0, 10, 12), score=0.9),
        _box(11, 2, "drone", (200, 200, 80, 90), score=0.8)
    ]
    matches = match_predictions(ground_truth, predictions, iou_threshold=0.5, ignored_classes=set())
    small = SizeWindow(max_width=40, max_height=40)
    metrics = operating_metrics(matches, score_threshold=0.3, iou_threshold=0.5, size=small)
    assert metrics.tp == 1
    assert metrics.fp == 0
    assert metrics.fn == 0
    assert metrics.precision == 1
    assert metrics.recall == 1
    assert metrics.size_bins[1].gt_count == 1
    assert metrics.size_bins[1].matched == 1
    large = SizeWindow(min_width=40, min_height=40)
    large_metrics = operating_metrics(matches, score_threshold=0.3, iou_threshold=0.5, size=large)
    assert large_metrics.tp == 0
    assert large_metrics.fp == 1
    assert large_metrics.fn == 1
    assert large_metrics.confusion[0].count == 1


def test_selected_classes_combine_with_score_and_size() -> None:
    ground_truth = [
        _box(1, 1, "drone", (0, 0, 12, 12)),
        _box(2, 1, "bird", (30, 30, 12, 12), class_id=2),
        _box(3, 1, "car", (60, 60, 80, 80), class_id=3)
    ]
    predictions = [
        _box(10, 1, "drone", (0, 0, 12, 12), score=0.9),
        _box(11, 1, "bird", (30, 30, 12, 12), score=0.2, class_id=2),
        _box(12, 1, "car", (60, 60, 80, 80), score=0.95, class_id=3),
        _box(13, 1, "drone", (200, 200, 10, 10), score=0.8)
    ]
    matches = match_predictions(ground_truth, predictions, iou_threshold=0.5, ignored_classes=set())
    metrics = operating_metrics(
        matches,
        score_threshold=0.3,
        iou_threshold=0.5,
        classes={"drone", "bird"},
        size=SizeWindow(max_width=40, max_height=40)
    )
    assert metrics.tp == 1
    assert metrics.fp == 1
    assert metrics.fn == 1
    assert {row.class_name for row in metrics.per_class} == {"drone", "bird"}
    assert metrics.precision == 0.5
    assert metrics.recall == 0.5
