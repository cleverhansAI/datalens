from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class StorageOptions(BaseModel):
    protocol: str = "file"
    image_root: str | None = None
    options: dict[str, Any] = Field(default_factory=dict)


class DatasetCreateRequest(BaseModel):
    name: str
    coco_json_path: str
    storage: StorageOptions = Field(default_factory=StorageOptions)


class Dataset(BaseModel):
    id: str
    name: str
    source_uri: str
    created_at: datetime
    image_count: int = 0
    annotation_count: int = 0


class ImageRecord(BaseModel):
    id: int
    file_path: str
    directory_name: str
    width: int
    height: int
    aspect_ratio: float
    avg_hue: float | None = None
    phash: str | None = None
    blur: float | None = None
    brightness: float | None = None
    tags: list[str] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)


class AnnotationRecord(BaseModel):
    id: int
    image_id: int
    class_id: int
    class_name: str
    bbox_xywh: tuple[float, float, float, float]
    area: float
    aspect_ratio: float
    tags: list[str] = Field(default_factory=list)
    polygon: list[list[float]] | None = None


class FilterClause(BaseModel):
    field: str
    operator: Literal["eq", "neq", "in", "gte", "lte", "contains"]
    value: Any


class SimilarityAnchor(BaseModel):
    run_id: str
    entity_id: int
    limit: int = 50


class ViewSpec(BaseModel):
    filters: list[FilterClause] = Field(default_factory=list)
    group_by: str | None = None
    sort_by: str | None = None
    sort_desc: bool = False
    page: int = 1
    page_size: int = 50
    unit: Literal["image", "object"] = "image"
    similarity: SimilarityAnchor | None = None


class PredictionFilter(BaseModel):
    active_run_id: str
    visible_run_ids: list[str] = Field(default_factory=list)
    score_threshold: float = 0.3
    iou_threshold: float = 0.5
    ignored_classes: list[str] = Field(default_factory=lambda: ["ignore", "delete_label"])
    classes: list[str] = Field(default_factory=list)
    max_side: float | None = None
    min_width: float | None = None
    max_width: float | None = None
    min_height: float | None = None
    max_height: float | None = None
    metric: Literal["miss_rate", "mean_iou", "fp_count", "f1", "mistakenness"] = "miss_rate"
    percentile: float | None = None
    worst: bool = True
    false_alarms: bool = False
    compare_run_id: str | None = None
    score_bin: int | None = None
    confusion_gt: str | None = None
    confusion_pred: str | None = None
    min_side: float | None = None


class ViewQueryRequest(BaseModel):
    spec: ViewSpec | None = None
    saved_view_id: str | None = None
    prediction_filter: PredictionFilter | None = None


class GroupCount(BaseModel):
    key: str
    count: int
    kind: Literal["directory", "class", "image_size"] = "directory"


class ObjectCountBin(BaseModel):
    label: str
    min_count: int
    max_count: int
    image_count: int


class BoxCenterHeatmap(BaseModel):
    columns: int = 20
    rows: int = 12
    counts: list[int] = Field(default_factory=list)


class PredictionBoxRecord(BaseModel):
    id: int
    run_id: str
    run_name: str
    image_id: int
    class_id: int
    class_name: str
    bbox_xywh: tuple[float, float, float, float]
    score: float
    outcome: str
    iou: float
    matched_gt_id: int | None = None


class GtMatchRecord(BaseModel):
    annotation_id: int
    image_id: int
    outcome: str
    iou: float
    matched_prediction_id: int | None = None
    mistake_score: float = 0.0


class ViewResult(BaseModel):
    total: int
    unit: Literal["image", "object"] = "image"
    total_annotations: int = 0
    class_distribution: dict[str, int] = Field(default_factory=dict)
    size_buckets_per_class: dict[str, dict[str, int]] = Field(default_factory=dict)
    objects_per_image: list[ObjectCountBin] = Field(default_factory=list)
    objects_per_image_mean: float = 0
    objects_per_image_median: float = 0
    box_centers: BoxCenterHeatmap = Field(default_factory=BoxCenterHeatmap)
    groups: list[GroupCount] = Field(default_factory=list)
    avg_width: float = 0
    avg_height: float = 0
    avg_aspect_ratio: float = 0
    images: list[ImageRecord] = Field(default_factory=list)
    annotations: list[AnnotationRecord] = Field(default_factory=list)
    predictions: list[PredictionBoxRecord] = Field(default_factory=list)
    gt_matches: list[GtMatchRecord] = Field(default_factory=list)


class SavedView(BaseModel):
    id: str
    dataset_id: str
    name: str
    description: str = ""
    spec: ViewSpec = Field(default_factory=ViewSpec)
    created_at: datetime
    updated_at: datetime


class SavedViewCreateRequest(BaseModel):
    name: str
    description: str = ""
    spec: ViewSpec = Field(default_factory=ViewSpec)


class SavedViewUpdateRequest(BaseModel):
    name: str | None = None
    description: str | None = None
    spec: ViewSpec | None = None


class EmbeddingModelSpec(BaseModel):
    provider: Literal["torch", "hf", "custom"] = "hf"
    model_id: str
    mode: Literal["image", "crop", "both"] = "image"
    batch_size: int = 32


class EmbeddingRunRequest(BaseModel):
    dataset_id: str
    model: EmbeddingModelSpec
    view: ViewSpec | None = None
    saved_view_id: str | None = None
    failure_crops: FailureCropSpec | None = None


class EmbeddingRenameRequest(BaseModel):
    name: str = ""


class ExportViewRequest(BaseModel):
    view: ViewSpec | None = None
    saved_view_id: str | None = None


class RunRecord(BaseModel):
    id: str
    dataset_id: str
    saved_view_id: str | None = None
    run_type: str
    status: Literal["queued", "running", "done", "failed"] = "queued"
    config: dict[str, Any] = Field(default_factory=dict)
    view_spec: ViewSpec | None = None
    artifact_path: str | None = None
    artifact_paths: dict[str, str] = Field(default_factory=dict)
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class TaskStep(BaseModel):
    id: str
    label: str
    state: Literal["pending", "running", "done"] = "pending"
    completed: int = 0
    total: int = 0


class TaskStatus(BaseModel):
    task_id: str
    state: Literal["queued", "running", "done", "failed"] = "queued"
    progress: float = 0.0
    completed: int | None = None
    total: int | None = None
    message: str = ""
    steps: list[TaskStep] = Field(default_factory=list)
    result: dict[str, Any] | None = None


class PredictionRun(BaseModel):
    id: str
    dataset_id: str
    name: str
    source_path: str
    created_at: datetime
    detection_count: int = 0
    unknown_image_count: int = 0
    score_min: float = 0
    score_max: float = 0


class PredictionLoadRequest(BaseModel):
    path: str
    name: str | None = None


class PRPointRecord(BaseModel):
    score: float
    precision: float
    recall: float


class CalibrationBinRecord(BaseModel):
    index: int
    low: float
    high: float
    count: int
    mean_score: float | None = None
    precision: float | None = None


class ClassMetricRecord(BaseModel):
    class_name: str
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int
    ap50: float | None = None
    ap50_95: float | None = None


class SizeBinRecord(BaseModel):
    label: str
    low: float
    high: float | None = None
    gt_count: int
    matched: int
    recall: float | None = None


class ConfusionCellRecord(BaseModel):
    gt_class: str
    pred_class: str
    count: int


class RunMetricRecord(BaseModel):
    run_id: str
    run_name: str
    detection_count: int
    unknown_image_count: int
    score_min: float
    score_max: float
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int
    ap50: float | None = None
    ap50_95: float | None = None
    per_class: list[ClassMetricRecord] = Field(default_factory=list)
    pr_curve: list[PRPointRecord] = Field(default_factory=list)
    calibration: list[CalibrationBinRecord] = Field(default_factory=list)
    ece: float | None = None
    size_bins: list[SizeBinRecord] = Field(default_factory=list)
    confusion: list[ConfusionCellRecord] = Field(default_factory=list)


class PredictionSummaryRequest(BaseModel):
    run_ids: list[str] = Field(default_factory=list)
    score_threshold: float = 0.3
    iou_threshold: float = 0.5
    ignored_classes: list[str] = Field(default_factory=lambda: ["ignore", "delete_label"])
    class_name: str | None = None
    class_names: list[str] = Field(default_factory=list)
    min_width: float | None = None
    max_width: float | None = None
    min_height: float | None = None
    max_height: float | None = None
    view: ViewSpec | None = None


class PredictionSummary(BaseModel):
    runs: list[RunMetricRecord] = Field(default_factory=list)
    score_threshold: float
    iou_threshold: float
    class_name: str | None = None
    class_names: list[str] = Field(default_factory=list)
    min_width: float | None = None
    max_width: float | None = None
    min_height: float | None = None
    max_height: float | None = None
    note: str = ""


class FailureCropSpec(BaseModel):
    prediction_filter: PredictionFilter
    outcomes: list[str] = Field(default_factory=lambda: ["background", "fn"])
    max_crops: int = 2000


class PredictionSessionState(BaseModel):
    dataset_id: str
    active_run_id: str | None = None
    visible_run_ids: list[str] = Field(default_factory=list)
    score_threshold: float = 0.3
    iou_threshold: float = 0.5
    ignored_classes: list[str] = Field(default_factory=lambda: ["ignore", "delete_label"])
    classes: list[str] = Field(default_factory=list)
    max_side: float | None = None
    min_width: float | None = None
    max_width: float | None = None
    min_height: float | None = None
    max_height: float | None = None
    metric: Literal["miss_rate", "mean_iou", "fp_count", "f1", "mistakenness"] = "miss_rate"
    percentile: float | None = None
    worst: bool = True
    false_alarms: bool = False
    compare_run_id: str | None = None
    score_bin: int | None = None
    confusion_gt: str | None = None
    confusion_pred: str | None = None
    min_side: float | None = None
    show_ground_truth: bool = True
    show_predictions: bool = True
    color_by_error: bool = False
    show_scores: bool = True
    box_outcomes: list[str] = Field(default_factory=list)
    failure_outcomes: list[str] = Field(default_factory=lambda: ["background", "fn"])
    max_crops: int = 2000


class TagUpdateRequest(BaseModel):
    image_id: int
    annotation_id: int | None = None
    tag: str
    action: Literal["add", "remove"] = "add"


class SessionState(BaseModel):
    dataset_id: str | None = None
    view: ViewSpec | None = None
    predictions: PredictionSessionState | None = None
    updated_at: datetime | None = None
