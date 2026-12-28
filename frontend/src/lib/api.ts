export type Dataset = {
  id: string;
  name: string;
  source_uri?: string;
  image_count: number;
  annotation_count: number;
};

export type ViewFilter = {
  field: string;
  operator: "eq" | "neq" | "in" | "gte" | "lte" | "contains";
  value: string | number | Array<string | number>;
};

export type SimilarityAnchor = {
  run_id: string;
  entity_id: number;
  limit?: number;
};

export type ViewSpec = {
  filters: ViewFilter[];
  group_by?: string | null;
  sort_by?: string | null;
  sort_desc?: boolean;
  page: number;
  page_size: number;
  unit?: "image" | "object";
  similarity?: SimilarityAnchor | null;
};

export type ViewQueryRequest = {
  spec?: ViewSpec | null;
  saved_view_id?: string | null;
  prediction_filter?: PredictionFilter | null;
};

export type PredictionBox = {
  id: number;
  run_id: string;
  run_name: string;
  image_id: number;
  class_id: number;
  class_name: string;
  bbox_xywh: [number, number, number, number];
  score: number;
  outcome: string;
  iou: number;
  matched_gt_id?: number | null;
};

export type GtMatch = {
  annotation_id: number;
  image_id: number;
  outcome: string;
  iou: number;
  matched_prediction_id?: number | null;
  mistake_score?: number;
};

export type ObjectCountBin = {
  label: string;
  min_count: number;
  max_count: number;
  image_count: number;
};

export type ObjectCountFilter = {
  min: number;
  max: number;
};

export type AttributeSummary = {
  key: string;
  kind: "text" | "number" | "list" | "boolean";
  values?: string[];
  counts?: Record<string, number>;
  min?: number;
  max?: number;
  image_count?: number;
};

export type ViewResult = {
  total: number;
  unit?: "image" | "object";
  total_annotations: number;
  class_distribution: Record<string, number>;
  size_buckets_per_class?: Record<string, { small: number; medium: number; large: number }>;
  objects_per_image?: ObjectCountBin[];
  objects_per_image_mean?: number;
  objects_per_image_median?: number;
  box_centers?: { columns: number; rows: number; counts: number[] };
  groups: { key: string; count: number; kind?: "directory" | "class" | "image_size" }[];
  avg_width?: number;
  avg_height?: number;
  avg_aspect_ratio?: number;
  images: {
    id: number;
    file_path: string;
    directory_name: string;
    width: number;
    height: number;
    aspect_ratio: number;
    tags?: string[];
    attributes?: Record<string, string | number | Array<string | number>>;
    blur?: number | null;
    brightness?: number | null;
  }[];
  annotations: {
    id: number;
    image_id: number;
    class_id: number;
    class_name: string;
    bbox_xywh: [number, number, number, number];
    area: number;
    aspect_ratio: number;
    tags?: string[];
    polygon?: number[][] | null;
  }[];
  predictions?: PredictionBox[];
  gt_matches?: GtMatch[];
};

export type PredictionRun = {
  id: string;
  dataset_id: string;
  name: string;
  source_path: string;
  created_at: string;
  detection_count: number;
  unknown_image_count: number;
  score_min: number;
  score_max: number;
};

export type PredictionFilter = {
  active_run_id: string;
  visible_run_ids: string[];
  score_threshold: number;
  iou_threshold: number;
  ignored_classes: string[];
  classes: string[];
  max_side: number | null;
  min_width: number | null;
  max_width: number | null;
  min_height: number | null;
  max_height: number | null;
  metric: "miss_rate" | "mean_iou" | "fp_count" | "f1" | "mistakenness";
  percentile: number | null;
  worst: boolean;
  false_alarms: boolean;
  compare_run_id: string | null;
  score_bin: number | null;
  confusion_gt?: string | null;
  confusion_pred?: string | null;
  min_side?: number | null;
};

export type ClassMetric = {
  class_name: string;
  precision: number;
  recall: number;
  f1: number;
  tp: number;
  fp: number;
  fn: number;
  ap50: number | null;
  ap50_95: number | null;
};

export type RunMetrics = {
  run_id: string;
  run_name: string;
  detection_count: number;
  unknown_image_count: number;
  score_min: number;
  score_max: number;
  precision: number;
  recall: number;
  f1: number;
  tp: number;
  fp: number;
  fn: number;
  ap50: number | null;
  ap50_95: number | null;
  per_class: ClassMetric[];
  pr_curve: { score: number; precision: number; recall: number }[];
  calibration: {
    index: number;
    low: number;
    high: number;
    count: number;
    mean_score: number | null;
    precision: number | null;
  }[];
  ece: number | null;
  size_bins: {
    label: string;
    low: number;
    high: number | null;
    gt_count: number;
    matched: number;
    recall: number | null;
  }[];
  confusion: { gt_class: string; pred_class: string; count: number }[];
};

export type PredictionSummary = {
  runs: RunMetrics[];
  score_threshold: number;
  iou_threshold: number;
  class_name: string | null;
  class_names?: string[];
  min_width: number | null;
  max_width: number | null;
  min_height: number | null;
  max_height: number | null;
  note: string;
};

export type PredictionSession = {
  dataset_id: string;
  active_run_id: string | null;
  visible_run_ids: string[];
  score_threshold: number;
  iou_threshold: number;
  ignored_classes: string[];
  classes: string[];
  max_side: number | null;
  min_width?: number | null;
  max_width?: number | null;
  min_height?: number | null;
  max_height?: number | null;
  metric: PredictionFilter["metric"];
  percentile: number | null;
  worst: boolean;
  false_alarms: boolean;
  compare_run_id: string | null;
  score_bin: number | null;
  confusion_gt?: string | null;
  confusion_pred?: string | null;
  min_side?: number | null;
  show_ground_truth: boolean;
  show_predictions: boolean;
  color_by_error: boolean;
  show_scores: boolean;
  box_outcomes?: string[];
  failure_outcomes: string[];
  max_crops: number;
};

export type ObjectStats = {
  object_count: number;
  avg_area: number;
  class_distribution: Record<string, number>;
  bbox_width_min: number;
  bbox_width_max: number;
  bbox_height_min: number;
  bbox_height_max: number;
};

export type ImageStats = {
  image_count: number;
  avg_width: number;
  avg_height: number;
  avg_aspect_ratio: number;
  directory_distribution: Record<string, number>;
  tags?: string[];
  attributes?: AttributeSummary[];
  metadata?: AttributeSummary[];
  blur_min?: number | null;
  blur_max?: number | null;
  brightness_min?: number | null;
  brightness_max?: number | null;
};

export type EmbeddingPoint = {
  entity_id: number;
  image_id?: number;
  x: number;
  y: number;
  cluster_id: number;
  file_path?: string;
  class_name?: string;
  outcome?: string;
  score?: number;
  bbox?: [number, number, number, number];
};

export type EmbeddingProjection = {
  run_id: string;
  cluster_count: number;
  method?: string;
  points: EmbeddingPoint[];
};

export type SavedView = {
  id: string;
  dataset_id: string;
  name: string;
  description: string;
  spec: ViewSpec;
  created_at: string;
  updated_at: string;
};

export type SavedViewCreateRequest = {
  name: string;
  description: string;
  spec: ViewSpec;
};

export type SavedViewUpdateRequest = {
  name?: string;
  description?: string;
  spec?: ViewSpec;
};

export type RunRecord = {
  id: string;
  dataset_id: string;
  saved_view_id?: string | null;
  run_type: string;
  status: "queued" | "running" | "done" | "failed";
  config: Record<string, unknown>;
  view_spec?: ViewSpec | null;
  artifact_path?: string | null;
  artifact_paths: Record<string, string>;
  error_message?: string | null;
  created_at: string;
  updated_at: string;
};

export type SessionState = {
  dataset_id: string | null;
  view: ViewSpec | null;
  predictions?: PredictionSession | null;
  updated_at?: string | null;
};

export type BrowseEntry = {
  name: string;
  path: string;
  kind: "dir" | "file";
};

export type BrowsePlace = {
  name: string;
  path: string;
};

export type BrowseResult = {
  path: string;
  parent: string | null;
  entries: BrowseEntry[];
  home?: string;
  places?: BrowsePlace[];
};

export type TaskStep = {
  id: string;
  label: string;
  state: "pending" | "running" | "done";
  completed: number;
  total: number;
};

export type TaskStatus = {
  task_id: string;
  state: "queued" | "running" | "done" | "failed";
  progress: number;
  completed?: number | null;
  total?: number | null;
  message: string;
  steps?: TaskStep[];
  result?: Record<string, unknown> | null;
};

const API = apiBase();

function apiBase(): string {
  const configured = process.env.NEXT_PUBLIC_API_BASE;
  if (configured) {
    return configured.replace(/\/$/, "");
  }
  if (process.env.NODE_ENV === "development") {
    return "http://127.0.0.1:8000/api/v1";
  }
  return "/api/v1";
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    cache: "no-store"
  });
  if (!res.ok) {
    throw new Error(await res.text());
  }
  return res.json() as Promise<T>;
}

export const api = {
  listDatasets: () => request<Dataset[]>("/datasets"),
  deleteDataset: (datasetId: string) =>
    request<{ ok: boolean }>(`/datasets/${datasetId}`, { method: "DELETE" }),
  getSession: () => request<SessionState>("/session"),
  saveSession: (payload: SessionState) =>
    request<SessionState>("/session", { method: "PUT", body: JSON.stringify(payload) }),
  createDataset: (payload: unknown) =>
    request<Dataset>("/datasets", { method: "POST", body: JSON.stringify(payload) }),
  createDatasetAsync: (name: string, cocoJsonPath: string, imageRoot?: string | null) =>
    request<TaskStatus>("/datasets/async", {
      method: "POST",
      body: JSON.stringify({
        name,
        coco_json_path: cocoJsonPath,
        storage: { protocol: "file", image_root: imageRoot || null, options: {} }
      })
    }),
  queryView: (datasetId: string, payload: ViewQueryRequest | ViewSpec, signal?: AbortSignal) =>
    request<ViewResult>(`/views/${datasetId}/query`, { method: "POST", body: JSON.stringify(payload), signal }),
  queryViewAsync: (datasetId: string, payload: ViewQueryRequest | ViewSpec, signal?: AbortSignal) =>
    request<TaskStatus>(`/views/${datasetId}/query/async`, { method: "POST", body: JSON.stringify(payload), signal }),
  listSavedViews: (datasetId: string) => request<SavedView[]>(`/views/${datasetId}/saved`),
  createSavedView: (datasetId: string, payload: SavedViewCreateRequest) =>
    request<SavedView>(`/views/${datasetId}/saved`, { method: "POST", body: JSON.stringify(payload) }),
  getSavedView: (viewId: string) => request<SavedView>(`/views/saved/${viewId}`),
  updateSavedView: (viewId: string, payload: SavedViewUpdateRequest) =>
    request<SavedView>(`/views/saved/${viewId}`, { method: "PATCH", body: JSON.stringify(payload) }),
  deleteSavedView: (viewId: string) => request<{ ok: boolean }>(`/views/saved/${viewId}`, { method: "DELETE" }),
  imageStats: (datasetId: string) => request<ImageStats>(`/stats/${datasetId}/images`),
  objectStats: (datasetId: string) => request<ObjectStats>(`/stats/${datasetId}/objects`),
  listPredictionRuns: (datasetId: string) => request<PredictionRun[]>(`/datasets/${datasetId}/predictions`),
  loadPredictionRun: (datasetId: string, path: string, name?: string) =>
    request<PredictionRun>(`/datasets/${datasetId}/predictions`, {
      method: "POST",
      body: JSON.stringify({ path, name: name || null })
    }),
  loadPredictionRunAsync: (datasetId: string, path: string, name?: string) =>
    request<TaskStatus>(`/datasets/${datasetId}/predictions/async`, {
      method: "POST",
      body: JSON.stringify({ path, name: name || null })
    }),
  deletePredictionRun: (datasetId: string, runId: string) =>
    request<{ ok: boolean }>(`/datasets/${datasetId}/predictions/${runId}`, { method: "DELETE" }),
  predictionSummaryAsync: (
    datasetId: string,
    payload: {
      run_ids: string[];
      score_threshold: number;
      iou_threshold: number;
      ignored_classes: string[];
      class_name: string | null;
      class_names?: string[];
      min_width?: number | null;
      max_width?: number | null;
      min_height?: number | null;
      max_height?: number | null;
      view?: ViewSpec | null;
    },
    signal?: AbortSignal
  ) =>
    request<TaskStatus>(`/datasets/${datasetId}/predictions/summary/async`, {
      method: "POST",
      body: JSON.stringify(payload),
      signal
    }),
  predictionSummary: (
    datasetId: string,
    payload: {
      run_ids: string[];
      score_threshold: number;
      iou_threshold: number;
      ignored_classes: string[];
      class_name: string | null;
      class_names?: string[];
      min_width?: number | null;
      max_width?: number | null;
      min_height?: number | null;
      max_height?: number | null;
      view?: ViewSpec | null;
    },
    signal?: AbortSignal
  ) =>
    request<PredictionSummary>(`/datasets/${datasetId}/predictions/summary`, {
      method: "POST",
      body: JSON.stringify(payload),
      signal
    }),
  runEmbeddings: (payload: unknown) =>
    request<RunRecord>("/embeddings/run", {
      method: "POST",
      body: JSON.stringify(payload)
    }),
  runEmbeddingsAsync: (payload: unknown) =>
    request<TaskStatus>("/embeddings/run_async", {
      method: "POST",
      body: JSON.stringify(payload)
    }),
  listEmbeddingRuns: (datasetId: string) => request<RunRecord[]>(`/embeddings/${datasetId}/runs`),
  renameEmbeddingRun: (runId: string, name: string) =>
    request<RunRecord>(`/embeddings/${runId}`, {
      method: "PATCH",
      body: JSON.stringify({ name })
    }),
  deleteEmbeddingRun: (runId: string) => request<{ ok: boolean }>(`/embeddings/${runId}`, { method: "DELETE" }),
  taskStatus: (taskId: string) => request<TaskStatus>(`/tasks/${taskId}`),
  waitForTask: async (taskId: string, signal?: AbortSignal) => {
    while (true) {
      if (signal?.aborted) {
        throw new DOMException("Aborted", "AbortError");
      }
      const status = await request<TaskStatus>(`/tasks/${taskId}`, { signal });
      if (status.state === "done" || status.state === "failed") {
        return status;
      }
      await new Promise((resolve) => window.setTimeout(resolve, 200));
    }
  },
  projection: (runId: string, method: "pca" | "umap" = "pca") =>
    request<EmbeddingProjection>(`/embeddings/projection/${runId}?method=${method}`),
  updateTag: (datasetId: string, imageId: number, tag: string, action: "add" | "remove", annotationId?: number | null) =>
    request<{ ok: boolean }>(`/datasets/${datasetId}/tags`, {
      method: "POST",
      body: JSON.stringify({ image_id: imageId, annotation_id: annotationId ?? null, tag, action })
    }),
  deleteTag: (datasetId: string, tag: string) =>
    request<{ ok: boolean }>(`/datasets/${datasetId}/tags?tag=${encodeURIComponent(tag)}`, { method: "DELETE" }),
  scoreQuality: (datasetId: string) => request<TaskStatus>(`/datasets/${datasetId}/quality`, { method: "POST" }),
  duplicatesVisual: (datasetId: string) =>
    request<{ kind: string; key: string; image_ids: number[] }[]>(`/duplicates/${datasetId}/visual`),
  splitLeaks: (datasetId: string) =>
    request<{ image_ids: number[]; splits: string[]; score: number }[]>(`/duplicates/${datasetId}/splits`),
  exportCoco: (datasetId: string, payload: ViewQueryRequest | ViewSpec) =>
    request<{ path: string }>(`/exports/${datasetId}/coco`, {
      method: "POST",
      body: JSON.stringify(payload)
    }),
  browseFiles: (path?: string) => {
    const query = path ? `?path=${encodeURIComponent(path)}` : "";
    return request<BrowseResult>(`/files/browse${query}`);
  },
  imageUrl: (filePath: string, crop?: [number, number, number, number], width?: number) => {
    const params = new URLSearchParams({ path: filePath });
    if (crop) {
      params.set("crop", crop.join(","));
    }
    if (width) {
      params.set("w", String(width));
    }
    return `${API}/media/image?${params.toString()}`;
  }
};
