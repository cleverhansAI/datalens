"use client";

import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
  type RefObject
} from "react";

import { BrandMark } from "@/components/BrandMark";
import { LoadDatasetControl } from "@/features/datasets/LoadDatasetControl";
import { Board, type GalleryDensity } from "@/features/gallery/Board";
import {
  canEvaluateLocally,
  emptyCatalog,
  optimisticViewFromCatalog,
  rememberView,
  viewCacheKey
} from "@/features/gallery/viewCatalog";
import { StatsPanels } from "@/features/dashboards/StatsPanels";
import { EmbeddingMap } from "@/features/embeddings/EmbeddingMap";
import { MetricProgress } from "@/features/predictions/MetricProgress";
import { PredictionCharts } from "@/features/predictions/PredictionCharts";
import {
  defaultPredictionSettings,
  PREDICTION_RUN_COLORS,
  PredictionPanel,
  type PredictionSettings
} from "@/features/predictions/PredictionPanel";
import {
  api,
  type Dataset,
  type EmbeddingPoint,
  type ImageStats,
  type ObjectStats,
  type PredictionFilter,
  type PredictionRun,
  type PredictionSession,
  type PredictionSummary,
  type RunRecord,
  type SavedView,
  type SimilarityAnchor,
  type TaskStatus as ApiTaskStatus,
  type ObjectCountFilter,
  type ViewFilter,
  type ViewQueryRequest,
  type ViewSpec,
  type ViewResult
} from "@/lib/api";

type RangeFilterState = {
  min: number;
  max: number;
};

const FALLBACK_BBOX_LIMIT = 1024;
const FULL_VIEW_PAGE_SIZE = 100000;
const GALLERY_PAGE_SIZE = 120;
const SIDEBAR_WIDTH_KEY = "datalens.sidebar-width";
const SIDEBAR_DEFAULT_WIDTH = 252;
const SIDEBAR_MIN_WIDTH = 180;
const SIDEBAR_MAX_WIDTH = 520;

function clampSidebarWidth(width: number): number {
  const viewportCap = typeof window === "undefined" ? SIDEBAR_MAX_WIDTH : Math.min(SIDEBAR_MAX_WIDTH, Math.round(window.innerWidth * 0.55));
  return Math.round(Math.min(Math.max(SIDEBAR_MIN_WIDTH, viewportCap), Math.max(SIDEBAR_MIN_WIDTH, width)));
}
export default function HomePage() {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [datasetId, setDatasetId] = useState<string>("");
  const [view, setView] = useState<ViewResult | null>(null);
  const [statsView, setStatsView] = useState<ViewResult | null>(null);
  const [viewOptimistic, setViewOptimistic] = useState(false);
  const [viewTask, setViewTask] = useState<ApiTaskStatus | null>(null);
  const [showViewProgress, setShowViewProgress] = useState(false);
  const catalogRef = useRef(emptyCatalog());
  const viewCacheRef = useRef(new Map<string, ViewResult>());
  const prefetchRef = useRef<{ generation: number; page: number; result: ViewResult } | null>(null);
  const [embeddingGallery, setEmbeddingGallery] = useState<ViewResult | null>(null);
  const [embeddingGalleryLoading, setEmbeddingGalleryLoading] = useState(false);
  const [loadingMore, setLoadingMore] = useState(false);
  const galleryPageRef = useRef(1);
  const viewGenerationRef = useRef(0);
  const metricEpochRef = useRef(0);
  const galleryAbortRef = useRef<AbortController | null>(null);
  const embeddingGalleryPageRef = useRef(0);
  const embeddingGalleryRequestRef = useRef(0);
  const embeddingGalleryAbortRef = useRef<AbortController | null>(null);
  const [viewReloadTick, setViewReloadTick] = useState(0);
  const embeddingFocusIdsRef = useRef<number[] | null>(null);
  const [imageStats, setImageStats] = useState<ImageStats | null>(null);
  const [objectStats, setObjectStats] = useState<ObjectStats | null>(null);
  const [projection, setProjection] = useState<EmbeddingPoint[]>([]);
  const [embeddingRuns, setEmbeddingRuns] = useState<RunRecord[]>([]);
  const [activeEmbeddingRunId, setActiveEmbeddingRunId] = useState<string | null>(null);
  const [embeddingLoadingRunId, setEmbeddingLoadingRunId] = useState<string | null>(null);
  const [embeddingSelection, setEmbeddingSelection] = useState<number[]>([]);
  const [savedViews, setSavedViews] = useState<SavedView[]>([]);
  const [savedViewsLoading, setSavedViewsLoading] = useState<boolean>(false);
  const [selectedSavedViewId, setSelectedSavedViewId] = useState<string>("");
  const [directoryFilter, setDirectoryFilter] = useState<string[]>([]);
  const [classFilter, setClassFilter] = useState<string[]>([]);
  const [tagFilter, setTagFilter] = useState<string[]>([]);
  const [attributeFilters, setAttributeFilters] = useState<ViewFilter[]>([]);
  const [imageIdFilter, setImageIdFilter] = useState<number[] | null>(null);
  const [qualityFilters, setQualityFilters] = useState<ViewFilter[]>([]);
  const [galleryUnit, setGalleryUnit] = useState<"image" | "object">("image");
  const [similarity, setSimilarity] = useState<SimilarityAnchor | null>(null);
  const [projectionMethod, setProjectionMethod] = useState<"pca" | "umap">("pca");
  const [objectCountFilter, setObjectCountFilter] = useState<ObjectCountFilter | null>(null);
  const [density, setDensity] = useState<GalleryDensity>("comfortable");
  const workspaceRef = useRef<HTMLDivElement>(null);
  const [sidebarWidth, setSidebarWidth] = useState(SIDEBAR_DEFAULT_WIDTH);
  const [bboxWidthRange, setBboxWidthRange] = useState<RangeFilterState>({ min: 0, max: FALLBACK_BBOX_LIMIT });
  const [bboxHeightRange, setBboxHeightRange] = useState<RangeFilterState>({ min: 0, max: FALLBACK_BBOX_LIMIT });
  const [datasetPanelCollapsed, setDatasetPanelCollapsed] = useState<boolean>(true);
  const [viewCollapsed, setViewCollapsed] = useState<boolean>(true);
  const [filtersCollapsed, setFiltersCollapsed] = useState<boolean>(true);
  const [predictionsCollapsed, setPredictionsCollapsed] = useState<boolean>(true);
  const [boundPredictionDataset, setBoundPredictionDataset] = useState<string | null>(null);
  const [predictionRuns, setPredictionRuns] = useState<PredictionRun[]>([]);
  const [predictionSettings, setPredictionSettings] = useState<PredictionSettings>(defaultPredictionSettings);
  const [predictionSummary, setPredictionSummary] = useState<PredictionSummary | null>(null);
  const [metricTask, setMetricTask] = useState<ApiTaskStatus | null>(null);
  const [predictionPath, setPredictionPath] = useState("");
  const [predictionName, setPredictionName] = useState("");
  const [predictionBusy, setPredictionBusy] = useState(false);
  const [predictionTask, setPredictionTask] = useState<ApiTaskStatus | null>(null);
  const [embeddingsCollapsed, setEmbeddingsCollapsed] = useState<boolean>(true);
  const [directoryFilterCollapsed, setDirectoryFilterCollapsed] = useState<boolean>(true);
  const [classFilterCollapsed, setClassFilterCollapsed] = useState<boolean>(true);
  const [bboxFiltersCollapsed, setBboxFiltersCollapsed] = useState<boolean>(true);
  const [tagsFilterCollapsed, setTagsFilterCollapsed] = useState<boolean>(true);
  const [loading, setLoading] = useState<boolean>(false);
  const [datasetsLoading, setDatasetsLoading] = useState<boolean>(false);
  const [message, setMessage] = useState<string>("");
  const [embeddingTaskId, setEmbeddingTaskId] = useState<string | null>(null);
  const [embeddingTaskStatus, setEmbeddingTaskStatus] = useState<ApiTaskStatus | null>(null);
  const [embeddingJob, setEmbeddingJob] = useState<"view" | "crops" | null>(null);
  const [sessionLoaded, setSessionLoaded] = useState(false);
  const [sessionReady, setSessionReady] = useState(false);
  const pendingDatasetIdRef = useRef("");
  const pendingViewRef = useRef<{ datasetId: string; spec: ViewSpec } | null>(null);
  const pendingPredictionsRef = useRef<PredictionSession | null>(null);
  const seenPredictionRunIds = useRef<Set<string>>(new Set());
  const predictionRunsReady = useRef(false);
  const seenEmbeddingRunIds = useRef<Set<string>>(new Set());
  const embeddingRunsReady = useRef(false);
  const projectionCacheRef = useRef<Map<string, EmbeddingPoint[]>>(new Map());
  const embeddingRequestRef = useRef(0);
  const embeddingListRequestRef = useRef(0);
  const datasetTokenRef = useRef(0);
  const followLatestEmbeddingRef = useRef(false);
  const activeEmbeddingRunIdRef = useRef<string | null>(null);
  const embeddingTaskIdRef = useRef<string | null>(null);
  const projectionMethodRef = useRef(projectionMethod);
  const lastSessionWriteRef = useRef(0);
  const viewRevisionRef = useRef(0);
  const savedViewRevisionRef = useRef(0);
  projectionMethodRef.current = projectionMethod;
  activeEmbeddingRunIdRef.current = activeEmbeddingRunId;
  embeddingTaskIdRef.current = embeddingTaskId;

  const refreshDatasets = useCallback(async () => {
    setDatasetsLoading(true);
    try {
      const nextDatasets = await api.listDatasets();
      setDatasets(nextDatasets);
    } catch (e) {
      setMessage(String(e));
    } finally {
      setDatasetsLoading(false);
    }
  }, []);

  const refreshSavedViews = useCallback(async (activeDatasetId: string) => {
    if (!activeDatasetId) {
      setSavedViews([]);
      return;
    }
    setSavedViewsLoading(true);
    try {
      setSavedViews(await api.listSavedViews(activeDatasetId));
    } catch (e) {
      setMessage(String(e));
    } finally {
      setSavedViewsLoading(false);
    }
  }, []);

  useEffect(() => {
    const stored = window.localStorage.getItem(SIDEBAR_WIDTH_KEY);
    if (!stored) {
      return;
    }
    const parsed = Number(stored);
    if (Number.isFinite(parsed)) {
      setSidebarWidth(clampSidebarWidth(parsed));
    }
  }, []);

  useEffect(() => {
    workspaceRef.current?.style.setProperty("--sidebar-width", `${sidebarWidth}px`);
  }, [sidebarWidth]);

  const updateSidebarWidth = useCallback((width: number) => {
    const next = clampSidebarWidth(width);
    setSidebarWidth(next);
    window.localStorage.setItem(SIDEBAR_WIDTH_KEY, String(next));
  }, []);

  useEffect(() => {
    void refreshDatasets();
    const timer = window.setInterval(() => {
      void refreshDatasets();
    }, 5000);
    return () => window.clearInterval(timer);
  }, [refreshDatasets]);

  useEffect(() => {
    let cancelled = false;
    void api
      .getSession()
      .then((session) => {
        if (cancelled) {
          return;
        }
        if (session.dataset_id) {
          pendingDatasetIdRef.current = session.dataset_id;
        }
        if (session.dataset_id && session.view) {
          pendingViewRef.current = { datasetId: session.dataset_id, spec: session.view };
        }
        if (session.predictions && session.predictions.dataset_id === session.dataset_id) {
          pendingPredictionsRef.current = session.predictions;
        }
        if (session.updated_at) {
          lastSessionWriteRef.current = sessionMillis(session.updated_at);
        }
      })
      .catch(() => undefined)
      .finally(() => {
        if (!cancelled) {
          setSessionLoaded(true);
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!sessionLoaded || datasetId || datasets.length === 0) {
      return;
    }
    const preferred = pendingDatasetIdRef.current;
    const match = datasets.some((dataset) => dataset.id === preferred);
    setDatasetId(match ? preferred : datasets[0].id);
  }, [datasetId, datasets, sessionLoaded]);

  useEffect(() => {
    setDirectoryFilter([]);
    setClassFilter([]);
    setObjectCountFilter(null);
    setTagFilter([]);
    setAttributeFilters([]);
    setQualityFilters([]);
    setImageIdFilter(null);
    setSimilarity(null);
    setGalleryUnit("image");
    setBboxWidthRange({ min: 0, max: FALLBACK_BBOX_LIMIT });
    setBboxHeightRange({ min: 0, max: FALLBACK_BBOX_LIMIT });
    setView(null);
    setStatsView(null);
    setViewOptimistic(false);
    setViewTask(null);
    catalogRef.current = emptyCatalog();
    viewCacheRef.current = new Map();
    prefetchRef.current = null;
    setImageStats(null);
    setObjectStats(null);
    setSavedViews([]);
    setSelectedSavedViewId("");
    setProjection([]);
    setEmbeddingRuns([]);
    setActiveEmbeddingRunId(null);
    setEmbeddingLoadingRunId(null);
    setEmbeddingSelection([]);
    datasetTokenRef.current += 1;
    projectionCacheRef.current.clear();
    followLatestEmbeddingRef.current = false;
    activeEmbeddingRunIdRef.current = null;
    embeddingTaskIdRef.current = null;
    setEmbeddingTaskId(null);
    setEmbeddingTaskStatus(null);
    setEmbeddingJob(null);
    seenEmbeddingRunIds.current = new Set();
    embeddingRunsReady.current = false;
    setEmbeddingsCollapsed(true);
    setPredictionRuns([]);
    seenPredictionRunIds.current = new Set();
    predictionRunsReady.current = false;
    setPredictionSummary(null);
    setPredictionPath("");
    setPredictionName("");
    setMessage("");
  }, [datasetId]);

  if (datasetId !== boundPredictionDataset) {
    const savedPredictions = pendingPredictionsRef.current;
    if (savedPredictions && savedPredictions.dataset_id === datasetId) {
      setPredictionSettings(settingsFromSession(savedPredictions));
      setPredictionsCollapsed(!(savedPredictions.active_run_id || savedPredictions.visible_run_ids.length > 0));
    } else if (datasetId) {
      setPredictionSettings(defaultPredictionSettings());
      setPredictionsCollapsed(true);
      if (savedPredictions) {
        pendingPredictionsRef.current = null;
      }
    }
    setBoundPredictionDataset(datasetId);
  }

  const activeDataset = useMemo(() => datasets.find((d) => d.id === datasetId), [datasets, datasetId]);
  const activeSavedView = useMemo(
    () => savedViews.find((savedView) => savedView.id === selectedSavedViewId) ?? null,
    [savedViews, selectedSavedViewId]
  );
  const bboxWidthLimit = useMemo(
    () => Math.max(1, Math.ceil(objectStats?.bbox_width_max ?? 0) || FALLBACK_BBOX_LIMIT),
    [objectStats]
  );
  const bboxHeightLimit = useMemo(
    () => Math.max(1, Math.ceil(objectStats?.bbox_height_max ?? 0) || FALLBACK_BBOX_LIMIT),
    [objectStats]
  );
  const directoryOptions = useMemo(
    () => Object.entries(imageStats?.directory_distribution ?? {}).sort(([left], [right]) => left.localeCompare(right)),
    [imageStats]
  );
  const directoryFilterSummary = useMemo(() => formatDirectoryFilterSummary(directoryFilter), [directoryFilter]);
  const classOptions = useMemo(
    () =>
      Object.entries(objectStats?.class_distribution ?? {}).sort(
        ([leftClass, leftCount], [rightClass, rightCount]) => rightCount - leftCount || leftClass.localeCompare(rightClass)
      ),
    [objectStats]
  );
  const classFilterSummary = useMemo(() => formatClassFilterSummary(classFilter), [classFilter]);
  const bboxFilterSummary = useMemo(
    () => formatBboxFilterSummary(bboxWidthRange, bboxWidthLimit, bboxHeightRange, bboxHeightLimit),
    [bboxHeightLimit, bboxHeightRange, bboxWidthLimit, bboxWidthRange]
  );
  const currentViewSpec = useMemo<ViewSpec>(
    () => ({
      filters: buildCurrentFilters(
        directoryFilter,
        classFilter,
        objectCountFilter,
        bboxWidthRange,
        bboxWidthLimit,
        bboxHeightRange,
        bboxHeightLimit,
        tagFilter,
        attributeFilters,
        imageIdFilter
      ).concat(qualityFilters),
      group_by: null,
      sort_by: null,
      sort_desc: false,
      page: 1,
      page_size: FULL_VIEW_PAGE_SIZE,
      unit: galleryUnit,
      similarity
    }),
    [
      attributeFilters,
      bboxHeightLimit,
      bboxHeightRange,
      bboxWidthLimit,
      bboxWidthRange,
      classFilter,
      directoryFilter,
      galleryUnit,
      imageIdFilter,
      objectCountFilter,
      qualityFilters,
      similarity,
      tagFilter
    ]
  );
  const predictionFilter = useMemo(
    () => buildPredictionFilter(predictionSettings, predictionRuns),
    [
      predictionRuns,
      predictionSettings.activeRunId,
      predictionSettings.visibleRunIds,
      predictionSettings.scoreThreshold,
      predictionSettings.iouThreshold,
      predictionSettings.ignoredText,
      predictionSettings.classes,
      predictionSettings.minWidth,
      predictionSettings.maxWidth,
      predictionSettings.minHeight,
      predictionSettings.maxHeight,
      predictionSettings.metric,
      predictionSettings.rankEnabled,
      predictionSettings.percentile,
      predictionSettings.worst,
      predictionSettings.falseAlarms,
      predictionSettings.compareRunId,
      predictionSettings.scoreBin,
      predictionSettings.confusionGt,
      predictionSettings.confusionPred,
      predictionSettings.minSide,
      predictionSettings.maxSide
    ]
  );
  const predictionColors = useMemo(() => {
    const colors: Record<string, string> = {};
    predictionRuns.forEach((run, index) => {
      colors[run.id] = PREDICTION_RUN_COLORS[index % PREDICTION_RUN_COLORS.length];
    });
    return colors;
  }, [predictionRuns]);
  const predictionClassNames = useMemo(() => {
    const names = new Set<string>(Object.keys(objectStats?.class_distribution ?? {}));
    for (const run of predictionSummary?.runs ?? []) {
      for (const row of run.per_class) {
        names.add(row.class_name);
      }
    }
    return Array.from(names).sort((left, right) => left.localeCompare(right));
  }, [objectStats, predictionSummary]);
  const isViewUpdating = loading;
  const hasSimilarity = similarity != null;
  const hasActiveViewFilters = currentViewSpec.filters.length > 0 || hasSimilarity;
  const currentViewTitle = activeSavedView?.name ?? (hasSimilarity ? "Similar images" : hasActiveViewFilters ? "Filtered Dataset View" : "Full Dataset View");
  const currentViewSummary = useMemo(() => {
    const parts: string[] = [];
    if (activeSavedView) {
      parts.push(`Saved view: ${activeSavedView.name}`);
    }
    if (directoryFilter.length > 0) {
      parts.push(`Directories: ${directoryFilterSummary}`);
    }
    if (classFilter.length > 0) {
      parts.push(`Classes: ${classFilterSummary}`);
    }
    if (objectCountFilter) {
      const countLabel = objectCountFilter.min === objectCountFilter.max
        ? `${objectCountFilter.min}`
        : `${objectCountFilter.min}-${objectCountFilter.max}`;
      parts.push(`Objects per image: ${countLabel}`);
    }
    if (!isFullRange(bboxWidthRange, bboxWidthLimit) || !isFullRange(bboxHeightRange, bboxHeightLimit)) {
      parts.push(`Boxes: ${bboxFilterSummary}`);
    }
    if (tagFilter.length > 0) {
      parts.push(`Tags: ${tagFilter.join(", ")}`);
    }
    if (imageIdFilter && imageIdFilter.length > 0) {
      parts.push(`Images: ${imageIdFilter.length.toLocaleString()} selected`);
    }
    if (similarity) {
      parts.push(`Similar images: ${similarity.limit}`);
    }
    return parts;
  }, [
    activeSavedView,
    bboxFilterSummary,
    bboxHeightLimit,
    bboxHeightRange,
    bboxWidthLimit,
    bboxWidthRange,
    classFilter.length,
    classFilterSummary,
    imageIdFilter,
    objectCountFilter,
    similarity,
    tagFilter,
    directoryFilter.length,
    directoryFilterSummary
  ]);
  const embeddingImageIds = useMemo(() => {
    if (projection.length === 0 || embeddingSelection.length === 0) {
      return null;
    }
    const source = embeddingSelection;
    const ids: number[] = [];
    const seen = new Set<number>();
    for (const id of source) {
      if (!seen.has(id)) {
        seen.add(id);
        ids.push(id);
      }
    }
    return ids;
  }, [embeddingSelection, projection]);
  const galleryEmbeddingIds = embeddingImageIds;
  const showEmbeddingGallery = galleryEmbeddingIds != null && similarity == null;
  embeddingFocusIdsRef.current = galleryEmbeddingIds;
  const embeddingGalleryFilters = useMemo(
    () => currentViewSpec.filters.filter((filter) => filter.field !== "directory"),
    [currentViewSpec]
  );
  const embeddingGalleryFiltersRef = useRef(embeddingGalleryFilters);
  embeddingGalleryFiltersRef.current = embeddingGalleryFilters;
  const isEmbeddingsRunning =
    embeddingTaskStatus?.state === "queued" || embeddingTaskStatus?.state === "running";
  const currentViewStatusLabel = isEmbeddingsRunning
    ? "Embedding job running"
    : isViewUpdating
      ? "Loading view"
      : activeDataset
        ? "Ready"
        : "Idle";
  const currentViewMetrics = useMemo(() => {
    if (!view) {
      return { avgWidth: 0, avgHeight: 0, avgAspectRatio: 0 };
    }
    if (view.avg_width !== undefined || view.avg_height !== undefined || view.avg_aspect_ratio !== undefined) {
      return {
        avgWidth: view.avg_width ?? 0,
        avgHeight: view.avg_height ?? 0,
        avgAspectRatio: view.avg_aspect_ratio ?? 0
      };
    }
    if (view.images.length === 0) {
      return { avgWidth: 0, avgHeight: 0, avgAspectRatio: 0 };
    }
    const totals = view.images.reduce(
      (accumulator, image) => ({
        width: accumulator.width + image.width,
        height: accumulator.height + image.height,
        aspectRatio: accumulator.aspectRatio + image.aspect_ratio
      }),
      { width: 0, height: 0, aspectRatio: 0 }
    );
    return {
      avgWidth: totals.width / view.images.length,
      avgHeight: totals.height / view.images.length,
      avgAspectRatio: totals.aspectRatio / view.images.length
    };
  }, [view]);

  const bboxWidthLimitRef = useRef(bboxWidthLimit);
  useEffect(() => {
    setBboxWidthRange((prev) => {
      const previousLimit = bboxWidthLimitRef.current;
      bboxWidthLimitRef.current = bboxWidthLimit;
      if (prev.min <= 0 && prev.max >= previousLimit) {
        return { min: 0, max: bboxWidthLimit };
      }
      return clampRange(prev, bboxWidthLimit);
    });
  }, [bboxWidthLimit]);

  const bboxHeightLimitRef = useRef(bboxHeightLimit);
  useEffect(() => {
    setBboxHeightRange((prev) => {
      const previousLimit = bboxHeightLimitRef.current;
      bboxHeightLimitRef.current = bboxHeightLimit;
      if (prev.min <= 0 && prev.max >= previousLimit) {
        return { min: 0, max: bboxHeightLimit };
      }
      return clampRange(prev, bboxHeightLimit);
    });
  }, [bboxHeightLimit]);

  const toggleClassFilter = useCallback((className: string) => {
    setClassFilter((current) =>
      current.includes(className) ? current.filter((value) => value !== className) : [...current, className]
    );
  }, []);

  const showSimilar = useCallback((anchorId: number) => {
    if (!activeEmbeddingRunId) {
      setMessage("Open an embedding before asking for similar images.");
      return;
    }
    const point = projection.find((item) => item.entity_id === anchorId)
      ?? projection.find((item) => (item.image_id ?? item.entity_id) === anchorId);
    setEmbeddingSelection([]);
    setSimilarity({ run_id: activeEmbeddingRunId, entity_id: point?.entity_id ?? anchorId, limit: 50 });
    setImageIdFilter(null);
    setMessage("Showing 50 similar images");
  }, [activeEmbeddingRunId, projection]);

  const changeTag = useCallback(async (imageId: number, annotationId: number | null, tag: string, action: "add" | "remove") => {
    if (!datasetId) {
      return;
    }
    try {
      await api.updateTag(datasetId, imageId, tag, action, annotationId);
      viewCacheRef.current = new Map();
      setView((current) => {
        const next = retagView(current, imageId, annotationId, tag, action);
        if (next) {
          rememberView(catalogRef.current, next);
        }
        return next;
      });
      setStatsView((current) => retagView(current, imageId, annotationId, tag, action));
      const nextStats = await api.imageStats(datasetId);
      setImageStats(nextStats);
    } catch (error) {
      setMessage(String(error));
    }
  }, [datasetId]);

  const deleteTagEverywhere = useCallback(async (tag: string) => {
    if (!datasetId) {
      return;
    }
    if (!window.confirm(`Delete the tag "${tag}" from every image and box?`)) {
      return;
    }
    try {
      await api.deleteTag(datasetId, tag);
      setTagFilter((current) => current.filter((value) => value !== tag));
      setView((current) => stripTag(current, tag));
      setEmbeddingGallery((current) => stripTag(current, tag));
      setImageStats(await api.imageStats(datasetId));
      setMessage(`Deleted tag "${tag}"`);
    } catch (error) {
      setMessage(String(error));
    }
  }, [datasetId]);

  const showIdGroup = useCallback((imageIds: number[], emptyMessage: string) => {
    const unique = Array.from(new Set(imageIds));
    if (unique.length === 0) {
      setMessage(emptyMessage);
      setImageIdFilter(null);
      return;
    }
    setImageIdFilter(unique);
    setMessage(`Showing ${unique.length} images`);
  }, []);

  const applyViewSpec = useCallback(
    (spec: ViewSpec) => {
      setDirectoryFilter(extractDirectoryFilter(spec.filters));
      setClassFilter(extractClassFilter(spec.filters));
      setObjectCountFilter(extractObjectCountFilter(spec.filters));
      setBboxWidthRange(extractRangeFromFilters(spec.filters, "bbox_width", bboxWidthLimit));
      setBboxHeightRange(extractRangeFromFilters(spec.filters, "bbox_height", bboxHeightLimit));
      setTagFilter(extractTagFilter(spec.filters));
      setAttributeFilters(spec.filters.filter((filter) => filter.field.startsWith("attr.")));
      setImageIdFilter(extractImageIdFilter(spec.filters));
      setGalleryUnit(spec.unit === "object" ? "object" : "image");
      setSimilarity(spec.similarity ?? null);
    },
    [bboxHeightLimit, bboxWidthLimit]
  );

  useEffect(() => {
    if (!sessionLoaded || !datasetId) {
      return;
    }
    const pending = pendingViewRef.current;
    if (pending && pending.datasetId === datasetId) {
      pendingViewRef.current = null;
      applyViewSpec(pending.spec);
    }
    setSessionReady(true);
  }, [applyViewSpec, datasetId, sessionLoaded]);

  useEffect(() => {
    if (!sessionReady) {
      return;
    }
    const timer = window.setInterval(() => {
      void api.getSession().then((session) => {
        const localDirty = viewRevisionRef.current !== savedViewRevisionRef.current;
        const remoteTime = sessionMillis(session.updated_at);
        if (localDirty || remoteTime <= lastSessionWriteRef.current) {
          return;
        }
        lastSessionWriteRef.current = remoteTime;
        const localDatasetId = datasetIdRef.current;
        if (session.dataset_id && session.dataset_id !== localDatasetId) {
          setDatasetId(session.dataset_id);
        }
        if (session.view && !sameView(session.view, currentViewSpecRef.current)) {
          applyViewSpec(session.view);
        }
        const localSettings = predictionSettingsRef.current;
        if (session.predictions) {
          const incoming = settingsFromSession(session.predictions);
          if (!sameSettings(incoming, localSettings)) {
            setPredictionSettings(incoming);
          }
        } else if (localSettings.activeRunId) {
          setPredictionSettings(defaultPredictionSettings());
        }
      }).catch(() => undefined);
    }, 3000);
    return () => window.clearInterval(timer);
  }, [applyViewSpec, sessionReady]);

  useEffect(() => {
    viewRevisionRef.current += 1;
  }, [currentViewSpec, datasetId, predictionSettings]);

  useEffect(() => {
    if (!sessionReady || !datasetId) {
      return;
    }
    const revision = viewRevisionRef.current;
    const timer = window.setTimeout(() => {
      const pendingPredictions = pendingPredictionsRef.current;
      const predictions = !predictionRunsReady.current
        ? pendingPredictions && pendingPredictions.dataset_id === datasetId ? pendingPredictions : null
        : predictionRuns.length > 0 ? sessionFromSettings(datasetId, predictionSettings) : null;
      void api.saveSession({
        dataset_id: datasetId,
        view: currentViewSpec,
        predictions
      }).then((saved) => {
        if (viewRevisionRef.current !== revision) {
          return;
        }
        savedViewRevisionRef.current = revision;
        const written = sessionMillis(saved.updated_at);
        if (written > 0) {
          lastSessionWriteRef.current = written;
        }
      }).catch(() => undefined);
    }, 500);
    return () => window.clearTimeout(timer);
  }, [currentViewSpec, datasetId, predictionRuns.length, predictionSettings, sessionReady]);

  const currentViewSpecRef = useRef(currentViewSpec);
  currentViewSpecRef.current = currentViewSpec;
  const predictionSettingsRef = useRef(predictionSettings);
  predictionSettingsRef.current = predictionSettings;
  const datasetIdRef = useRef(datasetId);
  datasetIdRef.current = datasetId;

  const buildViewRequest = useCallback(
    (spec: ViewSpec, filter: PredictionFilter | null): ViewQueryRequest | ViewSpec => {
      const base = activeSavedView && areViewSpecsEqual(activeSavedView.spec, spec)
        ? {
            saved_view_id: activeSavedView.id,
            spec: {
              filters: [],
              group_by: null,
              sort_by: null,
              sort_desc: false,
              page: spec.page,
              page_size: spec.page_size
            }
          }
        : spec;
      if (!filter) {
        return base;
      }
      if ("filters" in base) {
        return { spec: base, prediction_filter: filter };
      }
      return { ...base, prediction_filter: filter };
    },
    [activeSavedView]
  );

  useLayoutEffect(() => {
    if (!datasetId || !sessionReady) {
      return;
    }
    const generation = ++viewGenerationRef.current;
    const metricEpoch = ++metricEpochRef.current;
    const requestKey = predictionFilter ? metricRequestKey(datasetId, predictionFilter, currentViewSpec) : null;
    const savedTaskId = requestKey ? readMetricTask(requestKey) : null;
    if (!savedTaskId) {
      setMetricTask(null);
    }
    galleryAbortRef.current?.abort();
    const controller = new AbortController();
    galleryAbortRef.current = controller;
    const signal = controller.signal;
    galleryPageRef.current = 1;
    prefetchRef.current = null;
    setLoadingMore(false);
    setLoading(true);
    setMessage("Loading current view...");
    const cacheKey = viewCacheKey(datasetId, currentViewSpec, predictionFilter);
    const cachedView = viewCacheRef.current.get(cacheKey);
    if (cachedView) {
      setView(cachedView);
      setStatsView(cachedView);
      setViewOptimistic(false);
    } else if (canEvaluateLocally(currentViewSpec, predictionFilter)) {
      const optimistic = optimisticViewFromCatalog(catalogRef.current, currentViewSpec, GALLERY_PAGE_SIZE);
      if (optimistic && (optimistic.images.length > 0 || optimistic.annotations.length > 0)) {
        setView(optimistic);
        setViewOptimistic(true);
      } else {
        setView(optimistic);
        setViewOptimistic(true);
      }
    } else {
      setViewOptimistic(true);
    }
    const progressTimer = window.setTimeout(() => {
      if (generation === viewGenerationRef.current) {
        setShowViewProgress(true);
      }
    }, 300);
    const timer = window.setTimeout(() => {
      void (async () => {
        try {
          const started = await api.queryViewAsync(
            datasetId,
            buildViewRequest({ ...currentViewSpec, page: 1, page_size: GALLERY_PAGE_SIZE }, predictionFilter),
            signal
          );
          if (predictionFilter && requestKey) {
            const metricStarted = await api.predictionSummaryAsync(datasetId, {
              run_ids: predictionFilter.visible_run_ids.length > 0 ? predictionFilter.visible_run_ids : [predictionFilter.active_run_id],
              score_threshold: predictionFilter.score_threshold,
              iou_threshold: predictionFilter.iou_threshold,
              ignored_classes: predictionFilter.ignored_classes,
              class_name: predictionFilter.classes.length === 1 ? predictionFilter.classes[0] : null,
              class_names: predictionFilter.classes,
              min_width: predictionFilter.min_width,
              max_width: predictionFilter.max_width,
              min_height: predictionFilter.min_height,
              max_height: predictionFilter.max_height,
              view: currentViewSpec
            }, signal);
            if (generation === viewGenerationRef.current && metricEpoch === metricEpochRef.current && !signal.aborted) {
              rememberMetricTask(requestKey, metricStarted.task_id);
              setMetricTask(metricStarted);
              if (metricStarted.state === "done" && metricStarted.result) {
                setPredictionSummary(metricStarted.result as PredictionSummary);
              }
            }
          }
          if (savedTaskId && requestKey) {
            try {
              const saved = await api.taskStatus(savedTaskId);
              if (generation === viewGenerationRef.current && metricEpoch === metricEpochRef.current && !signal.aborted && saved.state !== "failed") {
                setMetricTask(saved);
                if (saved.state === "done" && saved.result) {
                  setPredictionSummary(saved.result as PredictionSummary);
                }
              }
            } catch (error) {
              if (generation !== viewGenerationRef.current || signal.aborted || isAbortError(error)) {
                return;
              }
            }
          }
          if (generation !== viewGenerationRef.current || signal.aborted) {
            return;
          }
          setViewTask(started);
          let finished = started;
          while (finished.state !== "done" && finished.state !== "failed") {
            await new Promise((resolve) => window.setTimeout(resolve, 200));
            if (generation !== viewGenerationRef.current || signal.aborted) {
              return;
            }
            finished = await api.taskStatus(started.task_id);
            if (generation !== viewGenerationRef.current || signal.aborted) {
              return;
            }
            setViewTask(finished);
          }
          if (generation !== viewGenerationRef.current || signal.aborted) {
            return;
          }
          setViewTask(finished);
          if (finished.state === "failed" || !finished.result) {
            throw new Error(finished.message || "Could not load the current view.");
          }
          const result = finished.result as ViewResult;
          rememberView(catalogRef.current, result);
          viewCacheRef.current.set(cacheKey, result);
          setView(result);
          setStatsView(result);
          setViewOptimistic(false);
          setLoading(false);
          setShowViewProgress(false);
          setMessage(`Loaded ${result.total} images and ${result.total_annotations} annotations in the current view`);
          const loadedCount = result.unit === "object" ? result.annotations.length : result.images.length;
          const totalCount = result.unit === "object" ? result.total_annotations : result.total;
          if (loadedCount < totalCount) {
            void api.queryView(
              datasetId,
              buildViewRequest({ ...currentViewSpec, page: 2, page_size: GALLERY_PAGE_SIZE }, predictionFilter),
              signal
            ).then((page) => {
              if (generation === viewGenerationRef.current && !signal.aborted) {
                prefetchRef.current = { generation, page: 2, result: page };
                rememberView(catalogRef.current, page);
              }
            }).catch(() => undefined);
          }
          if (!predictionFilter || !requestKey) {
            setPredictionSummary(null);
            setMetricTask(null);
          }
        } catch (error) {
          if (generation !== viewGenerationRef.current || signal.aborted || isAbortError(error)) {
            return;
          }
          setMessage(String(error));
        } finally {
          if (generation === viewGenerationRef.current && !signal.aborted) {
            setLoading(false);
            setShowViewProgress(false);
          }
        }
      })();
    }, 150);
    return () => {
      window.clearTimeout(timer);
      window.clearTimeout(progressTimer);
      controller.abort();
    };
  }, [buildViewRequest, currentViewSpec, datasetId, predictionFilter, sessionReady, viewReloadTick]);

  const metricTaskId = metricTask && (metricTask.state === "queued" || metricTask.state === "running")
    ? metricTask.task_id
    : null;

  useEffect(() => {
    if (!metricTaskId) {
      return;
    }
    const taskId = metricTaskId;
    const epoch = metricEpochRef.current;
    let cancelled = false;

    async function pollMetricTask() {
      try {
        const nextStatus = await api.taskStatus(taskId);
        if (cancelled || epoch !== metricEpochRef.current) {
          return;
        }
        setMetricTask(nextStatus);
        if (nextStatus.state === "done" && nextStatus.result) {
          setPredictionSummary(nextStatus.result as PredictionSummary);
        }
        if (nextStatus.state === "failed") {
          setMessage(nextStatus.message || "Could not calculate metrics.");
        }
      } catch (error) {
        if (!cancelled && epoch === metricEpochRef.current) {
          setMessage(String(error));
        }
      }
    }

    void pollMetricTask();
    const timer = window.setInterval(() => {
      void pollMetricTask();
    }, 400);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [metricTaskId]);

  const loadMoreImages = useCallback(async () => {
    const generation = viewGenerationRef.current;
    const signal = galleryAbortRef.current?.signal;
    const focusIds = embeddingFocusIdsRef.current;
    if (focusIds && !currentViewSpec.similarity) {
      const embeddingSignal = embeddingGalleryAbortRef.current?.signal;
      if (loadingMore || !datasetId || !embeddingSignal || embeddingSignal.aborted || (embeddingGallery !== null && embeddingGallery.images.length >= embeddingGallery.total)) {
        return;
      }
      const nextPage = embeddingGalleryPageRef.current + 1;
      const requestId = embeddingGalleryRequestRef.current;
      setLoadingMore(true);
      try {
        const page = await fetchEmbeddingImagePage(
          datasetId,
          focusIds,
          predictionFilter,
          embeddingGalleryFiltersRef.current,
          nextPage,
          embeddingSignal
        );
        if (requestId !== embeddingGalleryRequestRef.current || embeddingSignal.aborted) {
          return;
        }
        embeddingGalleryPageRef.current = nextPage;
        setEmbeddingGallery((current) => mergeEmbeddingGalleryPage(current, page));
      } catch (error) {
        if (requestId === embeddingGalleryRequestRef.current && !embeddingSignal.aborted && !isAbortError(error)) {
          setMessage(String(error));
        }
      } finally {
        if (requestId === embeddingGalleryRequestRef.current) {
          setLoadingMore(false);
        }
      }
      return;
    }
    if (!datasetId || !view || loadingMore || !signal || signal.aborted || generation !== viewGenerationRef.current) {
      return;
    }
    const galleryLoaded = view.unit === "object" ? view.annotations.length : view.images.length;
    const galleryTotal = view.unit === "object" ? view.total_annotations : view.total;
    if (galleryLoaded >= galleryTotal) {
      return;
    }
    const nextPage = galleryPageRef.current + 1;
    setLoadingMore(true);
    try {
      const prefetched = prefetchRef.current;
      const result = prefetched && prefetched.generation === generation && prefetched.page === nextPage
        ? prefetched.result
        : await api.queryView(
            datasetId,
            buildViewRequest({ ...currentViewSpec, page: nextPage, page_size: GALLERY_PAGE_SIZE }, predictionFilter),
            signal
          );
      if (generation !== viewGenerationRef.current || signal.aborted) {
        return;
      }
      if (prefetched && prefetched.page === nextPage) {
        prefetchRef.current = null;
      }
      galleryPageRef.current = nextPage;
      rememberView(catalogRef.current, result);
      setView((current) => {
        const merged = current ? appendGalleryPage(current, result) : result;
        viewCacheRef.current.set(viewCacheKey(datasetId, currentViewSpec, predictionFilter), merged);
        return merged;
      });
      const loadedAfter = (view.unit === "object" ? view.annotations.length : view.images.length) + (
        view.unit === "object" ? result.annotations.length : result.images.length
      );
      const totalAfter = view.unit === "object" ? view.total_annotations : view.total;
      if (loadedAfter < totalAfter) {
        const upcoming = nextPage + 1;
        void api.queryView(
          datasetId,
          buildViewRequest({ ...currentViewSpec, page: upcoming, page_size: GALLERY_PAGE_SIZE }, predictionFilter),
          signal
        ).then((page) => {
          if (generation === viewGenerationRef.current && !signal.aborted) {
            prefetchRef.current = { generation, page: upcoming, result: page };
            rememberView(catalogRef.current, page);
          }
        }).catch(() => undefined);
      }
    } catch (error) {
      if (generation === viewGenerationRef.current && !signal.aborted && !isAbortError(error)) {
        setMessage(String(error));
      }
    } finally {
      if (generation === viewGenerationRef.current) {
        setLoadingMore(false);
      }
    }
  }, [buildViewRequest, currentViewSpec, datasetId, embeddingGallery, loadingMore, predictionFilter, view]);

  useEffect(() => {
    if (datasetId) {
      let cancelled = false;
      setSavedViewsLoading(true);
      async function loadDatasetContext() {
        try {
          const [nextImageStats, nextObjectStats, nextSavedViews, nextPredictionRuns] = await Promise.all([
            api.imageStats(datasetId),
            api.objectStats(datasetId),
            api.listSavedViews(datasetId),
            api.listPredictionRuns(datasetId)
          ]);
          if (cancelled) {
            return;
          }
          setImageStats(nextImageStats);
          setObjectStats(nextObjectStats);
          setSavedViews(nextSavedViews);
          for (const run of nextPredictionRuns) {
            seenPredictionRunIds.current.add(run.id);
          }
          predictionRunsReady.current = true;
          setPredictionRuns(nextPredictionRuns);
          setPredictionsCollapsed(nextPredictionRuns.length === 0);
        } catch (e) {
          if (!cancelled) {
            setMessage(String(e));
          }
        } finally {
          if (!cancelled) {
            setSavedViewsLoading(false);
          }
        }
      }
      void loadDatasetContext();
      return () => {
        cancelled = true;
      };
    }
  }, [datasetId]);

  useEffect(() => {
    if (!datasetId) {
      return;
    }
    let cancelled = false;
    const refreshRuns = () => {
      void api.listPredictionRuns(datasetId).then((runs) => {
        if (cancelled) {
          return;
        }
        setPredictionRuns((current) => {
          const same = current.length === runs.length
            && current.every((run, index) => run.id === runs[index]?.id && run.detection_count === runs[index]?.detection_count);
          return same ? current : runs;
        });
      }).catch(() => undefined);
    };
    const timer = window.setInterval(refreshRuns, 5000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [datasetId]);

  useEffect(() => {
    if (!predictionRunsReady.current) {
      return;
    }
    if (predictionRuns.length === 0) {
      setPredictionsCollapsed(true);
      return;
    }
    const seen = seenPredictionRunIds.current;
    const ready = predictionRunsReady.current;
    const fresh = ready ? predictionRuns.filter((run) => !seen.has(run.id)) : [];
    if (ready) {
      for (const run of predictionRuns) {
        seen.add(run.id);
      }
    }
    setPredictionSettings((current) => {
      const known = new Set(predictionRuns.map((run) => run.id));
      const activeRunId = known.has(current.activeRunId) ? current.activeRunId : "";
      const visibleRunIds = activeRunId ? [activeRunId] : [];
      const compareRunId = current.compareRunId && known.has(current.compareRunId) ? current.compareRunId : "";
      const unchanged = activeRunId === current.activeRunId
        && compareRunId === current.compareRunId
        && visibleRunIds.length === current.visibleRunIds.length
        && visibleRunIds.every((id, index) => id === current.visibleRunIds[index]);
      if (unchanged) {
        return current;
      }
      return { ...current, activeRunId, visibleRunIds, compareRunId };
    });
    if (fresh.length > 0) {
      setPredictionsCollapsed(false);
      const names = fresh.map((run) => run.name).join(", ");
      setMessage(`Imported predictions: ${names}`);
    }
  }, [predictionRuns]);


  useEffect(() => {
    if (!selectedSavedViewId) {
      return;
    }
    if (!activeSavedView) {
      setSelectedSavedViewId("");
      return;
    }
    if (!areViewSpecsEqual(activeSavedView.spec, currentViewSpec)) {
      setSelectedSavedViewId("");
    }
  }, [activeSavedView, currentViewSpec, selectedSavedViewId]);

  const refreshEmbeddingRuns = useCallback(async (activeDatasetId: string) => {
    const requestId = ++embeddingListRequestRef.current;
    const token = datasetTokenRef.current;
    const runs = await api.listEmbeddingRuns(activeDatasetId);
    if (requestId !== embeddingListRequestRef.current || token !== datasetTokenRef.current) {
      return null;
    }
    const done = runs.filter((run) => run.status === "done");
    for (const run of done) {
      seenEmbeddingRunIds.current.add(run.id);
    }
    embeddingRunsReady.current = true;
    setEmbeddingRuns(done);
    setEmbeddingsCollapsed(done.length === 0);
    return done;
  }, []);

  useEffect(() => {
    if (!embeddingRunsReady.current) {
      return;
    }
    if (embeddingRuns.length === 0) {
      setEmbeddingsCollapsed(true);
      return;
    }
    const seen = seenEmbeddingRunIds.current;
    const fresh = embeddingRuns.filter((run) => !seen.has(run.id));
    for (const run of embeddingRuns) {
      seen.add(run.id);
    }
    if (fresh.length > 0) {
      setEmbeddingsCollapsed(false);
    }
  }, [embeddingRuns]);

  const showEmbeddingRun = useCallback(async (runId: string, options?: { quiet?: boolean }) => {
    followLatestEmbeddingRef.current = false;
    const requestId = ++embeddingRequestRef.current;
    const token = datasetTokenRef.current;
    activeEmbeddingRunIdRef.current = runId;
    setActiveEmbeddingRunId(runId);
    setEmbeddingSelection([]);
    const cached = projectionCacheRef.current.get(`${runId}:${projectionMethodRef.current}`);
    if (cached) {
      setEmbeddingLoadingRunId(null);
      setProjection(cached);
      if (!options?.quiet) {
        setMessage(`Opened saved embedding (${cached.length.toLocaleString()} points)`);
      }
      return;
    }
    setProjection([]);
    setEmbeddingLoadingRunId(runId);
    if (!options?.quiet) {
      setMessage("Loading saved embedding...");
    }
    try {
      const projectionResult = await api.projection(runId, projectionMethodRef.current);
      projectionCacheRef.current.set(`${runId}:${projectionMethodRef.current}`, projectionResult.points);
      if (requestId !== embeddingRequestRef.current || token !== datasetTokenRef.current) {
        return;
      }
      setProjection(projectionResult.points);
      if (!options?.quiet) {
        setMessage(
          `Opened saved embedding (${projectionResult.points.length.toLocaleString()} points, ${Math.max(projectionResult.cluster_count, 1)} clusters)`
        );
      }
    } catch (error) {
      if (requestId === embeddingRequestRef.current && token === datasetTokenRef.current) {
        setMessage(String(error));
      }
    } finally {
      if (requestId === embeddingRequestRef.current) {
        setEmbeddingLoadingRunId(null);
      }
    }
  }, []);

  useEffect(() => {
    if (!datasetId) {
      return;
    }
    let cancelled = false;
    void refreshEmbeddingRuns(datasetId).catch((error) => {
      if (!cancelled) {
        setMessage(String(error));
      }
    });
    return () => {
      cancelled = true;
    };
  }, [datasetId, refreshEmbeddingRuns]);

  useEffect(() => {
    if (!embeddingTaskId || !isEmbeddingsRunning) {
      return;
    }
    if (embeddingTaskIdRef.current !== embeddingTaskId) {
      return;
    }

    const taskId = embeddingTaskId;
    const token = datasetTokenRef.current;
    const activeDatasetId = datasetId;
    let cancelled = false;

    async function pollTaskStatus() {
      try {
        if (embeddingTaskIdRef.current !== taskId) {
          return;
        }
        const nextStatus = await api.taskStatus(taskId);
        if (cancelled || token !== datasetTokenRef.current || embeddingTaskIdRef.current !== taskId) {
          return;
        }

        const runId = extractRunId(nextStatus.result);
        if (nextStatus.state === "done" && runId) {
          const shouldShow = followLatestEmbeddingRef.current;
          if (shouldShow) {
            setMessage("Preparing embedding projection...");
          }
          const projectionResult = await api.projection(runId, projectionMethodRef.current);
          if (cancelled || token !== datasetTokenRef.current || embeddingTaskIdRef.current !== taskId) {
            return;
          }
          projectionCacheRef.current.set(`${runId}:${projectionMethodRef.current}`, projectionResult.points);
          setEmbeddingTaskStatus(nextStatus);
          if (shouldShow && followLatestEmbeddingRef.current) {
            embeddingRequestRef.current += 1;
            activeEmbeddingRunIdRef.current = runId;
            setActiveEmbeddingRunId(runId);
            setEmbeddingSelection([]);
            setProjection(projectionResult.points);
            setEmbeddingsCollapsed(false);
            followLatestEmbeddingRef.current = false;
            const imageCount = extractImageCount(nextStatus.result);
            setMessage(
              `Embeddings ready${imageCount ? ` for ${imageCount} images` : ""} across ${Math.max(projectionResult.cluster_count, 1)} clusters`
            );
          }
          void refreshEmbeddingRuns(activeDatasetId).catch(() => undefined);
        } else if (nextStatus.state === "failed") {
          followLatestEmbeddingRef.current = false;
          setEmbeddingTaskStatus(nextStatus);
          setMessage(nextStatus.message || "Embedding run failed");
        } else {
          setEmbeddingTaskStatus(nextStatus);
        }
      } catch (e) {
        if (!cancelled && token === datasetTokenRef.current) {
          setMessage(String(e));
        }
      }
    }

    void pollTaskStatus();
    const interval = window.setInterval(() => {
      void pollTaskStatus();
    }, 400);

    return () => {
      cancelled = true;
      window.clearInterval(interval);
    };
  }, [datasetId, embeddingTaskId, isEmbeddingsRunning, refreshEmbeddingRuns]);

  useEffect(() => {
    const focusIds = galleryEmbeddingIds;
    const requestId = ++embeddingGalleryRequestRef.current;
    embeddingGalleryAbortRef.current?.abort();
    const controller = new AbortController();
    embeddingGalleryAbortRef.current = controller;
    const signal = controller.signal;
    embeddingGalleryPageRef.current = 1;
    if (!datasetId || !focusIds) {
      setEmbeddingGallery(null);
      setEmbeddingGalleryLoading(false);
      return () => controller.abort();
    }
    if (focusIds.length === 0) {
      setEmbeddingGallery(emptyEmbeddingGallery());
      setEmbeddingGalleryLoading(false);
      return () => controller.abort();
    }
    setEmbeddingGalleryLoading(true);
    void (async () => {
      try {
        const page = await fetchEmbeddingImagePage(
          datasetId,
          focusIds,
          predictionFilter,
          embeddingGalleryFilters,
          1,
          signal
        );
        if (signal.aborted || requestId !== embeddingGalleryRequestRef.current) {
          return;
        }
        rememberView(catalogRef.current, page);
        setEmbeddingGallery(mergeEmbeddingGalleryPage(null, page));
      } catch (error) {
        if (!signal.aborted && requestId === embeddingGalleryRequestRef.current && !isAbortError(error)) {
          setMessage(String(error));
        }
      } finally {
        if (!signal.aborted && requestId === embeddingGalleryRequestRef.current) {
          setEmbeddingGalleryLoading(false);
        }
      }
    })();
    return () => {
      controller.abort();
    };
  }, [datasetId, embeddingGalleryFilters, galleryEmbeddingIds, predictionFilter]);

  async function loadPredictionFile() {
    if (!datasetId || !predictionPath.trim()) {
      return;
    }
    setPredictionBusy(true);
    setPredictionTask(null);
    try {
      const task = await api.loadPredictionRunAsync(datasetId, predictionPath.trim(), predictionName.trim() || undefined);
      setPredictionTask(task);
    } catch (error) {
      setMessage(String(error));
      setPredictionBusy(false);
    }
  }

  const predictionTaskId = predictionTask && (predictionTask.state === "queued" || predictionTask.state === "running")
    ? predictionTask.task_id
    : null;

  useEffect(() => {
    if (!predictionTaskId) {
      return;
    }
    const taskId = predictionTaskId;
    let cancelled = false;

    async function pollPredictionTask() {
      try {
        const nextStatus = await api.taskStatus(taskId);
        if (cancelled) {
          return;
        }
        if (nextStatus.state === "done") {
          const run = nextStatus.result as { id?: string; name?: string; detection_count?: number } | null;
          if (run?.id) {
            seenPredictionRunIds.current.add(run.id);
          }
          const nextRuns = datasetId ? await api.listPredictionRuns(datasetId) : [];
          if (cancelled) {
            return;
          }
          setPredictionRuns(nextRuns);
          if (run?.id) {
            const importedId = run.id;
            setPredictionSettings((current) => ({
              ...current,
              activeRunId: importedId,
              visibleRunIds: [importedId],
              compareRunId: current.compareRunId === importedId ? "" : current.compareRunId
            }));
          }
          setPredictionPath("");
          setPredictionName("");
          setPredictionsCollapsed(false);
          setPredictionTask(null);
          setPredictionBusy(false);
          const count = run?.detection_count ?? 0;
          setMessage(`Loaded ${count.toLocaleString()} predictions as ${run?.name ?? "run"}`);
          return;
        }
        if (nextStatus.state === "failed") {
          setPredictionTask(nextStatus);
          setPredictionBusy(false);
          setMessage(nextStatus.message || "Prediction import failed");
          return;
        }
        setPredictionTask(nextStatus);
      } catch (error) {
        if (!cancelled) {
          setPredictionBusy(false);
          setMessage(String(error));
        }
      }
    }

    void pollPredictionTask();
    const interval = window.setInterval(() => {
      void pollPredictionTask();
    }, 400);
    return () => {
      cancelled = true;
      window.clearInterval(interval);
    };
  }, [datasetId, predictionTaskId]);

  async function deletePrediction(runId: string) {
    if (!datasetId) {
      return;
    }
    setPredictionBusy(true);
    try {
      await api.deletePredictionRun(datasetId, runId);
      setPredictionRuns(await api.listPredictionRuns(datasetId));
      setPredictionSettings((current) => {
        if (current.activeRunId !== runId && current.compareRunId !== runId && !current.visibleRunIds.includes(runId)) {
          return current;
        }
        const activeRunId = current.activeRunId === runId ? "" : current.activeRunId;
        return {
          ...current,
          activeRunId,
          visibleRunIds: activeRunId ? current.visibleRunIds.filter((id) => id !== runId) : [],
          compareRunId: current.compareRunId === runId ? "" : current.compareRunId
        };
      });
      setMessage("Removed prediction run");
    } catch (error) {
      setMessage(String(error));
    } finally {
      setPredictionBusy(false);
    }
  }

  async function embedFailureCrops() {
    if (!datasetId || !predictionFilter) {
      return;
    }
    followLatestEmbeddingRef.current = true;
    setEmbeddingJob("crops");
    setEmbeddingTaskStatus({
      task_id: "",
      state: "queued",
      progress: 0,
      message: "Selecting crops..."
    });
    setMessage("Starting crop embedding...");
    try {
      const task = await api.runEmbeddingsAsync({
        dataset_id: datasetId,
        model: { provider: "hf", model_id: "openai/clip-vit-base-patch32", mode: "crop", batch_size: 32 },
        ...(activeSavedView ? { saved_view_id: activeSavedView.id } : { view: currentViewSpec }),
        failure_crops: {
          prediction_filter: predictionFilter,
          outcomes: predictionSettings.failureOutcomes,
          max_crops: predictionSettings.maxCrops
        }
      });
      setEmbeddingTaskId(task.task_id);
      setEmbeddingTaskStatus(task);
      setMessage("Crop embedding queued...");
    } catch (error) {
      setEmbeddingJob(null);
      setEmbeddingTaskStatus(null);
      setMessage(String(error));
    }
  }

  async function runEmbeddings() {
    if (!datasetId) {
      return;
    }
    followLatestEmbeddingRef.current = true;
    setEmbeddingJob("view");
    setMessage("Starting embedding job...");
    try {
      const task = await api.runEmbeddingsAsync(buildEmbeddingRequest(datasetId, currentViewSpec, activeSavedView?.id ?? null));
      setEmbeddingTaskId(task.task_id);
      setEmbeddingTaskStatus(task);
      setMessage("Embedding job queued...");
    } catch (e) {
      setMessage(String(e));
    }
  }

  async function exportCurrentView() {
    if (!datasetId) {
      return;
    }
    try {
      const out = await api.exportCoco(datasetId, buildExportRequest(currentViewSpec, activeSavedView?.id ?? null));
      setMessage(`Exported to ${out.path}`);
    } catch (e) {
      setMessage(String(e));
    }
  }

  async function saveCurrentView() {
    if (!datasetId) {
      return;
    }
    const name = window.prompt("Saved view name", activeSavedView?.name ?? "");
    if (!name) {
      return;
    }
    const description = window.prompt("Saved view description (optional)", activeSavedView?.description ?? "") ?? "";
    try {
      const savedView = await api.createSavedView(datasetId, {
        name,
        description,
        spec: currentViewSpec
      });
      await refreshSavedViews(datasetId);
      setSelectedSavedViewId(savedView.id);
      setMessage(`Saved view "${savedView.name}" created`);
    } catch (e) {
      setMessage(String(e));
    }
  }

  async function updateCurrentSavedView() {
    if (!activeSavedView) {
      return;
    }
    try {
      const updatedView = await api.updateSavedView(activeSavedView.id, {
        name: activeSavedView.name,
        description: activeSavedView.description,
        spec: currentViewSpec
      });
      await refreshSavedViews(datasetId);
      setSelectedSavedViewId(updatedView.id);
      setMessage(`Updated saved view "${updatedView.name}"`);
    } catch (e) {
      setMessage(String(e));
    }
  }

  async function renameSavedView() {
    if (!activeSavedView) {
      return;
    }
    const name = window.prompt("Saved view name", activeSavedView.name);
    if (!name) {
      return;
    }
    const description = window.prompt("Saved view description (optional)", activeSavedView.description) ?? "";
    try {
      const updatedView = await api.updateSavedView(activeSavedView.id, { name, description });
      await refreshSavedViews(datasetId);
      setSelectedSavedViewId(updatedView.id);
      setMessage(`Renamed saved view to "${updatedView.name}"`);
    } catch (e) {
      setMessage(String(e));
    }
  }

  async function deleteActiveSavedView() {
    if (!activeSavedView) {
      return;
    }
    if (!window.confirm(`Delete saved view "${activeSavedView.name}"?`)) {
      return;
    }
    try {
      await api.deleteSavedView(activeSavedView.id);
      await refreshSavedViews(datasetId);
      setSelectedSavedViewId("");
      setMessage(`Deleted saved view "${activeSavedView.name}"`);
    } catch (e) {
      setMessage(String(e));
    }
  }

  const clearEmbeddingFocus = useCallback(() => {
    setEmbeddingSelection([]);
  }, []);

  const closeEmbeddingView = useCallback(() => {
    embeddingRequestRef.current += 1;
    followLatestEmbeddingRef.current = false;
    activeEmbeddingRunIdRef.current = null;
    setActiveEmbeddingRunId(null);
    setEmbeddingLoadingRunId(null);
    setProjection([]);
    setEmbeddingSelection([]);
    setMessage("Closed the embedding. The image field shows the dataset view.");
  }, []);

  const toggleDirectoryFilter = useCallback((directoryName: string) => {
    setDirectoryFilter((current) =>
      current.includes(directoryName)
        ? current.filter((value) => value !== directoryName)
        : [...current, directoryName]
    );
  }, []);

  const resetToFullDatasetView = useCallback(() => {
    setSelectedSavedViewId("");
    setDirectoryFilter([]);
    setClassFilter([]);
    setObjectCountFilter(null);
    setTagFilter([]);
    setAttributeFilters([]);
    setQualityFilters([]);
    setImageIdFilter(null);
    setSimilarity(null);
    setGalleryUnit("image");
    setBboxWidthRange({ min: 0, max: bboxWidthLimit });
    setBboxHeightRange({ min: 0, max: bboxHeightLimit });
    setEmbeddingSelection([]);
    setMessage("");
  }, [bboxHeightLimit, bboxWidthLimit]);

  const loadSavedView = useCallback(
    (savedViewId: string) => {
      setSelectedSavedViewId(savedViewId);
      const savedView = savedViews.find((candidate) => candidate.id === savedViewId);
      if (!savedView) {
        return;
      }
      applyViewSpec(savedView.spec);
      setMessage(`Loaded saved view "${savedView.name}"`);
    },
    [applyViewSpec, savedViews]
  );

  const showEmbeddingRunView = useCallback(
    (run: RunRecord) => {
      if (!run.view_spec) {
        setMessage("This embedding has no stored view");
        return;
      }
      const savedView = run.saved_view_id
        ? savedViews.find((candidate) => candidate.id === run.saved_view_id) ?? null
        : null;
      setSelectedSavedViewId(savedView?.id ?? "");
      applyViewSpec(run.view_spec);
      setMessage(savedView ? `Showing saved view "${savedView.name}"` : "Showing the view used for this embedding");
    },
    [applyViewSpec, savedViews]
  );

  const renameEmbeddingRun = useCallback(async (runId: string, name: string) => {
    try {
      const updated = await api.renameEmbeddingRun(runId, name);
      setEmbeddingRuns((current) => current.map((run) => (run.id === updated.id ? updated : run)));
      const storedName = embeddingRunName(updated);
      setMessage(storedName ? `Named embedding "${storedName}"` : "Cleared embedding name");
    } catch (error) {
      setMessage(String(error));
    }
  }, []);

  const deleteEmbeddingRun = useCallback(async (run: RunRecord) => {
    const label = embeddingRunName(run) || formatEmbeddingRunCaption(run, savedViews);
    if (!window.confirm(`Delete embedding "${label}"?`)) {
      return;
    }
    try {
      await api.deleteEmbeddingRun(run.id);
      projectionCacheRef.current.delete(run.id);
      setEmbeddingRuns((current) => current.filter((candidate) => candidate.id !== run.id));
      if (activeEmbeddingRunIdRef.current === run.id) {
        embeddingRequestRef.current += 1;
        activeEmbeddingRunIdRef.current = null;
        setActiveEmbeddingRunId(null);
        setEmbeddingLoadingRunId(null);
        setProjection([]);
        setEmbeddingSelection([]);
      }
      setMessage(`Deleted embedding "${label}"`);
    } catch (error) {
      setMessage(String(error));
    }
  }, [savedViews]);

  const activePredictionRun = predictionRuns.find((run) => run.id === predictionSettings.activeRunId) ?? null;
  const predictionsSummary =
    predictionRuns.length > 0
      ? `${predictionRuns.length} saved prediction${predictionRuns.length === 1 ? "" : "s"}${
          activePredictionRun ? ` · ${activePredictionRun.name} open` : ""
        }`
      : "No saved predictions";
  const activeEmbeddingRun = embeddingRuns.find((run) => run.id === activeEmbeddingRunId) ?? null;
  const embeddingsSummary =
    embeddingRuns.length > 0
      ? `${embeddingRuns.length} saved embedding${embeddingRuns.length === 1 ? "" : "s"}${
          activeEmbeddingRun
            ? ` · ${embeddingRunName(activeEmbeddingRun) || embeddingRunKind(activeEmbeddingRun)} open`
            : ""
        }`
      : "No saved embeddings";

  return (
    <main className="mx-auto flex h-dvh w-full max-w-[1920px] flex-col overflow-hidden px-4 sm:px-6 xl:px-8">
      <header className="relative z-40 -mx-4 mb-4 shrink-0 border-b border-cyan-950/70 bg-[#020617]/95 px-4 py-3 backdrop-blur-md sm:-mx-6 sm:px-6 xl:-mx-8 xl:px-8">
        <div className="pointer-events-none absolute inset-x-0 bottom-0 h-px bg-gradient-to-r from-transparent via-cyan-300/55 to-emerald-300/0" />
        <div className="flex items-center justify-between gap-4">
          <div className="flex min-w-0 items-center gap-3.5">
            <BrandMark className="h-12 w-12 shrink-0 drop-shadow-[0_0_16px_rgba(34,211,238,0.28)]" />
            <div className="min-w-0">
              <h1 className="text-2xl font-semibold leading-none tracking-tight text-slate-50">
                Data<span className="bg-gradient-to-r from-cyan-300 to-emerald-300 bg-clip-text text-transparent">Lens</span>
              </h1>
              <p className="mt-1.5 flex min-w-0 items-center gap-2 text-sm text-slate-300">
                <span
                  className={`h-2 w-2 shrink-0 rounded-full ${
                    activeDataset ? "bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.95)]" : "bg-slate-600"
                  }`}
                  aria-hidden="true"
                />
                <span className="truncate">{activeDataset ? activeDataset.name : "No dataset loaded"}</span>
              </p>
            </div>
          </div>
          <DensityToggle density={density} onChange={setDensity} />
        </div>
      </header>

      <div ref={workspaceRef} className="workspace-grid relative grid min-h-0 flex-1 gap-6 overflow-y-auto pb-4 xl:grid-rows-1 xl:overflow-hidden">
        <aside className="sidebar-scroll space-y-4 xl:min-h-0 xl:pr-2">
          <section className="card p-4">
            {datasetsLoading && datasets.length === 0 ? (
              <div className="mb-3">
                <div className="mb-1 text-sm text-slate-300">Ingesting dataset, waiting for first records...</div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                  <div className="h-full w-1/3 animate-pulse rounded-full bg-cyan-400" />
                </div>
              </div>
            ) : null}
            <button
              type="button"
              className="collapse-toggle"
              onClick={() => setDatasetPanelCollapsed((current) => !current)}
            >
              <div className="min-w-0 flex-1">
                <h2 className="panel-title text-sm font-semibold">Dataset</h2>
                <p className="mt-1 text-sm text-slate-400">
                  Choose the active dataset or load a new one.
                </p>
              </div>
              <ChevronButton collapsed={datasetPanelCollapsed} />
            </button>
            {!datasetPanelCollapsed ? (
              <div className="mt-4 space-y-3">
                <select
                  className="input-surface w-full px-3 py-2"
                  value={datasetId}
                  onChange={(e) => setDatasetId(e.target.value)}
                >
                  <option value="">Select dataset</option>
                  {datasets.map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.name} ({d.image_count} imgs / {d.annotation_count} anns)
                    </option>
                  ))}
                </select>
                <LoadDatasetControl
                  suggestedPath={activeDataset?.source_uri ?? ""}
                  onLoaded={(dataset) => {
                    setDatasets((current) => {
                      const index = current.findIndex((item) => item.id === dataset.id);
                      if (index >= 0) {
                        const next = current.slice();
                        next[index] = dataset;
                        return next;
                      }
                      return [...current, dataset];
                    });
                    setDatasetId(dataset.id);
                  }}
                />
                <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-3">
                  <dl className="space-y-2 text-sm">
                    <CompactStatRow
                      label="View"
                      value={activeSavedView ? activeSavedView.name : hasSimilarity ? "Similar images" : hasActiveViewFilters ? "Custom filtered view" : "Full dataset view"}
                    />
                    <CompactStatRow
                      label="Embedding"
                      value={
                        activeEmbeddingRun
                          ? embeddingRunName(activeEmbeddingRun) || formatEmbeddingRunCaption(activeEmbeddingRun, savedViews)
                          : "None"
                      }
                      accentClassName="text-cyan-200"
                    />
                    <CompactStatRow label="Status" value={currentViewStatusLabel} accentClassName="text-emerald-200" />
                  </dl>
                </div>
              </div>
            ) : null}
          </section>
          <ViewPanel
            title={currentViewTitle}
            datasetName={activeDataset?.name ?? null}
            savedViewName={activeSavedView?.name ?? null}
            summaryParts={currentViewSummary}
            imageCount={showEmbeddingGallery ? embeddingGallery?.total ?? galleryEmbeddingIds?.length ?? 0 : view?.total ?? 0}
            annotationCount={showEmbeddingGallery ? embeddingGallery?.total_annotations ?? 0 : view?.total_annotations ?? 0}
            statusLabel={currentViewStatusLabel}
            avgWidth={currentViewMetrics.avgWidth}
            avgHeight={currentViewMetrics.avgHeight}
            avgAspectRatio={currentViewMetrics.avgAspectRatio}
            embeddingSelectionCount={embeddingSelection.length}
            collapsed={viewCollapsed}
            savedViews={savedViews}
            selectedSavedViewId={selectedSavedViewId}
            savedViewsDisabled={!datasetId || savedViewsLoading}
            savedViewsLoading={savedViewsLoading}
            onToggle={() => setViewCollapsed((current) => !current)}
            onSavedViewChange={(nextId) => {
              if (!nextId) {
                setSelectedSavedViewId("");
                return;
              }
              loadSavedView(nextId);
            }}
            onReloadView={() => setViewReloadTick((current) => current + 1)}
            onClearEmbeddingFocus={clearEmbeddingFocus}
            onExportCurrentView={exportCurrentView}
            onResetToFullDatasetView={resetToFullDatasetView}
            onSaveCurrentView={saveCurrentView}
            onUpdateSavedView={activeSavedView ? updateCurrentSavedView : undefined}
            onRenameSavedView={activeSavedView ? renameSavedView : undefined}
            onDeleteSavedView={activeSavedView ? deleteActiveSavedView : undefined}
          />
          <section className="card p-4">
            <button
              type="button"
              className="collapse-toggle"
              onClick={() => setFiltersCollapsed((current) => !current)}
            >
              <div className="min-w-0 flex-1">
                <h2 className="panel-title text-sm font-semibold">Filters</h2>
                <p className="mt-1 text-sm text-slate-400">Directory, class, and box-size constraints that define the current dataset view.</p>
              </div>
              <ChevronButton collapsed={filtersCollapsed} />
            </button>
            {!filtersCollapsed ? (
              <div className="mt-4 space-y-3">
                <FilterBlock
                  title="Image Directory"
                  summary={directoryFilterSummary}
                  collapsed={directoryFilterCollapsed}
                  onToggle={() => setDirectoryFilterCollapsed((current) => !current)}
                >
                  <div className="space-y-3">
                    <p className="text-xs text-slate-500">
                      Select one or more latest-directory names. Leave none selected to include every directory.
                    </p>
                    <div className="max-h-72 space-y-2 overflow-y-auto pr-1">
                      <label
                        className={`flex cursor-pointer items-center gap-3 rounded-xl border px-3 py-2 transition ${
                          directoryFilter.length === 0
                            ? "border-cyan-400/45 bg-cyan-400/10 text-slate-100"
                            : "border-slate-800 bg-slate-950/80 text-slate-300 hover:border-slate-700"
                        }`}
                      >
                        <input
                          type="checkbox"
                          className="sr-only"
                          checked={directoryFilter.length === 0}
                          onChange={() => setDirectoryFilter([])}
                        />
                        <span
                          aria-hidden="true"
                          className={`flex h-5 w-5 items-center justify-center rounded-md border text-[11px] font-bold ${
                            directoryFilter.length === 0
                              ? "border-cyan-300 bg-cyan-400/90 text-slate-950"
                              : "border-slate-700 bg-slate-900 text-transparent"
                          }`}
                        >
                          ✓
                        </span>
                        <span className="min-w-0 flex-1">
                          <span className="block truncate text-sm font-medium">All directories</span>
                          <span className="block text-xs uppercase tracking-[0.18em] text-slate-500">
                            Show every directory
                          </span>
                        </span>
                      </label>
                      {directoryOptions.map(([directoryName, count]) => {
                        const selected = directoryFilter.includes(directoryName);
                        return (
                          <label
                            key={directoryName}
                            className={`flex cursor-pointer items-center gap-3 rounded-xl border px-3 py-2 transition ${
                              selected
                                ? "border-cyan-400/45 bg-cyan-400/10 text-slate-100"
                                : "border-slate-800 bg-slate-950/80 text-slate-300 hover:border-slate-700"
                            }`}
                          >
                            <input
                              type="checkbox"
                              className="sr-only"
                              checked={selected}
                              onChange={() => toggleDirectoryFilter(directoryName)}
                            />
                            <span
                              aria-hidden="true"
                              className={`flex h-5 w-5 items-center justify-center rounded-md border text-[11px] font-bold ${
                                selected
                                  ? "border-cyan-300 bg-cyan-400/90 text-slate-950"
                                  : "border-slate-700 bg-slate-900 text-transparent"
                              }`}
                            >
                              ✓
                            </span>
                            <span className="min-w-0 flex-1">
                              <span className="block truncate text-sm font-medium">
                                {directoryName} <span className="text-slate-500">({count})</span>
                              </span>
                            </span>
                          </label>
                        );
                      })}
                    </div>
                  </div>
                </FilterBlock>
                <FilterBlock
                  title="Class Filter"
                  summary={classFilterSummary}
                  collapsed={classFilterCollapsed}
                  onToggle={() => setClassFilterCollapsed((current) => !current)}
                >
                  <div className="space-y-3">
                    <p className="text-xs text-slate-500">
                      Select one or more class boxes. Leave none selected to keep every class visible.
                    </p>
                    <div className="max-h-80 space-y-2 overflow-y-auto pr-1">
                      <label
                        className={`flex cursor-pointer items-center gap-3 rounded-xl border px-3 py-2 transition ${
                          classFilter.length === 0
                            ? "border-cyan-400/45 bg-cyan-400/10 text-slate-100"
                            : "border-slate-800 bg-slate-950/80 text-slate-300 hover:border-slate-700"
                        }`}
                      >
                        <input
                          type="checkbox"
                          className="sr-only"
                          checked={classFilter.length === 0}
                          onChange={() => setClassFilter([])}
                        />
                        <span
                          aria-hidden="true"
                          className={`flex h-5 w-5 items-center justify-center rounded-md border text-[11px] font-bold ${
                            classFilter.length === 0
                              ? "border-cyan-300 bg-cyan-400/90 text-slate-950"
                              : "border-slate-700 bg-slate-900 text-transparent"
                          }`}
                        >
                          ✓
                        </span>
                        <span className="min-w-0 flex-1">
                          <span className="block truncate text-sm font-medium">All classes</span>
                          <span className="block text-xs uppercase tracking-[0.18em] text-slate-500">
                            Show every class
                          </span>
                        </span>
                      </label>
                      {classOptions.map(([className, count]) => {
                        const selected = classFilter.includes(className);
                        return (
                          <label
                            key={className}
                            className={`flex cursor-pointer items-center gap-3 rounded-xl border px-3 py-2 transition ${
                              selected
                                ? "border-cyan-400/45 bg-cyan-400/10 text-slate-100"
                                : "border-slate-800 bg-slate-950/80 text-slate-300 hover:border-slate-700"
                            }`}
                          >
                            <input
                              type="checkbox"
                              className="sr-only"
                              checked={selected}
                              onChange={() => toggleClassFilter(className)}
                            />
                            <span
                              aria-hidden="true"
                              className={`flex h-5 w-5 items-center justify-center rounded-md border text-[11px] font-bold ${
                                selected
                                  ? "border-cyan-300 bg-cyan-400/90 text-slate-950"
                                  : "border-slate-700 bg-slate-900 text-transparent"
                              }`}
                            >
                              ✓
                            </span>
                            <span className="min-w-0 flex-1">
                              <span className="block truncate text-sm font-medium">
                                {className} <span className="text-slate-500">({count})</span>
                              </span>
                            </span>
                          </label>
                        );
                      })}
                    </div>
                  </div>
                </FilterBlock>
                <FilterBlock
                  title="Bounding Box Size"
                  summary={bboxFilterSummary}
                  collapsed={bboxFiltersCollapsed}
                  onToggle={() => setBboxFiltersCollapsed((current) => !current)}
                >
                  <div className="space-y-4">
                    <p className="text-xs text-slate-500">
                      Width and height ranges are always available. Leave both sliders at their full span to include every box.
                    </p>
                    <RangeFilterControl title="Width" range={bboxWidthRange} limit={bboxWidthLimit} onChange={setBboxWidthRange} />
                    <RangeFilterControl
                      title="Height"
                      range={bboxHeightRange}
                      limit={bboxHeightLimit}
                      onChange={setBboxHeightRange}
                    />
                  </div>
                </FilterBlock>
                <FilterBlock
                  title="Tags"
                  summary={tagFilter.length > 0 ? tagFilter.join(", ") : (imageStats?.tags ?? []).length > 0 ? "All tags" : "No tags"}
                  collapsed={tagsFilterCollapsed}
                  onToggle={() => setTagsFilterCollapsed((current) => !current)}
                >
                  <div className="space-y-3">
                    <p className="text-xs text-slate-500">
                      Select tags to limit the gallery. Delete removes that tag from every image and box.
                    </p>
                    {(imageStats?.tags ?? []).length > 0 ? (
                      <div className="max-h-72 space-y-2 overflow-y-auto pr-1">
                        {(imageStats?.tags ?? []).map((tag) => {
                          const selected = tagFilter.includes(tag);
                          return (
                            <div key={tag} className="flex items-center gap-2">
                              <button
                                type="button"
                                className={`min-w-0 flex-1 truncate rounded-xl border px-3 py-2 text-left text-sm ${selected ? "border-cyan-400/60 bg-cyan-400/10 text-cyan-100" : "border-slate-800 bg-slate-950/80 text-slate-300"}`}
                                onClick={() => setTagFilter((current) => current.includes(tag) ? current.filter((value) => value !== tag) : [...current, tag])}
                              >
                                {tag}
                              </button>
                              <button
                                type="button"
                                className="shrink-0 rounded-lg border border-slate-700 px-2 py-2 text-sm text-red-300 hover:border-red-400/50 hover:bg-red-950/40"
                                aria-label={`Delete tag ${tag}`}
                                onClick={() => void deleteTagEverywhere(tag)}
                              >
                                ×
                              </button>
                            </div>
                          );
                        })}
                      </div>
                    ) : (
                      <p className="text-sm text-slate-400">No tags yet. Add one from an open image.</p>
                    )}
                  </div>
                </FilterBlock>
                <div className="flex gap-2">
                  <button
                    type="button"
                    className={`flex-1 rounded-lg border px-3 py-2 text-xs ${galleryUnit === "image" ? "border-cyan-400/50 text-cyan-100" : "border-slate-700 text-slate-300"}`}
                    onClick={() => setGalleryUnit("image")}
                  >
                    Images
                  </button>
                  <button
                    type="button"
                    className={`flex-1 rounded-lg border px-3 py-2 text-xs ${galleryUnit === "object" ? "border-cyan-400/50 text-cyan-100" : "border-slate-700 text-slate-300"}`}
                    onClick={() => setGalleryUnit("object")}
                  >
                    Objects
                  </button>
                </div>
                {imageStats?.blur_max != null ? (
                  <label className="block text-xs text-slate-400">
                    Max blur
                    <input
                      className="input-surface mt-1 w-full px-2 py-1"
                      type="number"
                      onChange={(event) => setQualityFilters((current) => setQualityBound(current, "blur", "lte", event.target.value))}
                    />
                  </label>
                ) : null}
                {imageStats?.brightness_max != null ? (
                  <label className="block text-xs text-slate-400">
                    Min brightness
                    <input
                      className="input-surface mt-1 w-full px-2 py-1"
                      type="number"
                      onChange={(event) => setQualityFilters((current) => setQualityBound(current, "brightness", "gte", event.target.value))}
                    />
                  </label>
                ) : null}
                {(imageStats?.attributes ?? []).map((attribute) => (
                  <div key={attribute.key} className="space-y-1">
                    <p className="text-[11px] uppercase tracking-[0.14em] text-slate-500">{attribute.key}</p>
                    {attribute.kind === "text" ? (
                      <div className="flex flex-wrap gap-1">
                        {(attribute.values ?? []).map((value) => {
                          const selected = attributeFilters.some((filter) => filter.field === `attr.${attribute.key}` && filter.value === value);
                          return (
                            <button
                              key={value}
                              type="button"
                              className={`rounded-full border px-2 py-1 text-xs ${selected ? "border-cyan-400/60 text-cyan-100" : "border-slate-700 text-slate-300"}`}
                              onClick={() => setAttributeFilters((current) => toggleAttributeValue(current, attribute.key, value))}
                            >
                              {value}
                            </button>
                          );
                        })}
                      </div>
                    ) : (
                      <div className="flex gap-2">
                        <input
                          className="input-surface w-full px-2 py-1 text-xs"
                          type="number"
                          placeholder={String(attribute.min ?? "min")}
                          onChange={(event) => setAttributeFilters((current) => setAttributeBound(current, attribute.key, "gte", event.target.value))}
                        />
                        <input
                          className="input-surface w-full px-2 py-1 text-xs"
                          type="number"
                          placeholder={String(attribute.max ?? "max")}
                          onChange={(event) => setAttributeFilters((current) => setAttributeBound(current, attribute.key, "lte", event.target.value))}
                        />
                      </div>
                    )}
                  </div>
                ))}
                <div className="flex flex-wrap gap-2">
                  {similarity ? (
                    <button type="button" className="text-xs text-cyan-200" onClick={() => setSimilarity(null)}>
                      Clear similar
                    </button>
                  ) : null}
                  <button
                    type="button"
                    className="text-xs text-slate-300"
                    onClick={() => {
                      if (!datasetId) {
                        return;
                      }
                      void api.duplicatesVisual(datasetId).then((groups) => {
                        showIdGroup(groups.flatMap((group) => group.image_ids), "No duplicate images yet. Score images to fill perceptual hashes.");
                      }).catch((error) => setMessage(String(error)));
                    }}
                  >
                    Show duplicates
                  </button>
                  <button
                    type="button"
                    className="text-xs text-slate-300"
                    onClick={() => {
                      if (!datasetId) {
                        return;
                      }
                      void api.splitLeaks(datasetId).then((leaks) => {
                        showIdGroup(leaks.flatMap((leak) => leak.image_ids), "No split leaks in the current embedding.");
                      }).catch((error) => setMessage(String(error)));
                    }}
                  >
                    Split leaks
                  </button>
                  <button
                    type="button"
                    className="text-xs text-slate-300"
                    onClick={() => {
                      if (!datasetId) {
                        return;
                      }
                      void api.scoreQuality(datasetId).then(async (task) => {
                        let status = task;
                        while (status.state === "queued" || status.state === "running") {
                          await new Promise((resolve) => window.setTimeout(resolve, 800));
                          status = await api.taskStatus(status.task_id);
                        }
                        if (status.state === "failed") {
                          setMessage(status.message || "Image scoring failed");
                          return;
                        }
                        setImageStats(await api.imageStats(datasetId));
                        setMessage("Blur and brightness are ready to filter");
                      }).catch((error) => setMessage(String(error)));
                    }}
                  >
                    Score images
                  </button>
                </div>
              </div>
            ) : null}
          </section>

          <section className="card p-4">
            <button
              type="button"
              className="collapse-toggle"
              onClick={() => setPredictionsCollapsed((current) => !current)}
            >
              <div className="min-w-0 flex-1">
                <h2 className="panel-title text-sm font-semibold">Predictions</h2>
                <p className="mt-1 truncate text-sm text-slate-400" title={predictionsSummary}>
                  {predictionsSummary}
                </p>
              </div>
              <ChevronButton collapsed={predictionsCollapsed} />
            </button>
            {!predictionsCollapsed ? (
              <PredictionPanel
                runs={predictionRuns}
                settings={predictionSettings}
                classNames={predictionClassNames}
                widthLimit={bboxWidthLimit}
                heightLimit={bboxHeightLimit}
                path={predictionPath}
                datasetPath={activeDataset?.source_uri ?? ""}
                name={predictionName}
                busy={predictionBusy}
                loadTask={predictionTask}
                onPathChange={setPredictionPath}
                onNameChange={setPredictionName}
                onLoad={() => void loadPredictionFile()}
                onSettingsChange={setPredictionSettings}
                onDelete={(runId) => void deletePrediction(runId)}
                onEmbed={() => void embedFailureCrops()}
                embedTask={embeddingJob === "crops" ? embeddingTaskStatus : null}
              />
            ) : null}
          </section>

          <section className="card p-4">
            <button
              type="button"
              className="collapse-toggle"
              onClick={() => setEmbeddingsCollapsed((current) => !current)}
            >
              <div className="min-w-0 flex-1">
                <h2 className="panel-title text-sm font-semibold">Embeddings</h2>
                <p className="mt-1 text-sm text-slate-400">{embeddingsSummary}</p>
              </div>
              <ChevronButton collapsed={embeddingsCollapsed} />
            </button>
            {!embeddingsCollapsed ? (
              <>
                <EmbeddingRunSelect
                  runs={embeddingRuns}
                  savedViews={savedViews}
                  activeRunId={activeEmbeddingRunId}
                  loadingRunId={embeddingLoadingRunId}
                  onOpen={(runId) => void showEmbeddingRun(runId)}
                  onClose={closeEmbeddingView}
                  onShowView={showEmbeddingRunView}
                  onRename={(runId, name) => void renameEmbeddingRun(runId, name)}
                  onDelete={(run) => void deleteEmbeddingRun(run)}
                />
                <div className="mt-4 flex flex-col gap-2">
                  <button
                    className="action-button-secondary px-3 py-2 text-sm font-medium disabled:opacity-50"
                    onClick={runEmbeddings}
                    disabled={isEmbeddingsRunning}
                  >
                    {isEmbeddingsRunning ? "Computing Embeddings..." : "Compute View Embeddings"}
                  </button>
                </div>
                {embeddingTaskStatus && embeddingTaskStatus.state !== "done" ? (
                  <EmbeddingTaskProgress
                    state={embeddingTaskStatus.state}
                    progress={embeddingTaskStatus.progress}
                    completed={embeddingTaskStatus.completed}
                    total={embeddingTaskStatus.total}
                    message={embeddingTaskStatus.message}
                  />
                ) : null}
                {message ? <p className="mt-3 text-sm text-cyan-200">{message}</p> : null}
                {activeDataset ? (
                  <p className="mt-3 text-xs uppercase tracking-[0.2em] text-slate-500">Active dataset: {activeDataset.name}</p>
                ) : null}
              </>
            ) : null}
          </section>
        </aside>
        <SidebarResizeHandle workspaceRef={workspaceRef} width={sidebarWidth} onWidthChange={updateSidebarWidth} />

        <div className="min-w-0 space-y-4 xl:min-h-0 xl:overflow-y-auto xl:pr-1">
          {showViewProgress && viewTask && viewTask.state !== "done" ? (
            <MetricProgress task={viewTask} title="Loading view" />
          ) : null}
          <section>
            <StatsPanels
              view={showEmbeddingGallery ? embeddingGallery ?? statsView ?? view : statsView ?? view}
              updating={loading && !showEmbeddingGallery}
              selectedClasses={classFilter}
              onClassToggle={toggleClassFilter}
              onClearClassSelection={() => setClassFilter([])}
              objectCountFilter={objectCountFilter}
              onObjectCountToggle={setObjectCountFilter}
              onClearObjectCount={() => setObjectCountFilter(null)}
              embedded
              showImageMetrics={false}
            />
          </section>
          {metricTask && metricTask.state !== "done" ? <MetricProgress task={metricTask} pinned={false} /> : null}
          {predictionSummary && predictionSettings.activeRunId ? (
            <PredictionCharts
              summary={predictionSummary}
              colors={predictionColors}
              activeRunId={predictionSettings.activeRunId}
              onClassSelect={(className) => setPredictionSettings((current) => ({ ...current, classes: [className] }))}
              onScoreSelect={(score) => setPredictionSettings((current) => ({ ...current, scoreThreshold: score }))}
              onBinSelect={(scoreBin) => setPredictionSettings((current) => ({ ...current, scoreBin }))}
              selectedConfusion={
                predictionSettings.confusionGt && predictionSettings.confusionPred
                  ? { gt: predictionSettings.confusionGt, pred: predictionSettings.confusionPred }
                  : null
              }
              selectedSizeLabel={predictionSettings.minSide == null ? null : sizeBinLabel(predictionSettings.minSide, predictionSettings.maxSide)}
              onConfusionSelect={(gtClass, predClass) => setPredictionSettings((current) => {
                const same = current.confusionGt === gtClass && current.confusionPred === predClass;
                return { ...current, confusionGt: same ? null : gtClass, confusionPred: same ? null : predClass };
              })}
              onSizeBinSelect={(low, high) => setPredictionSettings((current) => {
                const same = current.minSide === low && current.maxSide === high;
                return { ...current, minSide: same ? null : low, maxSide: same ? null : high };
              })}
            />
          ) : null}
          <section>
            {projection.length > 0 ? (
              <EmbeddingMap
                points={projection}
                images={view?.images ?? []}
                selectedEntityIds={embeddingSelection}
                onSelectionChange={(ids) => {
                  setEmbeddingSelection(ids);
                  if (ids.length > 0) {
                    setSimilarity(null);
                  }
                }}
                onSimilar={showSimilar}
                method={projectionMethod}
                onMethodChange={(method) => {
                  setProjectionMethod(method);
                  if (activeEmbeddingRunId) {
                    projectionMethodRef.current = method;
                    void showEmbeddingRun(activeEmbeddingRunId);
                  }
                }}
                caption={activeEmbeddingRun ? formatEmbeddingRunCaption(activeEmbeddingRun, savedViews) : null}
              />
            ) : embeddingLoadingRunId ? (
              <div className="card p-4 text-sm text-slate-400">Loading saved embedding...</div>
            ) : null}
          </section>

          <section className="space-y-4">
            {similarity ? (
              <div className="card flex flex-wrap items-center justify-between gap-3 p-4">
                <div>
                  <p className="text-sm font-medium text-slate-100">Similar images</p>
                  <p className="mt-1 text-sm text-slate-400">
                    The gallery is the {similarity.limit} images nearest to the one you chose, ranked by the open embedding.
                  </p>
                </div>
                <button
                  type="button"
                  className="action-button-secondary px-3 py-2 text-sm font-medium"
                  onClick={() => setSimilarity(null)}
                >
                  Back to the current filters
                </button>
              </div>
            ) : null}
            <Board
              view={showEmbeddingGallery ? embeddingGallery : view}
              loading={showEmbeddingGallery ? embeddingGalleryLoading : loading}
              optimistic={!showEmbeddingGallery && viewOptimistic}
              density={density}
              loadingMore={loadingMore}
              onLoadMore={() => void loadMoreImages()}
              showGroundTruth={predictionSettings.showGroundTruth}
              showPredictions={predictionSettings.showPredictions}
              colorByError={predictionSettings.colorByError}
              showScores={predictionSettings.showScores}
              boxOutcomes={predictionSettings.boxOutcomes}
              activeRunId={predictionSettings.activeRunId}
              runColors={predictionColors}
              onSimilar={showSimilar}
              similarReady={activeEmbeddingRunId != null}
              availableTags={imageStats?.tags ?? []}
              onTag={(imageId, annotationId, tag, action) => void changeTag(imageId, annotationId, tag, action)}
            />
          </section>
        </div>
      </div>
    </main>
  );
}

function SidebarResizeHandle({
  workspaceRef,
  width,
  onWidthChange
}: {
  workspaceRef: RefObject<HTMLDivElement | null>;
  width: number;
  onWidthChange: (width: number) => void;
}) {
  function onPointerDown(event: ReactPointerEvent<HTMLDivElement>) {
    if (event.button !== 0) {
      return;
    }
    event.preventDefault();
    const handle = event.currentTarget;
    const startX = event.clientX;
    const startWidth = width;
    handle.classList.add("is-dragging");
    document.body.classList.add("sidebar-resizing");
    try {
      handle.setPointerCapture(event.pointerId);
    } catch {
      // Pointer capture is unavailable for synthetic events.
    }

    function finish(clientX: number) {
      handle.classList.remove("is-dragging");
      document.body.classList.remove("sidebar-resizing");
      onWidthChange(startWidth + clientX - startX);
    }

    function onMove(ev: PointerEvent) {
      const next = clampSidebarWidth(startWidth + ev.clientX - startX);
      workspaceRef.current?.style.setProperty("--sidebar-width", `${next}px`);
      handle.setAttribute("aria-valuenow", String(next));
    }

    function onUp(ev: PointerEvent) {
      handle.removeEventListener("pointermove", onMove);
      handle.removeEventListener("pointerup", onUp);
      handle.removeEventListener("pointercancel", onUp);
      finish(ev.clientX);
    }

    handle.addEventListener("pointermove", onMove);
    handle.addEventListener("pointerup", onUp);
    handle.addEventListener("pointercancel", onUp);
  }

  function onKeyDown(event: ReactKeyboardEvent<HTMLDivElement>) {
    const step = event.shiftKey ? 40 : 16;
    if (event.key === "ArrowLeft") {
      event.preventDefault();
      onWidthChange(width - step);
    } else if (event.key === "ArrowRight") {
      event.preventDefault();
      onWidthChange(width + step);
    } else if (event.key === "Home") {
      event.preventDefault();
      onWidthChange(SIDEBAR_MIN_WIDTH);
    } else if (event.key === "End") {
      event.preventDefault();
      onWidthChange(SIDEBAR_MAX_WIDTH);
    }
  }

  return (
    <div
      role="separator"
      aria-orientation="vertical"
      aria-label="Resize controls"
      aria-valuemin={SIDEBAR_MIN_WIDTH}
      aria-valuemax={SIDEBAR_MAX_WIDTH}
      aria-valuenow={width}
      tabIndex={0}
      className="sidebar-resize"
      onPointerDown={onPointerDown}
      onKeyDown={onKeyDown}
    />
  );
}

function DensityToggle({
  density,
  onChange
}: {
  density: GalleryDensity;
  onChange: (density: GalleryDensity) => void;
}) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-1">
      <div className="grid grid-cols-2 gap-1">
        <button
          type="button"
          className={`rounded-lg px-3 py-1.5 text-xs font-medium uppercase tracking-[0.14em] ${
            density === "compact" ? "bg-cyan-500/15 text-cyan-200" : "text-slate-500"
          }`}
          onClick={() => onChange("compact")}
        >
          Dense Grid
        </button>
        <button
          type="button"
          className={`rounded-lg px-3 py-1.5 text-xs font-medium uppercase tracking-[0.14em] ${
            density === "comfortable" ? "bg-emerald-500/15 text-emerald-200" : "text-slate-500"
          }`}
          onClick={() => onChange("comfortable")}
        >
          Large Viewer
        </button>
      </div>
    </div>
  );
}

function ViewPanel({
  title,
  datasetName,
  savedViewName,
  summaryParts,
  imageCount,
  annotationCount,
  statusLabel,
  avgWidth,
  avgHeight,
  avgAspectRatio,
  embeddingSelectionCount,
  collapsed,
  savedViews,
  selectedSavedViewId,
  savedViewsDisabled,
  savedViewsLoading,
  onToggle,
  onSavedViewChange,
  onReloadView,
  onClearEmbeddingFocus,
  onExportCurrentView,
  onResetToFullDatasetView,
  onSaveCurrentView,
  onUpdateSavedView,
  onRenameSavedView,
  onDeleteSavedView
}: {
  title: string;
  datasetName: string | null;
  savedViewName: string | null;
  summaryParts: string[];
  imageCount: number;
  annotationCount: number;
  statusLabel: string;
  avgWidth: number;
  avgHeight: number;
  avgAspectRatio: number;
  embeddingSelectionCount: number;
  collapsed: boolean;
  savedViews: SavedView[];
  selectedSavedViewId: string;
  savedViewsDisabled: boolean;
  savedViewsLoading: boolean;
  onToggle: () => void;
  onSavedViewChange: (savedViewId: string) => void;
  onReloadView: () => void;
  onClearEmbeddingFocus: () => void;
  onExportCurrentView: () => void;
  onResetToFullDatasetView: () => void;
  onSaveCurrentView: () => void;
  onUpdateSavedView?: () => void;
  onRenameSavedView?: () => void;
  onDeleteSavedView?: () => void;
}) {
  return (
    <section className="card p-4">
      <button
        type="button"
        className="collapse-toggle"
        onClick={onToggle}
      >
        <div className="min-w-0 flex-1">
          <h2 className="panel-title text-sm font-semibold">View</h2>
          <p className="mt-1 text-sm text-slate-400">
            Counts, saved views, and view actions.
          </p>
        </div>
        <ChevronButton collapsed={collapsed} />
      </button>
      {!collapsed ? (
        <div className="mt-4 space-y-3">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-[11px] font-medium uppercase tracking-[0.2em] text-emerald-200">
              {title}
            </span>
            {datasetName ? (
              <span className="rounded-full border border-slate-700 bg-slate-900/80 px-3 py-1 text-[11px] uppercase tracking-[0.18em] text-slate-400">
                {datasetName}
              </span>
            ) : null}
            {savedViewName ? (
              <span className="rounded-full border border-cyan-500/30 bg-cyan-500/10 px-3 py-1 text-[11px] uppercase tracking-[0.18em] text-cyan-200">
                Saved: {savedViewName}
              </span>
            ) : null}
            {statusLabel === "Loading view" ? (
              <span className="rounded-full border border-amber-500/30 bg-amber-500/10 px-3 py-1 text-[11px] uppercase tracking-[0.18em] text-amber-200">
                Updating View
              </span>
            ) : null}
            {embeddingSelectionCount > 0 ? (
              <span className="rounded-full border border-cyan-500/30 bg-cyan-500/10 px-3 py-1 text-[11px] uppercase tracking-[0.18em] text-cyan-200">
                Gallery focus: {embeddingSelectionCount} selected
              </span>
            ) : null}
          </div>
          {summaryParts.length > 0 ? (
            <div className="mt-1.5 flex flex-wrap gap-1.5">
              {summaryParts.map((part) => (
                <span
                  key={part}
                  className="rounded-full border border-slate-700 bg-slate-900/80 px-2.5 py-0.5 text-[11px] text-slate-300"
                >
                  {part}
                </span>
              ))}
            </div>
          ) : null}
          <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-3">
            <dl className="space-y-2 text-sm">
              <CompactStatRow label="Images in view" value={String(imageCount)} accentClassName="text-slate-100" />
              <CompactStatRow label="Annotations" value={String(annotationCount)} accentClassName="text-cyan-200" />
              <CompactStatRow
                label="Gallery focus"
                value={embeddingSelectionCount > 0 ? String(embeddingSelectionCount) : "Off"}
                accentClassName="text-violet-200"
              />
              <CompactStatRow label="Status" value={statusLabel} accentClassName="text-emerald-200" />
              <CompactStatRow label="Avg width" value={avgWidth.toFixed(0)} />
              <CompactStatRow label="Avg height" value={avgHeight.toFixed(0)} />
              <CompactStatRow label="Aspect ratio" value={avgAspectRatio.toFixed(2)} />
            </dl>
          </div>
          <select
            className="input-surface w-full px-3 py-2"
            value={selectedSavedViewId}
            onChange={(event) => onSavedViewChange(event.target.value)}
            disabled={savedViewsDisabled}
          >
            <option value="">{savedViewsLoading ? "Loading saved views..." : "Custom / unsaved view"}</option>
            {savedViews.map((savedView) => (
              <option key={savedView.id} value={savedView.id}>
                {savedView.name}
              </option>
            ))}
          </select>
          <div className="flex flex-col gap-2">
            <button className="action-button w-full px-3 py-2 text-sm font-medium" onClick={onReloadView}>
              Reload Current View
            </button>
            <button className="action-button-secondary px-3 py-2 text-sm font-medium" onClick={onSaveCurrentView}>
              Save Current View
            </button>
            {onUpdateSavedView ? (
              <button className="action-button-secondary px-3 py-2 text-sm font-medium" onClick={onUpdateSavedView}>
                Update Saved View
              </button>
            ) : null}
            {onRenameSavedView ? (
              <button className="action-button-secondary px-3 py-2 text-sm font-medium" onClick={onRenameSavedView}>
                Rename Saved View
              </button>
            ) : null}
            {onDeleteSavedView ? (
              <button className="action-button-secondary px-3 py-2 text-sm font-medium" onClick={onDeleteSavedView}>
                Delete Saved View
              </button>
            ) : null}
            <button className="action-button-secondary px-3 py-2 text-sm font-medium" onClick={onExportCurrentView}>
              Export Current View (COCO)
            </button>
            <button className="action-button px-3 py-2 text-sm font-medium" onClick={onResetToFullDatasetView}>
              Reset to Full Dataset View
            </button>
            {embeddingSelectionCount > 0 ? (
              <button
                type="button"
                className="action-button-secondary px-3 py-2 text-sm font-medium"
                onClick={onClearEmbeddingFocus}
              >
                Clear Embedding Focus
              </button>
            ) : null}
          </div>
        </div>
      ) : null}
    </section>
  );
}

function CompactStatRow({
  label,
  value,
  accentClassName = "text-slate-200"
}: {
  label: string;
  value: string;
  accentClassName?: string;
}) {
  return (
    <div className="flex items-center justify-between gap-3">
      <dt className="text-[11px] uppercase tracking-[0.18em] text-slate-500">{label}</dt>
      <dd className={`text-sm font-medium ${accentClassName}`}>{value}</dd>
    </div>
  );
}

function EmbeddingRunSelect({
  runs,
  savedViews,
  activeRunId,
  loadingRunId,
  onOpen,
  onClose,
  onShowView,
  onRename,
  onDelete
}: {
  runs: RunRecord[];
  savedViews: SavedView[];
  activeRunId: string | null;
  loadingRunId: string | null;
  onOpen: (runId: string) => void;
  onClose: () => void;
  onShowView: (run: RunRecord) => void;
  onRename: (runId: string, name: string) => void;
  onDelete: (run: RunRecord) => void;
}) {
  const activeRun = runs.find((run) => run.id === activeRunId) ?? null;
  const storedName = activeRun ? embeddingRunName(activeRun) : "";
  const [nameDraft, setNameDraft] = useState(storedName);
  const [draftRunId, setDraftRunId] = useState(activeRunId);
  const [menuOpen, setMenuOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  if (draftRunId !== activeRunId) {
    setDraftRunId(activeRunId);
    setNameDraft(storedName);
  }
  if (menuOpen && runs.length === 0) {
    setMenuOpen(false);
  }
  useEffect(() => {
    if (!menuOpen) {
      return;
    }
    function closeOnOutside(event: MouseEvent) {
      if (!menuRef.current?.contains(event.target as Node)) {
        setMenuOpen(false);
      }
    }
    function closeOnEscape(event: KeyboardEvent) {
      if (event.key === "Escape") {
        setMenuOpen(false);
      }
    }
    document.addEventListener("mousedown", closeOnOutside);
    document.addEventListener("keydown", closeOnEscape);
    listRef.current?.scrollIntoView({ block: "nearest" });
    return () => {
      document.removeEventListener("mousedown", closeOnOutside);
      document.removeEventListener("keydown", closeOnEscape);
    };
  }, [menuOpen]);
  const trimmedDraft = nameDraft.trim();
  const nameIsCurrent = trimmedDraft === storedName;
  function saveName() {
    if (!activeRun || nameIsCurrent) {
      return;
    }
    setNameDraft(trimmedDraft);
    onRename(activeRun.id, trimmedDraft);
  }
  const menuLabel = activeRun
    ? formatEmbeddingRunCaption(activeRun, savedViews)
    : runs.length === 0
      ? "No saved embeddings"
      : "No Embedding";
  return (
    <div className="mt-4 space-y-2">
      <div className="text-xs text-slate-400" ref={menuRef}>
        Load embeddings
        <div className="mt-1">
          <button
            type="button"
            className="input-surface flex w-full items-center justify-between gap-2 px-3 py-2 text-left text-sm disabled:opacity-50"
            disabled={runs.length === 0 || loadingRunId !== null}
            aria-expanded={menuOpen}
            aria-haspopup="listbox"
            onClick={() => setMenuOpen((current) => !current)}
          >
            <span className="min-w-0 truncate">{menuLabel}</span>
            <span aria-hidden="true" className="shrink-0 text-slate-500">
              ▾
            </span>
          </button>
          {menuOpen ? (
            <div
              ref={listRef}
              role="listbox"
              className="mt-1 max-h-72 w-full overflow-auto rounded-xl border border-slate-700 bg-slate-950 py-1 shadow-xl"
            >
              <button
                type="button"
                role="option"
                aria-selected={activeRunId === null}
                className={`w-full px-3 py-2 text-left text-sm hover:bg-slate-800 ${
                  activeRunId === null ? "text-cyan-200" : "text-slate-200"
                }`}
                onClick={() => {
                  setMenuOpen(false);
                  if (activeRunId !== null) {
                    onClose();
                  }
                }}
              >
                No Embedding
              </button>
              {runs.map((run) => {
                const caption = formatEmbeddingRunCaption(run, savedViews);
                const selected = run.id === activeRunId;
                return (
                  <div key={run.id} role="option" aria-selected={selected} className="flex items-stretch">
                    <button
                      type="button"
                      className={`min-w-0 flex-1 px-3 py-2 text-left text-sm hover:bg-slate-800 ${
                        selected ? "text-cyan-200" : "text-slate-200"
                      }`}
                      onClick={() => {
                        setMenuOpen(false);
                        onOpen(run.id);
                      }}
                    >
                      <span className="block truncate">
                        {caption}
                        {run.id === loadingRunId ? " · Loading..." : ""}
                      </span>
                    </button>
                    <button
                      type="button"
                      className="shrink-0 px-3 text-base font-semibold leading-none text-red-500 hover:bg-red-950/50 hover:text-red-400"
                      aria-label={`Delete ${caption}`}
                      onClick={() => onDelete(run)}
                    >
                      ×
                    </button>
                  </div>
                );
              })}
            </div>
          ) : null}
        </div>
      </div>
      {activeRun ? (
        <div className="flex gap-2">
          <input
            className="input-surface min-w-0 flex-1 px-3 py-2 text-sm"
            placeholder="Optional name"
            value={nameDraft}
            onChange={(event) => setNameDraft(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter") {
                saveName();
              }
            }}
          />
          <button
            type="button"
            className="action-button-secondary shrink-0 px-3 py-2 text-sm font-medium disabled:opacity-50"
            disabled={nameIsCurrent}
            onClick={saveName}
          >
            Save view as
          </button>
        </div>
      ) : null}
      {activeRun?.view_spec ? (
        <button type="button" className="text-xs text-cyan-200" onClick={() => onShowView(activeRun)}>
          Show this view
        </button>
      ) : null}
    </div>
  );
}

function embeddingRunName(run: RunRecord): string {
  const value = run.config.name;
  return typeof value === "string" ? value.trim() : "";
}

function embeddingRunKind(run: RunRecord): string {
  if (run.config.failure_crops === true || run.config.mode === "crop") {
    return "Failure crops";
  }
  return "View embeddings";
}

function embeddingRunCount(run: RunRecord): string {
  const crops = run.config.crop_count;
  const images = run.config.image_count;
  if ((run.config.failure_crops === true || run.config.mode === "crop") && typeof crops === "number") {
    return `${crops.toLocaleString()} crops`;
  }
  if (typeof images === "number") {
    return `${images.toLocaleString()} images`;
  }
  return "";
}

function embeddingRunViewLabel(run: RunRecord, savedViews: SavedView[]): string {
  if (run.saved_view_id) {
    const savedView = savedViews.find((candidate) => candidate.id === run.saved_view_id);
    if (savedView) {
      return savedView.name;
    }
  }
  const filters = run.view_spec?.filters ?? [];
  if (filters.length === 0) {
    return "Full dataset";
  }
  return "Custom view";
}

function formatEmbeddingRunCaption(run: RunRecord, savedViews: SavedView[]): string {
  const count = embeddingRunCount(run);
  const detail = [embeddingRunKind(run), embeddingRunViewLabel(run, savedViews), formatEmbeddingRunTime(run.created_at), count]
    .filter((part) => part.length > 0)
    .join(" · ");
  const name = embeddingRunName(run);
  return name ? `${name} · ${detail}` : detail;
}

function formatEmbeddingRunTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return iso;
  }
  return date.toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

function EmbeddingTaskProgress({
  state,
  progress,
  completed,
  total,
  message
}: {
  state: "queued" | "running" | "done" | "failed";
  progress: number;
  completed?: number | null;
  total?: number | null;
  message: string;
}) {
  const counts = embeddingCounts(completed, total, message);
  const fraction = counts ? counts.completed / counts.total : clampProgress(progress);
  const samplesRef = useRef<PaceSample[]>([]);
  const paceKeyRef = useRef("");
  const [now, setNow] = useState(() => Date.now());
  const paceKey = counts ? `${counts.total}:${counts.completed}` : "none";
  if (paceKey !== paceKeyRef.current) {
    paceKeyRef.current = paceKey;
    if (!counts || counts.completed <= 0) {
      samplesRef.current = [];
    } else {
      const last = samplesRef.current[samplesRef.current.length - 1];
      samplesRef.current =
        last && counts.completed > last.completed
          ? [...samplesRef.current, { at: Date.now(), completed: counts.completed }].slice(-40)
          : [{ at: Date.now(), completed: counts.completed }];
    }
  }
  useEffect(() => {
    if (state !== "running") {
      return;
    }
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [state]);
  const progressBarColor =
    state === "failed"
      ? "bg-rose-500"
      : state === "done"
        ? "bg-emerald-500"
        : "bg-cyan-400";
  const label = counts
    ? `${counts.completed.toLocaleString()} / ${counts.total.toLocaleString()}`
    : `${Math.round(clampProgress(progress) * 100)}%`;
  const etaLabel =
    state === "running" && counts
      ? formatTimeLeft(estimateSecondsLeft(samplesRef.current, counts.total, now), counts.completed, counts.total)
      : null;

  return (
    <div className="mt-3 rounded-2xl border border-slate-800 bg-slate-950/80 p-4">
      <div className="mb-2 flex items-center justify-between gap-3">
        <p className="panel-title text-sm font-semibold">Embedding Job</p>
        <div className="text-right">
          <span className="font-mono text-sm tabular-nums text-slate-200">{label}</span>
          {etaLabel ? <p className="mt-1 text-xs tabular-nums text-slate-400">{etaLabel}</p> : null}
        </div>
      </div>
      <div className="h-2 overflow-hidden rounded-full bg-slate-800">
        <div
          className={`h-full rounded-full transition-[width] duration-300 ${progressBarColor}`}
          style={{ width: `${fraction * 100}%` }}
        />
      </div>
      <p className="mt-2 text-sm text-slate-300">{message || "Working..."}</p>
    </div>
  );
}

type PaceSample = { at: number; completed: number };

function estimateSecondsLeft(samples: PaceSample[], total: number, now: number): number | null {
  const measured = samples.filter((sample) => sample.completed > 0);
  if (measured.length < 2) {
    return null;
  }
  const latest = measured[measured.length - 1];
  const recent = measured.filter((sample) => latest.at - sample.at <= 30_000 && latest.at - sample.at > 0);
  const earlier = recent.length > 0 ? recent[0] : measured[0];
  if (latest.completed <= earlier.completed || latest.at <= earlier.at) {
    return null;
  }
  const imagesPerSecond = (latest.completed - earlier.completed) / ((latest.at - earlier.at) / 1000);
  if (imagesPerSecond <= 0) {
    return null;
  }
  const remainingImages = Math.max(0, total - latest.completed);
  return remainingImages / imagesPerSecond - (now - latest.at) / 1000;
}

function formatTimeLeft(seconds: number | null, completed: number, total: number): string {
  if (completed >= total) {
    return "Finishing…";
  }
  if (seconds === null) {
    return "Estimating time left…";
  }
  if (seconds < 5) {
    return "Less than a minute left";
  }
  const remaining = Math.round(seconds);
  if (remaining < 60) {
    return `About ${remaining}s left`;
  }
  const minutes = Math.round(remaining / 60);
  if (minutes < 60) {
    return minutes === 1 ? "About 1 min left" : `About ${minutes} min left`;
  }
  const hours = Math.floor(minutes / 60);
  const restMinutes = minutes % 60;
  if (restMinutes === 0) {
    return hours === 1 ? "About 1 h left" : `About ${hours} h left`;
  }
  return `About ${hours} h ${restMinutes} min left`;
}

function embeddingCounts(
  completed: number | null | undefined,
  total: number | null | undefined,
  message: string
): { completed: number; total: number } | null {
  if (typeof completed === "number" && typeof total === "number" && total > 0) {
    return { completed, total };
  }
  const match = message.match(/(\d[\d,]*)\s+of\s+(\d[\d,]*)/);
  if (!match) {
    return null;
  }
  const parsedCompleted = Number(match[1].replaceAll(",", ""));
  const parsedTotal = Number(match[2].replaceAll(",", ""));
  if (!Number.isFinite(parsedCompleted) || !Number.isFinite(parsedTotal) || parsedTotal <= 0) {
    return null;
  }
  return { completed: parsedCompleted, total: parsedTotal };
}

function clampProgress(progress: number): number {
  if (!Number.isFinite(progress)) {
    return 0;
  }
  return Math.min(1, Math.max(0, progress));
}

function FilterBlock({
  title,
  summary,
  collapsed,
  onToggle,
  children
}: {
  title: string;
  summary: string;
  collapsed: boolean;
  onToggle: () => void;
  children: ReactNode;
}) {
  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-950/80 p-4">
      <button type="button" className="collapse-toggle" onClick={onToggle}>
        <div className="min-w-0 flex-1">
          <p className="panel-title text-sm font-semibold">{title}</p>
          <p className="mt-1 truncate text-xs text-slate-500">{summary}</p>
        </div>
        <ChevronButton collapsed={collapsed} />
      </button>
      {!collapsed ? <div className="mt-4">{children}</div> : null}
    </div>
  );
}

function ChevronButton({ collapsed }: { collapsed: boolean }) {
  return (
    <span
      className={`collapse-chevron ${collapsed ? "" : "rotate-90"}`}
      aria-hidden="true"
    >
      <svg viewBox="0 0 20 20" className="h-4 w-4 fill-current">
        <path d="M7.2 4.4 12.8 10l-5.6 5.6-1.4-1.4L10 10 5.8 5.8z" />
      </svg>
    </span>
  );
}

function RangeFilterControl({
  title,
  range,
  limit,
  onChange
}: {
  title: string;
  range: RangeFilterState;
  limit: number;
  onChange: (range: RangeFilterState) => void;
}) {
  const safeLimit = Math.max(1, limit);
  const minPercent = (range.min / safeLimit) * 100;
  const maxPercent = (range.max / safeLimit) * 100;

  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-950/80 p-4">
      <div className="mb-3">
        <p className="panel-title text-sm font-semibold">{title}</p>
        <p className="mt-1 text-xs text-slate-500">Use one dual-handle range to constrain minimum and maximum side length.</p>
      </div>
      <div className="space-y-3">
        <div className="grid grid-cols-2 gap-3 text-xs uppercase tracking-[0.18em] text-slate-500">
          <div>Min {range.min}px</div>
          <div className="text-right">Max {range.max}px</div>
        </div>
        <div className="range-slider">
          <div className="range-slider__track" />
          <div
            className="range-slider__active"
            style={{
              left: `${minPercent}%`,
              width: `${Math.max(maxPercent - minPercent, 0)}%`
            }}
          />
          <input
            className="range-slider__input"
            type="range"
            min={0}
            max={safeLimit}
            step={1}
            value={range.min}
            onChange={(e) =>
              onChange({
                min: Math.min(Number(e.target.value), range.max),
                max: range.max
              })
            }
          />
          <input
            className="range-slider__input"
            type="range"
            min={0}
            max={safeLimit}
            step={1}
            value={range.max}
            onChange={(e) =>
              onChange({
                min: range.min,
                max: Math.max(Number(e.target.value), range.min)
              })
            }
          />
        </div>
      </div>
    </div>
  );
}

function clampRange(range: RangeFilterState, limit: number): RangeFilterState {
  const safeLimit = Math.max(1, limit);
  const min = Math.max(0, Math.min(range.min, safeLimit));
  const max = Math.max(min, Math.min(range.max || safeLimit, safeLimit));
  return { min, max };
}

function buildCurrentFilters(
  directoryFilter: string[],
  classFilter: string[],
  objectCountFilter: ObjectCountFilter | null,
  bboxWidthRange: RangeFilterState,
  bboxWidthLimit: number,
  bboxHeightRange: RangeFilterState,
  bboxHeightLimit: number,
  tagFilter: string[],
  attributeFilters: ViewFilter[],
  imageIdFilter: number[] | null
): ViewFilter[] {
  const nextFilters: ViewFilter[] = [];
  if (directoryFilter.length === 1) {
    nextFilters.push({ field: "directory", operator: "eq", value: directoryFilter[0] });
  } else if (directoryFilter.length > 1) {
    nextFilters.push({ field: "directory", operator: "in", value: directoryFilter });
  }
  if (classFilter.length === 1) {
    nextFilters.push({ field: "class", operator: "eq", value: classFilter[0] });
  } else if (classFilter.length > 1) {
    nextFilters.push({ field: "class", operator: "in", value: classFilter });
  }
  if (objectCountFilter) {
    nextFilters.push({ field: "object_count", operator: "gte", value: objectCountFilter.min });
    nextFilters.push({ field: "object_count", operator: "lte", value: objectCountFilter.max });
  }
  if (!isFullRange(bboxWidthRange, bboxWidthLimit)) {
    nextFilters.push({ field: "bbox_width", operator: "gte", value: bboxWidthRange.min });
    nextFilters.push({ field: "bbox_width", operator: "lte", value: bboxWidthRange.max });
  }
  if (!isFullRange(bboxHeightRange, bboxHeightLimit)) {
    nextFilters.push({ field: "bbox_height", operator: "gte", value: bboxHeightRange.min });
    nextFilters.push({ field: "bbox_height", operator: "lte", value: bboxHeightRange.max });
  }
  if (tagFilter.length === 1) {
    nextFilters.push({ field: "tag", operator: "eq", value: tagFilter[0] });
  } else if (tagFilter.length > 1) {
    nextFilters.push({ field: "tag", operator: "in", value: tagFilter });
  }
  nextFilters.push(...attributeFilters);
  if (imageIdFilter && imageIdFilter.length > 0) {
    nextFilters.push({ field: "id", operator: "in", value: imageIdFilter });
  }
  return nextFilters;
}

function extractTagFilter(filters: ViewFilter[]): string[] {
  const tagFilter = filters.find((filter) => filter.field === "tag");
  if (!tagFilter) {
    return [];
  }
  if (tagFilter.operator === "eq" && typeof tagFilter.value === "string") {
    return [tagFilter.value];
  }
  if (tagFilter.operator === "in" && Array.isArray(tagFilter.value)) {
    return tagFilter.value.filter((value): value is string => typeof value === "string");
  }
  return [];
}

function extractImageIdFilter(filters: ViewFilter[]): number[] | null {
  const idFilter = filters.find((filter) => filter.field === "id" && filter.operator === "in");
  if (!idFilter || !Array.isArray(idFilter.value)) {
    return null;
  }
  const ids = idFilter.value.filter((value): value is number => typeof value === "number");
  return ids.length > 0 ? ids : null;
}

function setQualityBound(filters: ViewFilter[], field: "blur" | "brightness", operator: "gte" | "lte", raw: string): ViewFilter[] {
  const rest = filters.filter((filter) => !(filter.field === field && filter.operator === operator));
  if (raw.trim() === "") {
    return rest;
  }
  const value = Number(raw);
  if (Number.isNaN(value)) {
    return rest;
  }
  return [...rest, { field, operator, value }];
}

function setAttributeBound(filters: ViewFilter[], key: string, operator: "gte" | "lte", raw: string): ViewFilter[] {
  const field = `attr.${key}`;
  const rest = filters.filter((filter) => !(filter.field === field && filter.operator === operator));
  if (raw.trim() === "") {
    return rest;
  }
  const value = Number(raw);
  if (Number.isNaN(value)) {
    return rest;
  }
  return [...rest, { field, operator, value }];
}

function toggleAttributeValue(filters: ViewFilter[], key: string, value: string): ViewFilter[] {
  const field = `attr.${key}`;
  const exists = filters.some((filter) => filter.field === field && filter.value === value);
  if (exists) {
    return filters.filter((filter) => !(filter.field === field && filter.value === value));
  }
  return [...filters, { field, operator: "eq", value }];
}

function retagView(
  view: ViewResult | null,
  imageId: number,
  annotationId: number | null,
  tag: string,
  action: "add" | "remove"
): ViewResult | null {
  if (!view) {
    return view;
  }
  const nextTags = (tags: string[] | undefined) => {
    const current = tags ?? [];
    if (action === "remove") {
      return current.filter((value) => value !== tag);
    }
    return current.includes(tag) ? current : [...current, tag];
  };
  return {
    ...view,
    images: view.images.map((image) => image.id === imageId && annotationId == null ? { ...image, tags: nextTags(image.tags) } : image),
    annotations: view.annotations.map((annotation) => annotation.id === annotationId ? { ...annotation, tags: nextTags(annotation.tags) } : annotation)
  };
}

function stripTag(view: ViewResult | null, tag: string): ViewResult | null {
  if (!view) {
    return view;
  }
  const without = (tags: string[] | undefined) => (tags ?? []).filter((value) => value !== tag);
  return {
    ...view,
    images: view.images.map((image) => ({ ...image, tags: without(image.tags) })),
    annotations: view.annotations.map((annotation) => ({ ...annotation, tags: without(annotation.tags) }))
  };
}

function sizeBinLabel(low: number, high: number | null): string {
  return high == null ? `${Math.round(low)}+` : `${Math.round(low)}-${Math.round(high)}`;
}

function extractDirectoryFilter(filters: ViewFilter[]): string[] {
  const directoryFilter = filters.find((filter) => filter.field === "directory");
  if (!directoryFilter) {
    return [];
  }
  if (directoryFilter.operator === "eq" && typeof directoryFilter.value === "string") {
    return [directoryFilter.value];
  }
  if (directoryFilter.operator === "in" && Array.isArray(directoryFilter.value)) {
    return directoryFilter.value.filter((value): value is string => typeof value === "string");
  }
  return [];
}

function extractObjectCountFilter(filters: ViewFilter[]): ObjectCountFilter | null {
  let min: number | null = null;
  let max: number | null = null;
  for (const filter of filters) {
    if (filter.field !== "object_count" || typeof filter.value !== "number") {
      continue;
    }
    if (filter.operator === "gte") {
      min = filter.value;
    } else if (filter.operator === "lte") {
      max = filter.value;
    } else if (filter.operator === "eq") {
      min = filter.value;
      max = filter.value;
    }
  }
  if (min === null || max === null) {
    return null;
  }
  return { min, max };
}

function extractClassFilter(filters: ViewFilter[]): string[] {
  const classFilter = filters.find((filter) => filter.field === "class");
  if (!classFilter) {
    return [];
  }
  if (classFilter.operator === "eq" && typeof classFilter.value === "string") {
    return [classFilter.value];
  }
  if (classFilter.operator === "in" && Array.isArray(classFilter.value)) {
    return classFilter.value.filter((value): value is string => typeof value === "string");
  }
  return [];
}

function extractRangeFromFilters(filters: ViewFilter[], field: "bbox_width" | "bbox_height", limit: number): RangeFilterState {
  let min = 0;
  let max = Math.max(1, limit);
  for (const filter of filters) {
    if (filter.field !== field || typeof filter.value !== "number") {
      continue;
    }
    if (filter.operator === "gte") {
      min = filter.value;
    } else if (filter.operator === "lte") {
      max = filter.value;
    }
  }
  return clampRange({ min, max }, limit);
}

function areViewSpecsEqual(left: ViewSpec, right: ViewSpec): boolean {
  const withoutGrouping = (spec: ViewSpec) => JSON.stringify({ ...spec, group_by: null });
  return withoutGrouping(left) === withoutGrouping(right);
}

function sessionMillis(value: string | null | undefined): number {
  if (!value) {
    return 0;
  }
  const parsed = Date.parse(value);
  return Number.isNaN(parsed) ? 0 : parsed;
}

function sameView(left: ViewSpec, right: ViewSpec): boolean {
  const normalize = (spec: ViewSpec) => stableJson({
    filters: spec.filters ?? [],
    group_by: spec.group_by ?? null,
    sort_by: spec.sort_by ?? null,
    sort_desc: Boolean(spec.sort_desc),
    unit: spec.unit ?? "image",
    similarity: spec.similarity ?? null
  });
  return normalize(left) === normalize(right);
}

function sameSettings(left: PredictionSettings, right: PredictionSettings): boolean {
  return stableJson(left) === stableJson(right);
}

function stableJson(value: unknown): string {
  return JSON.stringify(sortJson(value));
}

function sortJson(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.map((item) => sortJson(item));
  }
  if (value && typeof value === "object") {
    const entries = Object.entries(value as Record<string, unknown>).sort(([left], [right]) => left.localeCompare(right));
    return Object.fromEntries(entries.map(([key, item]) => [key, sortJson(item)]));
  }
  return value;
}

function appendGalleryPage(current: ViewResult, next: ViewResult): ViewResult {
  const imageIds = new Set(current.images.map((image) => image.id));
  const annotationIds = new Set(current.annotations.map((annotation) => annotation.id));
  return {
    ...current,
    total: next.total,
    total_annotations: next.total_annotations,
    class_distribution: next.class_distribution,
    size_buckets_per_class: next.size_buckets_per_class,
    objects_per_image: next.objects_per_image,
    objects_per_image_mean: next.objects_per_image_mean,
    objects_per_image_median: next.objects_per_image_median,
    box_centers: next.box_centers,
    groups: next.groups,
    avg_width: next.avg_width ?? current.avg_width,
    avg_height: next.avg_height ?? current.avg_height,
    avg_aspect_ratio: next.avg_aspect_ratio ?? current.avg_aspect_ratio,
    images: current.images.concat(next.images.filter((image) => !imageIds.has(image.id))),
    annotations: current.annotations.concat(
      next.annotations.filter((annotation) => !annotationIds.has(annotation.id))
    ),
    predictions: (current.predictions ?? []).concat(
      (next.predictions ?? []).filter((box) => !(current.predictions ?? []).some((existing) => existing.run_id === box.run_id && existing.id === box.id && existing.image_id === box.image_id))
    ),
    gt_matches: (current.gt_matches ?? []).concat(
      (next.gt_matches ?? []).filter((match) => !(current.gt_matches ?? []).some((existing) => existing.annotation_id === match.annotation_id))
    )
  };
}

function emptyEmbeddingGallery(): ViewResult {
  return {
    total: 0,
    total_annotations: 0,
    class_distribution: {},
    size_buckets_per_class: {},
    objects_per_image: [],
    objects_per_image_mean: 0,
    objects_per_image_median: 0,
    box_centers: { columns: 0, rows: 0, counts: [] },
    groups: [],
    images: [],
    annotations: [],
    predictions: [],
    gt_matches: []
  };
}

async function fetchEmbeddingImagePage(
  datasetId: string,
  imageIds: number[],
  predictionFilter: PredictionFilter | null,
  classFilters: ViewFilter[],
  pageNumber: number,
  signal?: AbortSignal
): Promise<ViewResult> {
  const spec: ViewSpec = {
    filters: [{ field: "id", operator: "in", value: imageIds }, ...classFilters],
    group_by: null,
    sort_by: null,
    sort_desc: false,
    page: pageNumber,
    page_size: GALLERY_PAGE_SIZE
  };
  return api.queryView(datasetId, predictionFilter ? { spec, prediction_filter: predictionFilter } : spec, signal);
}

function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}

function mergeEmbeddingGalleryPage(current: ViewResult | null, page: ViewResult): ViewResult {
  const merged = current ? appendGalleryPage(current, page) : page;
  return {
    ...merged,
    total: page.total,
    total_annotations: page.total_annotations
  };
}

function buildEmbeddingRequest(datasetId: string, spec: ViewSpec, savedViewId: string | null) {
  return savedViewId
    ? {
        dataset_id: datasetId,
        model: { provider: "hf", model_id: "openai/clip-vit-base-patch32", mode: "image", batch_size: 32 },
        saved_view_id: savedViewId
      }
    : {
        dataset_id: datasetId,
        model: { provider: "hf", model_id: "openai/clip-vit-base-patch32", mode: "image", batch_size: 32 },
        view: spec
      };
}

function buildExportRequest(spec: ViewSpec, savedViewId: string | null): ViewQueryRequest | ViewSpec {
  if (savedViewId) {
    return { saved_view_id: savedViewId };
  }
  return spec;
}

function extractRunId(result: Record<string, unknown> | null | undefined): string | null {
  if (!result || typeof result !== "object") {
    return null;
  }
  const id = result.id;
  return typeof id === "string" ? id : null;
}

function extractImageCount(result: Record<string, unknown> | null | undefined): number | null {
  if (!result || typeof result !== "object") {
    return null;
  }
  const config = result.config;
  if (config && typeof config === "object" && typeof (config as { image_count?: unknown }).image_count === "number") {
    return (config as { image_count: number }).image_count;
  }
  return null;
}

function formatClassFilterSummary(selectedClasses: string[]): string {
  if (selectedClasses.length === 0) {
    return "All classes";
  }
  if (selectedClasses.length <= 2) {
    return selectedClasses.join(", ");
  }
  return `${selectedClasses.length} classes selected`;
}

function formatDirectoryFilterSummary(selectedDirectories: string[]): string {
  if (selectedDirectories.length === 0) {
    return "All directories";
  }
  if (selectedDirectories.length <= 2) {
    return selectedDirectories.join(", ");
  }
  return `${selectedDirectories.length} directories selected`;
}

function formatBboxFilterSummary(
  bboxWidthRange: RangeFilterState,
  bboxWidthLimit: number,
  bboxHeightRange: RangeFilterState,
  bboxHeightLimit: number
): string {
  const widthFull = isFullRange(bboxWidthRange, bboxWidthLimit);
  const heightFull = isFullRange(bboxHeightRange, bboxHeightLimit);

  if (widthFull && heightFull) {
    return "Full width and height range";
  }

  const parts = [];
  if (!widthFull) {
    parts.push(`W ${bboxWidthRange.min}-${bboxWidthRange.max}px`);
  }
  if (!heightFull) {
    parts.push(`H ${bboxHeightRange.min}-${bboxHeightRange.max}px`);
  }
  return parts.join(" | ");
}

function isFullRange(range: RangeFilterState, limit: number): boolean {
  const safeLimit = Math.max(1, limit);
  return range.min <= 0 && range.max >= safeLimit;
}

const METRIC_TASK_STORAGE_KEY = "datalens-metric-task";

function metricRequestKey(datasetId: string, filter: PredictionFilter, view: ViewSpec): string {
  return JSON.stringify({
    datasetId,
    runIds: filter.visible_run_ids.length > 0 ? filter.visible_run_ids : [filter.active_run_id],
    score: filter.score_threshold,
    iou: filter.iou_threshold,
    ignored: filter.ignored_classes,
    classes: filter.classes,
    minWidth: filter.min_width,
    maxWidth: filter.max_width,
    minHeight: filter.min_height,
    maxHeight: filter.max_height,
    filters: view.filters,
    similarity: view.similarity,
    unit: view.unit
  });
}

function readMetricTask(key: string): string | null {
  try {
    const raw = sessionStorage.getItem(METRIC_TASK_STORAGE_KEY);
    if (!raw) {
      return null;
    }
    const saved = JSON.parse(raw) as { key?: string; taskId?: string };
    return saved.key === key && saved.taskId ? saved.taskId : null;
  } catch {
    return null;
  }
}

function rememberMetricTask(key: string, taskId: string) {
  sessionStorage.setItem(METRIC_TASK_STORAGE_KEY, JSON.stringify({ key, taskId }));
}

function buildPredictionFilter(settings: PredictionSettings, runs: PredictionRun[]): PredictionFilter | null {
  if (!settings.activeRunId || !runs.some((run) => run.id === settings.activeRunId)) {
    return null;
  }
  return {
    active_run_id: settings.activeRunId,
    visible_run_ids: settings.visibleRunIds.length > 0 ? settings.visibleRunIds : [settings.activeRunId],
    score_threshold: settings.scoreThreshold,
    iou_threshold: settings.iouThreshold,
    ignored_classes: settings.ignoredText.split(",").map((value) => value.trim()).filter(Boolean),
    classes: settings.classes,
    max_side: settings.maxSide,
    min_side: settings.minSide,
    min_width: settings.minWidth,
    max_width: settings.maxWidth,
    min_height: settings.minHeight,
    max_height: settings.maxHeight,
    metric: settings.metric,
    percentile: settings.rankEnabled ? settings.percentile : null,
    worst: settings.worst,
    false_alarms: settings.falseAlarms,
    compare_run_id: settings.compareRunId || null,
    score_bin: settings.scoreBin,
    confusion_gt: settings.confusionGt,
    confusion_pred: settings.confusionPred
  };
}

function settingsFromSession(session: PredictionSession): PredictionSettings {
  return {
    ...defaultPredictionSettings(),
    activeRunId: session.active_run_id ?? "",
    visibleRunIds: session.visible_run_ids ?? [],
    scoreThreshold: session.score_threshold,
    iouThreshold: session.iou_threshold,
    ignoredText: (session.ignored_classes ?? ["ignore", "delete_label"]).join(", "),
    classes: session.classes ?? [],
    minWidth: session.min_width ?? null,
    maxWidth: session.max_width ?? session.max_side ?? null,
    minHeight: session.min_height ?? null,
    maxHeight: session.max_height ?? session.max_side ?? null,
    metric: session.metric,
    confusionGt: session.confusion_gt ?? null,
    confusionPred: session.confusion_pred ?? null,
    minSide: session.min_side ?? null,
    maxSide: session.max_side ?? null,
    rankEnabled: session.percentile != null,
    percentile: session.percentile ?? 10,
    worst: session.worst,
    falseAlarms: session.false_alarms,
    compareRunId: session.compare_run_id ?? "",
    scoreBin: session.score_bin,
    showGroundTruth: session.show_ground_truth,
    showPredictions: session.show_predictions,
    colorByError: session.color_by_error,
    showScores: session.show_scores,
    boxOutcomes: session.box_outcomes ?? [],
    failureOutcomes: session.failure_outcomes ?? ["background", "fn"],
    maxCrops: session.max_crops ?? 2000
  };
}

function sessionFromSettings(datasetId: string, settings: PredictionSettings): PredictionSession {
  return {
    dataset_id: datasetId,
    active_run_id: settings.activeRunId || null,
    visible_run_ids: settings.visibleRunIds,
    score_threshold: settings.scoreThreshold,
    iou_threshold: settings.iouThreshold,
    ignored_classes: settings.ignoredText.split(",").map((value) => value.trim()).filter(Boolean),
    classes: settings.classes,
    max_side: settings.maxSide,
    min_side: settings.minSide,
    min_width: settings.minWidth,
    max_width: settings.maxWidth,
    min_height: settings.minHeight,
    max_height: settings.maxHeight,
    metric: settings.metric,
    percentile: settings.rankEnabled ? settings.percentile : null,
    worst: settings.worst,
    false_alarms: settings.falseAlarms,
    compare_run_id: settings.compareRunId || null,
    score_bin: settings.scoreBin,
    confusion_gt: settings.confusionGt,
    confusion_pred: settings.confusionPred,
    show_ground_truth: settings.showGroundTruth,
    show_predictions: settings.showPredictions,
    color_by_error: settings.colorByError,
    show_scores: settings.showScores,
    box_outcomes: settings.boxOutcomes,
    failure_outcomes: settings.failureOutcomes,
    max_crops: settings.maxCrops
  };
}
