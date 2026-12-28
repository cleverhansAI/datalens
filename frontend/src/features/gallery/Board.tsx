"use client";

import {
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent
} from "react";
import { CloseButton } from "@/components/CloseButton";
import { api, type GtMatch, type PredictionBox, type ViewResult } from "@/lib/api";
import { acquireImageSlot } from "@/features/gallery/imageQueue";
import { layoutJustifiedRows } from "@/features/gallery/justifiedRows";

type Props = {
  view: ViewResult | null;
  loading: boolean;
  density: GalleryDensity;
  loadingMore?: boolean;
  optimistic?: boolean;
  onLoadMore?: () => void;
  showGroundTruth?: boolean;
  showPredictions?: boolean;
  colorByError?: boolean;
  showScores?: boolean;
  boxOutcomes?: string[];
  activeRunId?: string;
  runColors?: Record<string, string>;
  onSimilar?: (imageId: number) => void;
  similarReady?: boolean;
  availableTags?: string[];
  onTag?: (imageId: number, annotationId: number | null, tag: string, action: "add" | "remove") => void;
};

type ViewImage = ViewResult["images"][number];
type ViewAnnotation = ViewResult["annotations"][number];
export type GalleryDensity = "compact" | "comfortable";
const EMPTY_BOX_OUTCOMES: string[] = [];
const INITIAL_RENDER_COUNT: Record<GalleryDensity, number> = {
  compact: 120,
  comfortable: 60
};
const GALLERY_THUMB_WIDTH: Record<GalleryDensity, number> = {
  compact: 360,
  comfortable: 520
};
const EAGER_GALLERY_COUNT = 18;
const INLINE_GROUP_LIMIT = 8;

type FieldItem = { key: string; count: number };

function ImageFieldGroups({ view }: { view: ViewResult }) {
  const hasKinds = view.groups.some((group) => group.kind);
  if (!hasKinds) {
    if (view.groups.length === 0) {
      return null;
    }
    return (
      <div className="mt-1">
        <FieldGroupSection
          label="Groups"
          items={view.groups.map((group) => ({ key: group.key, count: group.count }))}
        />
      </div>
    );
  }
  const directories = view.groups
    .filter((group) => group.kind === "directory")
    .map((group) => ({ key: group.key, count: group.count }));
  const sizes = view.groups
    .filter((group) => group.kind === "image_size")
    .map((group) => ({ key: group.key, count: group.count }));
  return (
    <div className="mt-1 space-y-1">
      <FieldGroupSection label="Directories" items={directories} />
      <FieldGroupSection label="Classes" items={classFieldItems(view)} />
      <FieldGroupSection label="Image sizes" items={sizes} />
    </div>
  );
}

function classFieldItems(view: ViewResult): FieldItem[] {
  const distribution = Object.entries(view.class_distribution ?? {});
  if (distribution.length > 0) {
    return distribution
      .map(([key, count]) => ({ key, count }))
      .sort((left, right) => right.count - left.count || left.key.localeCompare(right.key));
  }
  return view.groups
    .filter((group) => group.kind === "class")
    .map((group) => ({ key: group.key, count: group.count }));
}

function FieldGroupSection({ label, items }: { label: string; items: FieldItem[] }) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const listSignature = `${items.length}:${items[0]?.key ?? ""}:${items[items.length - 1]?.key ?? ""}`;
  useEffect(() => {
    setQuery("");
  }, [listSignature]);
  if (items.length === 0) {
    return null;
  }
  if (items.length <= INLINE_GROUP_LIMIT) {
    return (
      <div className="grid grid-cols-[7.5rem_minmax(0,1fr)] items-center gap-x-2 text-xs">
        <span className="text-[10px] uppercase tracking-[0.14em] text-slate-500">{label}</span>
        <div className="flex flex-wrap gap-1">
          {items.map((item) => (
            <GroupChip key={item.key} item={item} />
          ))}
        </div>
      </div>
    );
  }
  const ordered = [...items].sort((left, right) => right.count - left.count || left.key.localeCompare(right.key));
  const needle = query.trim().toLowerCase();
  const visible = needle ? ordered.filter((item) => item.key.toLowerCase().includes(needle)) : ordered;
  return (
    <div className="text-xs">
      <div className="grid grid-cols-[7.5rem_minmax(0,1fr)] items-center gap-x-2">
        <span className="text-[10px] uppercase tracking-[0.14em] text-slate-500">{label}</span>
        <div className="flex min-w-0 items-center gap-2">
          <span className="font-medium tabular-nums text-slate-200">{items.length.toLocaleString()}</span>
          <button
            type="button"
            className="rounded-full border border-slate-700 bg-slate-900/80 px-2 py-0.5 text-slate-300 hover:border-slate-600 hover:text-slate-100"
            aria-expanded={open}
            aria-label={`${open ? "Hide" : "Show"} ${label.toLowerCase()}`}
            onClick={() => setOpen((current) => !current)}
          >
            {open ? "Hide" : "Show"}
          </button>
        </div>
      </div>
      {open ? (
        <div className="mt-1 grid grid-cols-[7.5rem_minmax(0,1fr)] gap-x-2">
          <span />
          <div className="min-w-0 rounded-xl border border-slate-800 bg-slate-950/70 p-2">
            <input
              type="search"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder={`Filter ${label.toLowerCase()}`}
              aria-label={`Filter ${label.toLowerCase()}`}
              className="mb-2 w-full rounded-lg border border-slate-800 bg-slate-950 px-2 py-1 text-xs text-slate-100 outline-none placeholder:text-slate-500 focus:border-cyan-500/40"
            />
            <ul className="max-h-40 space-y-1 overflow-y-auto pr-1">
              {visible.length === 0 ? (
                <li className="px-1 py-1 text-slate-500">No matches</li>
              ) : (
                visible.map((item) => (
                  <li key={item.key} className="flex items-baseline justify-between gap-3 px-1">
                    <span className="min-w-0 truncate text-slate-200" title={item.key}>
                      {item.key}
                    </span>
                    <span className="shrink-0 tabular-nums text-slate-400">{item.count.toLocaleString()}</span>
                  </li>
                ))
              )}
            </ul>
          </div>
        </div>
      ) : null}
    </div>
  );
}

function GroupChip({ item }: { item: FieldItem }) {
  return (
    <span className="rounded-full border border-cyan-500/20 bg-cyan-500/10 px-2 py-0.5 font-medium text-cyan-200">
      {item.key} - {item.count.toLocaleString()}
    </span>
  );
}

export function Board({
  view,
  loading,
  density,
  loadingMore = false,
  optimistic = false,
  onLoadMore,
  showGroundTruth = true,
  showPredictions = true,
  colorByError = false,
  showScores = true,
  boxOutcomes = EMPTY_BOX_OUTCOMES,
  activeRunId = "",
  runColors = {},
  onSimilar,
  similarReady = false,
  availableTags = [],
  onTag
}: Props) {
  const [selectedImageId, setSelectedImageId] = useState<number | null>(null);
  const [metadataExpanded, setMetadataExpanded] = useState(false);
  const [renderCount, setRenderCount] = useState<number>(INITIAL_RENDER_COUNT[density]);
  const sentinelRef = useRef<HTMLDivElement>(null);
  const onLoadMoreRef = useRef(onLoadMore);
  onLoadMoreRef.current = onLoadMore;

  useEffect(() => {
    setRenderCount(INITIAL_RENDER_COUNT[density]);
  }, [density, view?.total]);

  const unit = view?.unit === "object" ? "object" : "image";
  const visibleImages = useMemo(() => view?.images.slice(0, renderCount) ?? [], [renderCount, view?.images]);
  const visibleAnnotations = useMemo(() => view?.annotations.slice(0, renderCount) ?? [], [renderCount, view?.annotations]);
  const imagesById = useMemo(() => new Map((view?.images ?? []).map((image) => [image.id, image])), [view?.images]);
  const visibleImageIds = useMemo(() => new Set<number>(visibleImages.map((image) => image.id)), [visibleImages]);

  const annotationsByImage = useMemo(() => {
    const map = new Map<number, ViewAnnotation[]>();
    if (!view) {
      return map;
    }
    for (const ann of view.annotations) {
      if (!visibleImageIds.has(ann.image_id)) {
        continue;
      }
      const curr = map.get(ann.image_id) ?? [];
      curr.push(ann);
      map.set(ann.image_id, curr);
    }
    return map;
  }, [view, visibleImageIds]);

  const predictionsByImage = useMemo(() => {
    const map = new Map<number, PredictionBox[]>();
    for (const box of view?.predictions ?? []) {
      if (!visibleImageIds.has(box.image_id)) {
        continue;
      }
      const current = map.get(box.image_id) ?? [];
      current.push(box);
      map.set(box.image_id, current);
    }
    return map;
  }, [view, visibleImageIds]);

  const gtMatchesById = useMemo(() => {
    const map = new Map<number, GtMatch>();
    for (const match of view?.gt_matches ?? []) {
      map.set(match.annotation_id, match);
    }
    return map;
  }, [view]);

  const visibleAnnotationsByImage = useMemo(() => {
    if (boxOutcomes.length === 0) {
      return annotationsByImage;
    }
    const map = new Map<number, ViewAnnotation[]>();
    for (const [imageId, annotations] of annotationsByImage) {
      map.set(
        imageId,
        annotations.filter((annotation) => groundTruthVisible(gtMatchesById.get(annotation.id), boxOutcomes))
      );
    }
    return map;
  }, [annotationsByImage, boxOutcomes, gtMatchesById]);

  const visiblePredictionsByImage = useMemo(() => {
    if (boxOutcomes.length === 0) {
      return predictionsByImage;
    }
    const map = new Map<number, PredictionBox[]>();
    for (const [imageId, predictions] of predictionsByImage) {
      map.set(
        imageId,
        predictions.filter((box) => predictionVisible(box, boxOutcomes))
      );
    }
    return map;
  }, [boxOutcomes, predictionsByImage]);

  const selectedImage = useMemo(
    () => imagesById.get(selectedImageId ?? -1) ?? null,
    [imagesById, selectedImageId]
  );
  const selectedImageIndex = useMemo(
    () => (selectedImageId == null ? -1 : visibleImages.findIndex((img) => img.id === selectedImageId)),
    [selectedImageId, visibleImages]
  );

  const selectedAnnotations = useMemo(
    () => (selectedImage ? visibleAnnotationsByImage.get(selectedImage.id) ?? [] : []),
    [selectedImage, visibleAnnotationsByImage]
  );
  const selectedPredictions = useMemo(
    () => (selectedImage ? visiblePredictionsByImage.get(selectedImage.id) ?? [] : []),
    [selectedImage, visiblePredictionsByImage]
  );
  const hasPreviousImage = selectedImageIndex > 0;
  const hasNextImage = selectedImageIndex >= 0 && selectedImageIndex < visibleImages.length - 1;
  const loadedCount = unit === "object" ? (view?.annotations.length ?? 0) : (view?.images.length ?? 0);
  const totalCount = unit === "object" ? (view?.total_annotations ?? 0) : (view?.total ?? 0);
  const objectAnnotations = useMemo(() => {
    if (boxOutcomes.length === 0) {
      return visibleAnnotations;
    }
    return visibleAnnotations.filter((annotation) => groundTruthVisible(gtMatchesById.get(annotation.id), boxOutcomes));
  }, [boxOutcomes, gtMatchesById, visibleAnnotations]);
  const visibleCount = unit === "object" ? objectAnnotations.length : visibleImages.length;
  const hasBufferedImages = view ? visibleCount < loadedCount : false;
  const hasRemoteImages = view ? loadedCount < totalCount : false;
  const hasMoreImages = hasBufferedImages || (hasRemoteImages && Boolean(onLoadMore));

  useEffect(() => {
    if ((loading && !optimistic) || selectedImageId != null || !hasMoreImages || loadingMore) {
      return;
    }
    const node = sentinelRef.current;
    if (!node) {
      return;
    }
    const observer = new IntersectionObserver(
      (entries) => {
        if (!entries.some((entry) => entry.isIntersecting)) {
          return;
        }
        observer.disconnect();
        const pageSize = INITIAL_RENDER_COUNT[density];
        if (hasBufferedImages || hasRemoteImages) {
          setRenderCount((current) => current + pageSize);
        }
        if (!hasBufferedImages && hasRemoteImages) {
          onLoadMoreRef.current?.();
        }
      },
      { root: nearestScrollParent(node), rootMargin: "240px 0px" }
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, [density, hasBufferedImages, hasMoreImages, hasRemoteImages, loading, loadingMore, optimistic, renderCount, selectedImageId]);

  function showPreviousImage() {
    if (!hasPreviousImage) {
      return;
    }
    setSelectedImageId(visibleImages[selectedImageIndex - 1].id);
  }

  function showNextImage() {
    if (!hasNextImage) {
      return;
    }
    setSelectedImageId(visibleImages[selectedImageIndex + 1].id);
  }

  useEffect(() => {
    if (!view || selectedImageId == null) {
      return;
    }
    const imageStillVisible = unit === "object"
      ? visibleAnnotations.some((annotation) => annotation.image_id === selectedImageId)
      : visibleImages.some((img) => img.id === selectedImageId);
    if (!imageStillVisible) {
      setSelectedImageId(null);
    }
  }, [selectedImageId, unit, view, visibleAnnotations, visibleImages]);

  useEffect(() => {
    if (!selectedImage) {
      return;
    }
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        setSelectedImageId(null);
      }
      if (event.key === "ArrowLeft") {
        showPreviousImage();
      }
      if (event.key === "ArrowRight") {
        showNextImage();
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [hasNextImage, hasPreviousImage, selectedImage, selectedImageIndex, view]);

  if (!view || (loading && view.images.length === 0 && view.annotations.length === 0)) {
    if (loading) {
      return (
        <div className="card p-4">
          <div className="mb-2 text-sm text-slate-300">Loading dataset view...</div>
          <div className="grid grid-cols-2 gap-2 md:grid-cols-3 xl:grid-cols-4">
            {Array.from({ length: 8 }).map((_, index) => (
              <div key={index} className="aspect-[4/3] animate-pulse rounded-xl bg-slate-800" />
            ))}
          </div>
        </div>
      );
    }
    return <div className="card p-4 text-slate-300">No dataset selected yet.</div>;
  }
  return (
    <div className={`space-y-4 ${optimistic ? "opacity-90" : ""}`}>
      {loading ? (
        <div className="h-0.5 w-full overflow-hidden rounded-full bg-slate-800">
          <div className="h-full w-1/3 animate-pulse rounded-full bg-cyan-400" />
        </div>
      ) : null}
      <div className="card card-tight">
        <div className="flex items-center justify-between gap-3">
          <h2 className="panel-title text-xs font-semibold">Image Field</h2>
          <span className="text-[10px] uppercase tracking-[0.14em] text-slate-500">
            {optimistic ? "Showing known matches · " : ""}
            Rendering {visibleCount} of {totalCount} {unit === "object" ? "objects" : "images"} in this view
          </span>
        </div>
        <ImageFieldGroups view={view} />
      </div>
      {unit === "object" ? (
        <div
          className={
            density === "compact"
              ? "grid grid-cols-2 gap-1.5 md:grid-cols-3 xl:grid-cols-5 2xl:grid-cols-6"
              : "grid grid-cols-1 gap-2 md:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-4"
          }
        >
          {objectAnnotations.map((annotation) => {
            const image = imagesById.get(annotation.image_id);
            if (!image) {
              return null;
            }
            return (
              <div key={annotation.id} className="card overflow-hidden p-1.5">
                <button type="button" className="block w-full text-left" onClick={() => setSelectedImageId(image.id)}>
                  <div className="relative aspect-square w-full overflow-hidden rounded-xl bg-slate-800">
                    <GalleryThumb
                      src={api.imageUrl(image.file_path, annotation.bbox_xywh, 480)}
                      alt={annotation.class_name}
                      className="aspect-square w-full rounded-xl object-cover"
                    />
                  </div>
                  <p className="mt-2 truncate text-xs text-slate-300">{annotation.class_name}</p>
                </button>
              </div>
            );
          })}
        </div>
      ) : (
        <JustifiedImageGallery
          images={visibleImages}
          density={density}
          annotationsByImage={visibleAnnotationsByImage}
          predictionsByImage={visiblePredictionsByImage}
          gtMatches={gtMatchesById}
          showGroundTruth={showGroundTruth}
          showPredictions={showPredictions}
          colorByError={colorByError}
          showScores={showScores}
          activeRunId={activeRunId}
          runColors={runColors}
          onSelect={setSelectedImageId}
        />
      )}
      {hasMoreImages ? (
        <div ref={sentinelRef} className="flex min-h-10 items-center justify-center py-2 text-sm text-slate-500">
          {loadingMore ? "Loading more images..." : null}
        </div>
      ) : null}
      {selectedImage ? (
        <ImageDetailModal
          image={selectedImage}
          annotations={selectedAnnotations}
          predictions={selectedPredictions}
          gtMatches={gtMatchesById}
          showGroundTruth={showGroundTruth}
          showPredictions={showPredictions}
          colorByError={colorByError}
          showScores={showScores}
          activeRunId={activeRunId}
          runColors={runColors}
          imageIndex={selectedImageIndex}
          imageCount={visibleImages.length}
          previousImage={hasPreviousImage ? visibleImages[selectedImageIndex - 1] : null}
          nextImage={hasNextImage ? visibleImages[selectedImageIndex + 1] : null}
          previewWidth={GALLERY_THUMB_WIDTH[density]}
          hasPreviousImage={hasPreviousImage}
          hasNextImage={hasNextImage}
          onPrevious={showPreviousImage}
          onNext={showNextImage}
          onClose={() => setSelectedImageId(null)}
          onSimilar={onSimilar}
          similarReady={similarReady}
          availableTags={availableTags}
          onTag={onTag}
          metadataExpanded={metadataExpanded}
          onMetadataExpandedChange={setMetadataExpanded}
        />
      ) : null}
    </div>
  );
}

function nearestScrollParent(node: HTMLElement): HTMLElement | null {
  let current = node.parentElement;
  while (current) {
    const { overflowY } = window.getComputedStyle(current);
    if (overflowY === "auto" || overflowY === "scroll") {
      return current;
    }
    current = current.parentElement;
  }
  return null;
}

const ROW_TARGET_HEIGHT: Record<GalleryDensity, number> = {
  compact: 180,
  comfortable: 260
};
const ROW_GAP: Record<GalleryDensity, number> = {
  compact: 6,
  comfortable: 8
};

function imageAspect(image: ViewImage): number {
  if (image.width > 0 && image.height > 0) {
    return image.width / image.height;
  }
  return image.aspect_ratio > 0 ? image.aspect_ratio : 1;
}

function JustifiedImageGallery({
  images,
  density,
  annotationsByImage,
  predictionsByImage,
  gtMatches,
  showGroundTruth,
  showPredictions,
  colorByError,
  showScores,
  activeRunId,
  runColors,
  onSelect
}: {
  images: ViewImage[];
  density: GalleryDensity;
  annotationsByImage: Map<number, ViewAnnotation[]>;
  predictionsByImage: Map<number, PredictionBox[]>;
  gtMatches: Map<number, GtMatch>;
  showGroundTruth: boolean;
  showPredictions: boolean;
  colorByError: boolean;
  showScores: boolean;
  activeRunId: string;
  runColors: Record<string, string>;
  onSelect: (imageId: number) => void;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  const thumbWidth = GALLERY_THUMB_WIDTH[density];
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const node = containerRef.current;
    if (!node) {
      return;
    }
    const update = (next: number) => {
      setWidth((current) => (Math.abs(current - next) < 0.5 ? current : next));
    };
    update(node.clientWidth);
    const observer = new ResizeObserver((entries) => {
      update(entries[0]?.contentRect.width ?? node.clientWidth);
    });
    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  const gap = ROW_GAP[density];
  const targetHeight = ROW_TARGET_HEIGHT[density];
  const aspects = useMemo(() => images.map((image) => imageAspect(image)), [images]);
  const rows = useMemo(
    () => layoutJustifiedRows(aspects, width, targetHeight, gap),
    [aspects, gap, targetHeight, width]
  );
  return (
    <div ref={containerRef} data-gallery="images" className="flex flex-col" style={{ gap }}>
      {rows.map((row) => {
        const first = images[row.tiles[0].index];
        return (
          <div key={first.id} className="flex" style={{ gap, height: row.height }}>
            {row.tiles.map((tile) => {
              const image = images[tile.index];
              return (
                <button
                  key={image.id}
                  type="button"
                  className="relative block shrink-0 overflow-hidden rounded-xl bg-slate-950 text-left outline outline-1 outline-slate-800 transition hover:outline-cyan-500/50"
                  style={{ width: tile.width, height: row.height }}
                  onClick={() => onSelect(image.id)}
                >
                  <AnnotatedImagePreview
                    image={image}
                    annotations={annotationsByImage.get(image.id) ?? []}
                    predictions={predictionsByImage.get(image.id) ?? []}
                    gtMatches={gtMatches}
                    density={density}
                    thumbWidth={thumbWidth}
                    eager={tile.index < EAGER_GALLERY_COUNT}
                    showGroundTruth={showGroundTruth}
                    showPredictions={showPredictions}
                    colorByError={colorByError}
                    showScores={showScores}
                    activeRunId={activeRunId}
                    runColors={runColors}
                  />
                </button>
              );
            })}
          </div>
        );
      })}
    </div>
  );
}

function GalleryThumb({
  src,
  alt,
  className,
  eager = false,
  priority = 0,
  onLoad,
  onError
}: {
  src: string;
  alt: string;
  className?: string;
  eager?: boolean;
  priority?: number;
  onLoad?: () => void;
  onError?: () => void;
}) {
  const holderRef = useRef<HTMLDivElement>(null);
  const releaseRef = useRef<(() => void) | null>(null);
  const [inView, setInView] = useState(eager);
  const [activeSrc, setActiveSrc] = useState<string | null>(null);
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    setLoaded(false);
    setActiveSrc(null);
    setInView(eager);
  }, [eager, src]);

  useEffect(() => {
    if (eager) {
      setInView(true);
      return;
    }
    const node = holderRef.current;
    if (!node) {
      return;
    }
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          setInView(true);
          observer.disconnect();
        }
      },
      { root: nearestScrollParent(node), rootMargin: "320px 0px" }
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, [eager, src]);

  useEffect(() => {
    if (!inView) {
      return;
    }
    let cancelled = false;
    void acquireImageSlot(priority).then((release) => {
      if (cancelled) {
        release();
        return;
      }
      releaseRef.current = release;
      setActiveSrc(src);
    });
    return () => {
      cancelled = true;
      releaseRef.current?.();
      releaseRef.current = null;
    };
  }, [inView, priority, src]);

  function finish() {
    releaseRef.current?.();
    releaseRef.current = null;
  }

  return (
    <div ref={holderRef} className="relative h-full w-full">
      {!loaded ? <div className="absolute inset-0 animate-pulse bg-slate-800" /> : null}
      {activeSrc ? (
        <img
          src={activeSrc}
          alt={alt}
          decoding="async"
          className={`${className ?? ""} ${loaded ? "opacity-100" : "opacity-0"}`}
          onLoad={() => {
            setLoaded(true);
            finish();
            onLoad?.();
          }}
          onError={() => {
            finish();
            onError?.();
          }}
        />
      ) : null}
    </div>
  );
}

function AnnotatedImagePreview({
  image,
  annotations,
  predictions,
  gtMatches,
  density,
  thumbWidth,
  eager,
  showGroundTruth,
  showPredictions,
  colorByError,
  showScores,
  activeRunId,
  runColors
}: {
  image: ViewImage;
  annotations: ViewAnnotation[];
  predictions: PredictionBox[];
  gtMatches: Map<number, GtMatch>;
  density: GalleryDensity;
  thumbWidth: number;
  eager: boolean;
  showGroundTruth: boolean;
  showPredictions: boolean;
  colorByError: boolean;
  showScores: boolean;
  activeRunId: string;
  runColors: Record<string, string>;
}) {
  const [loadFailed, setLoadFailed] = useState<boolean>(false);
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    setLoadFailed(false);
    setLoaded(false);
  }, [image.file_path, image.id]);

  return (
    <div className="relative h-full w-full">
      {!loadFailed ? (
        <>
          <GalleryThumb
            src={api.imageUrl(image.file_path, undefined, thumbWidth)}
            alt={image.file_path}
            eager={eager}
            priority={eager ? 2 : 1}
            className="absolute inset-0 h-full w-full"
            onLoad={() => setLoaded(true)}
            onError={() => setLoadFailed(true)}
          />
          {loaded ? (
            <div className="pointer-events-none absolute inset-0">
              <BoxLayer
                image={image}
                annotations={annotations}
                predictions={predictions}
                gtMatches={gtMatches}
                showGroundTruth={showGroundTruth}
                showPredictions={showPredictions}
                colorByError={colorByError}
                showScores={density === "comfortable"}
                includeScore={showScores}
                activeRunId={activeRunId}
                runColors={runColors}
                thick={false}
              />
            </div>
          ) : null}
        </>
      ) : (
        <div className="flex h-full items-center justify-center text-xs uppercase tracking-[0.2em] text-slate-500">
          Preview unavailable
        </div>
      )}
    </div>
  );
}

function ImageDetailModal({
  image,
  annotations,
  predictions,
  gtMatches,
  showGroundTruth,
  showPredictions,
  colorByError,
  showScores,
  activeRunId,
  runColors,
  imageIndex,
  imageCount,
  previousImage = null,
  nextImage = null,
  previewWidth,
  hasPreviousImage,
  hasNextImage,
  onPrevious,
  onNext,
  onClose,
  onSimilar,
  similarReady = false,
  availableTags = [],
  onTag,
  metadataExpanded,
  onMetadataExpandedChange
}: {
  image: ViewImage;
  annotations: ViewAnnotation[];
  predictions: PredictionBox[];
  gtMatches: Map<number, GtMatch>;
  showGroundTruth: boolean;
  showPredictions: boolean;
  colorByError: boolean;
  showScores: boolean;
  activeRunId: string;
  runColors: Record<string, string>;
  imageIndex: number;
  imageCount: number;
  previousImage?: ViewImage | null;
  nextImage?: ViewImage | null;
  previewWidth: number;
  hasPreviousImage: boolean;
  hasNextImage: boolean;
  onPrevious: () => void;
  onNext: () => void;
  onClose: () => void;
  onSimilar?: (imageId: number) => void;
  similarReady?: boolean;
  availableTags?: string[];
  onTag?: (imageId: number, annotationId: number | null, tag: string, action: "add" | "remove") => void;
  metadataExpanded: boolean;
  onMetadataExpandedChange: (expanded: boolean) => void;
}) {
  const classGroups = useMemo(() => {
    const grouped = new Map<
      string,
      {
        count: number;
        annotations: ViewAnnotation[];
      }
    >();

    for (const ann of annotations) {
      const current = grouped.get(ann.class_name) ?? { count: 0, annotations: [] };
      current.count += 1;
      current.annotations.push(ann);
      grouped.set(ann.class_name, current);
    }

    return Array.from(grouped.entries())
      .map(([className, value]) => ({
        className,
        count: value.count,
        annotations: value.annotations
      }))
      .sort((left, right) => right.count - left.count || left.className.localeCompare(right.className));
  }, [annotations]);
  const predictionClassGroups = useMemo(() => {
    const grouped = new Map<string, PredictionBox[]>();
    for (const box of predictions) {
      const current = grouped.get(box.class_name) ?? [];
      current.push(box);
      grouped.set(box.class_name, current);
    }
    return Array.from(grouped.entries())
      .map(([className, boxes]) => ({
        className,
        count: boxes.length,
        boxes
      }))
      .sort((left, right) => right.count - left.count || left.className.localeCompare(right.className));
  }, [predictions]);
  const predictionRunCount = useMemo(
    () => new Set(predictions.map((box) => box.run_id)).size,
    [predictions]
  );
  const dialogRef = useRef<HTMLDivElement>(null);
  const paneRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const sidebarRef = useRef<HTMLDivElement>(null);
  const zoomRef = useRef<ImageZoom>({ scale: 1, x: 0, y: 0 });
  const [zoom, setZoom] = useState<ImageZoom>({ scale: 1, x: 0, y: 0 });
  const [fittedSize, setFittedSize] = useState<{ width: number; height: number } | null>(null);
  const [selectedKey, setSelectedKey] = useState<string | null>(null);
  const [tagDraft, setTagDraft] = useState("");
  const [tagMenuOpen, setTagMenuOpen] = useState(false);
  const previewSrc = api.imageUrl(image.file_path, undefined, previewWidth);
  const fullSrc = api.imageUrl(image.file_path);
  const [loadedImageId, setLoadedImageId] = useState<number | null>(null);
  const [fullImageId, setFullImageId] = useState<number | null>(null);
  const imageReady = loadedImageId === image.id;
  const displaySrc = fullImageId === image.id ? fullSrc : previewSrc;
  const tagSuggestions = useMemo(() => {
    const query = tagDraft.trim().toLowerCase();
    const used = new Set(image.tags ?? []);
    return availableTags
      .filter((tag) => !used.has(tag) && (query.length === 0 || tag.toLowerCase().includes(query)))
      .slice(0, 8);
  }, [availableTags, image.tags, tagDraft]);

  function addImageTag(tag: string) {
    const cleaned = tag.trim();
    if (!cleaned) {
      return;
    }
    onTag?.(image.id, null, cleaned, "add");
    setTagDraft("");
    setTagMenuOpen(false);
  }

  useEffect(() => {
    const reset = { scale: 1, x: 0, y: 0 };
    zoomRef.current = reset;
    setZoom(reset);
    setSelectedKey(null);
    setTagDraft("");
    setTagMenuOpen(false);
    setLoadedImageId(null);
    setFullImageId(null);
  }, [image.id]);

  useEffect(() => {
    let cancelled = false;
    const full = new Image();
    full.decoding = "async";
    full.src = fullSrc;
    full.onload = () => {
      if (!cancelled) {
        setFullImageId(image.id);
      }
    };
    const neighbors = [previousImage, nextImage].filter((item): item is ViewImage => item != null);
    for (const neighbor of neighbors) {
      const preview = new Image();
      preview.decoding = "async";
      preview.src = api.imageUrl(neighbor.file_path, undefined, previewWidth);
      const fullNeighbor = new Image();
      fullNeighbor.decoding = "async";
      fullNeighbor.src = api.imageUrl(neighbor.file_path);
    }
    return () => {
      cancelled = true;
    };
  }, [fullSrc, image.id, nextImage, previousImage, previewWidth]);

  useLayoutEffect(() => {
    const pane = paneRef.current;
    if (!pane || image.width <= 0 || image.height <= 0) {
      setFittedSize(null);
      return;
    }
    const update = (availWidth: number, availHeight: number) => {
      setFittedSize(fitImageInPane(availWidth, availHeight, image.width, image.height));
    };
    const measure = () => {
      update(pane.clientWidth - horizontalPadding(pane), pane.clientHeight - verticalPadding(pane));
    };
    measure();
    const observer = new ResizeObserver(() => measure());
    observer.observe(pane);
    return () => observer.disconnect();
  }, [image.height, image.id, image.width]);

  useEffect(() => {
    const previous = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.body.style.overflow = previous;
    };
  }, []);

  useEffect(() => {
    const dialog = dialogRef.current;
    const stage = stageRef.current;
    if (!dialog || !stage) {
      return;
    }
    const zoomStage = stage;
    function onWheel(event: WheelEvent) {
      const sidebar = sidebarRef.current;
      if (sidebar && event.target instanceof Node && sidebar.contains(event.target)) {
        return;
      }
      event.preventDefault();
      const current = zoomRef.current;
      const nextScale = clampZoom(current.scale * Math.exp(-event.deltaY * 0.0016));
      const pane = zoomStage.parentElement;
      const paneRect = pane?.getBoundingClientRect();
      const insidePane = paneRect
        ? event.clientX >= paneRect.left &&
          event.clientX <= paneRect.right &&
          event.clientY >= paneRect.top &&
          event.clientY <= paneRect.bottom
        : false;
      const pointerX = insidePane && paneRect ? event.clientX - (paneRect.left + paneRect.width / 2) : 0;
      const pointerY = insidePane && paneRect ? event.clientY - (paneRect.top + paneRect.height / 2) : 0;
      const next = nextImageZoom(current, nextScale, pointerX, pointerY);
      zoomRef.current = next;
      setZoom(next);
    }
    dialog.addEventListener("wheel", onWheel, { passive: false, capture: true });
    return () => dialog.removeEventListener("wheel", onWheel, { capture: true });
  }, []);

  function resetZoom() {
    const reset = { scale: 1, x: 0, y: 0 };
    zoomRef.current = reset;
    setZoom(reset);
  }

  function selectBoxAt(clientX: number, clientY: number) {
    const stage = stageRef.current;
    if (!stage || image.width <= 0 || image.height <= 0) {
      return;
    }
    const rect = stage.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) {
      return;
    }
    const x = ((clientX - rect.left) / rect.width) * image.width;
    const y = ((clientY - rect.top) / rect.height) * image.height;
    const hits = boxesAtPoint(annotations, predictions, showGroundTruth, showPredictions, x, y);
    setSelectedKey((current) => nextBoxKey(hits, current));
  }

  function onStagePointerDown(event: ReactPointerEvent<HTMLDivElement>) {
    if (event.button !== 0) {
      return;
    }
    const startX = event.clientX;
    const startY = event.clientY;
    const origin = zoomRef.current;
    const target = event.currentTarget;
    let panning = false;
    target.setPointerCapture(event.pointerId);
    function onMove(moveEvent: PointerEvent) {
      if (Math.hypot(moveEvent.clientX - startX, moveEvent.clientY - startY) < 5 || origin.scale <= 1) {
        return;
      }
      panning = true;
      const next = {
        scale: origin.scale,
        x: origin.x + moveEvent.clientX - startX,
        y: origin.y + moveEvent.clientY - startY
      };
      zoomRef.current = next;
      setZoom(next);
    }
    function onUp(upEvent: PointerEvent) {
      target.removeEventListener("pointermove", onMove);
      target.removeEventListener("pointerup", onUp);
      if (!panning) {
        selectBoxAt(upEvent.clientX, upEvent.clientY);
      }
    }
    target.addEventListener("pointermove", onMove);
    target.addEventListener("pointerup", onUp);
  }

  useEffect(() => {
    if (!selectedKey || !sidebarRef.current) {
      return;
    }
    const node = sidebarRef.current.querySelector(`[data-box-key="${CSS.escape(selectedKey)}"]`);
    if (!(node instanceof HTMLElement)) {
      return;
    }
    const details = node.closest("details");
    if (details) {
      details.open = true;
    }
    requestAnimationFrame(() => node.scrollIntoView({ block: "nearest" }));
  }, [selectedKey]);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/85 p-4 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        ref={dialogRef}
        className="h-[95vh] w-full max-w-[96vw] rounded-[28px] border border-slate-800 bg-slate-950/95 p-5 shadow-[0_30px_100px_rgba(2,6,23,0.75)]"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="mb-4 flex items-start justify-between gap-4">
          <div>
            <p className="panel-title text-sm font-semibold">Image Inspection</p>
            <h3 className="mt-1 break-all font-mono text-sm text-slate-100">{image.file_path}</h3>
            <p className="mt-2 text-xs uppercase tracking-[0.2em] text-slate-500">
              Image {imageIndex + 1} of {imageCount} | {image.width}x{image.height} | {annotations.length} detections
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-200 disabled:cursor-not-allowed disabled:opacity-40"
              onClick={onPrevious}
              disabled={!hasPreviousImage}
            >
              Previous
            </button>
            <button
              type="button"
              className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-200 disabled:cursor-not-allowed disabled:opacity-40"
              onClick={onNext}
              disabled={!hasNextImage}
            >
              Next
            </button>
            <CloseButton onClick={onClose} />
          </div>
        </div>
        <div className="grid h-[calc(95vh-7.5rem)] gap-4 xl:grid-cols-[minmax(0,1fr)_360px]">
          <div
            ref={paneRef}
            className="relative flex min-h-0 items-center justify-center overflow-hidden rounded-2xl border border-slate-800 bg-slate-950/80 p-4"
          >
            <button
              type="button"
              aria-label="Show previous image"
              className="absolute left-4 top-1/2 z-10 flex h-14 w-14 -translate-y-1/2 items-center justify-center rounded-full border border-slate-700/80 bg-slate-950/85 text-2xl text-slate-100 shadow-[0_18px_50px_rgba(2,6,23,0.55)] transition hover:border-cyan-400/50 hover:text-cyan-200 disabled:cursor-not-allowed disabled:opacity-30"
              onClick={onPrevious}
              disabled={!hasPreviousImage}
            >
              ‹
            </button>
            <button
              type="button"
              aria-label="Show next image"
              className="absolute right-4 top-1/2 z-10 flex h-14 w-14 -translate-y-1/2 items-center justify-center rounded-full border border-slate-700/80 bg-slate-950/85 text-2xl text-slate-100 shadow-[0_18px_50px_rgba(2,6,23,0.55)] transition hover:border-cyan-400/50 hover:text-cyan-200 disabled:cursor-not-allowed disabled:opacity-30"
              onClick={onNext}
              disabled={!hasNextImage}
            >
              ›
            </button>
            <div
              ref={stageRef}
              className={`relative inline-block ${zoom.scale > 1 ? "cursor-grab active:cursor-grabbing" : "cursor-crosshair"}`}
              style={{
                width: fittedSize?.width,
                height: fittedSize?.height,
                transform: `translate(${zoom.x}px, ${zoom.y}px) scale(${zoom.scale})`,
                transformOrigin: "center center"
              }}
              onPointerDown={onStagePointerDown}
              onDoubleClick={resetZoom}
            >
              {!imageReady ? <div className="absolute inset-0 animate-pulse rounded-xl bg-slate-800" /> : null}
              <img
                key={image.id}
                src={displaySrc}
                alt={image.file_path}
                draggable={false}
                decoding="async"
                fetchPriority="high"
                className={`block h-full w-full rounded-xl ${imageReady ? "opacity-100" : "opacity-0"}`}
                onLoad={() => setLoadedImageId(image.id)}
              />
              {imageReady ? <PolygonLayer image={image} annotations={annotations} /> : null}
              {imageReady ? (
                <div className="pointer-events-none absolute inset-0">
                  <BoxLayer
                    image={image}
                    annotations={annotations}
                    predictions={predictions}
                    gtMatches={gtMatches}
                    showGroundTruth={showGroundTruth}
                    showPredictions={showPredictions}
                    colorByError={colorByError}
                    showScores={showScores}
                    includeScore={showScores}
                    activeRunId={activeRunId}
                    runColors={runColors}
                    thick
                    selectedKey={selectedKey}
                    labelScale={zoom.scale}
                  />
                </div>
              ) : null}
            </div>
            <p className="pointer-events-none absolute bottom-3 left-3 rounded-full border border-slate-700/80 bg-slate-950/80 px-3 py-1 text-[11px] uppercase tracking-[0.16em] text-slate-400">
              Click a box · scroll to zoom{zoom.scale > 1 ? " · drag to move · double-click to reset" : ""}
            </p>
          </div>
          <div ref={sidebarRef} className="min-h-0 overflow-y-auto rounded-2xl border border-slate-800 bg-slate-950/80 p-4">
            <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-3">
              <h4 className="panel-title text-sm font-semibold">Image Details</h4>
              <dl className="mt-3 space-y-2 text-sm">
                <DetailRow label="File" value={image.file_path.split("/").pop() ?? image.file_path} />
                <DetailRow label="Directory" value={image.directory_name} />
                <DetailRow label="Dimensions" value={`${image.width}x${image.height}`} />
                <DetailRow label="Detections" value={String(annotations.length)} />
                <div className="pt-2">
                  <div className="text-[11px] uppercase tracking-[0.16em] text-slate-500">Tags</div>
                  <div className="mt-2 flex flex-wrap gap-1">
                    {(image.tags ?? []).map((tag) => (
                      <button
                        key={tag}
                        type="button"
                        className="rounded-full border border-cyan-500/30 px-2 py-0.5 text-xs text-cyan-100"
                        onClick={() => onTag?.(image.id, null, tag, "remove")}
                      >
                        {tag} ×
                      </button>
                    ))}
                  </div>
                  <form
                    className="relative mt-2 flex gap-2"
                    onSubmit={(event) => {
                      event.preventDefault();
                      addImageTag(tagDraft);
                    }}
                  >
                    <input
                      className="input-surface min-w-0 flex-1 px-2 py-1 text-xs"
                      value={tagDraft}
                      placeholder="Add tag"
                      role="combobox"
                      aria-expanded={tagMenuOpen && tagSuggestions.length > 0}
                      aria-autocomplete="list"
                      onFocus={() => setTagMenuOpen(true)}
                      onBlur={() => setTagMenuOpen(false)}
                      onChange={(event) => {
                        setTagDraft(event.target.value);
                        setTagMenuOpen(true);
                      }}
                    />
                    {tagMenuOpen && tagSuggestions.length > 0 ? (
                      <ul className="absolute left-0 right-12 top-full z-20 mt-1 max-h-40 overflow-y-auto rounded-lg border border-slate-700 bg-slate-950 py-1 shadow-lg">
                        {tagSuggestions.map((tag) => (
                          <li key={tag}>
                            <button
                              type="button"
                              className="block w-full truncate px-2 py-1 text-left text-xs text-slate-200 hover:bg-slate-800"
                              onMouseDown={(event) => event.preventDefault()}
                              onClick={() => addImageTag(tag)}
                            >
                              {tag}
                            </button>
                          </li>
                        ))}
                      </ul>
                    ) : null}
                    <button type="submit" className="rounded-lg border border-slate-700 px-2 text-xs text-slate-200">
                      Add
                    </button>
                  </form>
                </div>
                <DetailRow label="Predictions" value={String(predictions.length)} />
              </dl>
              {onSimilar ? (
                <div className="mt-4 border-t border-slate-800 pt-3">
                  <button
                    type="button"
                    className="action-button w-full px-3 py-2 text-sm font-medium disabled:cursor-not-allowed disabled:opacity-40"
                    disabled={!similarReady}
                    onClick={() => {
                      if (!similarReady) {
                        return;
                      }
                      onSimilar(image.id);
                      onClose();
                    }}
                  >
                    Find similar images
                  </button>
                  <p className="mt-2 text-xs leading-5 text-slate-400">
                    {similarReady
                      ? "Uses the open embedding to replace the gallery with the 50 images nearest to this one."
                      : "Open an embedding first. This search needs that map, so it stays off until one is loaded."}
                  </p>
                </div>
              ) : null}
            </div>
            <ImageMetadataPanel
              attributes={image.attributes}
              expanded={metadataExpanded}
              onExpandedChange={onMetadataExpandedChange}
            />
            <h4 className="mt-4 panel-title text-sm font-semibold">Annotations</h4>
            <p className="mt-2 text-xs text-slate-500">Expand a class to inspect the exact bounding boxes for that label.</p>
            <div className="mt-3 space-y-3">
              {classGroups.length > 0 ? (
                classGroups.map((group) => (
                  <details
                    key={group.className}
                    className="rounded-xl border border-slate-800 bg-slate-900/80 p-3 text-sm"
                  >
                    <summary className="flex cursor-pointer list-none items-center justify-between gap-3">
                      <span className="font-medium text-cyan-200">{group.className}</span>
                      <span className="rounded-full border border-slate-700 bg-slate-950/80 px-2.5 py-1 text-[11px] uppercase tracking-[0.18em] text-slate-400">
                        {group.count} instance{group.count === 1 ? "" : "s"}
                      </span>
                    </summary>
                    <div className="mt-3 space-y-2">
                      {group.annotations.map((ann, index) => {
                        const [x, y, width, height] = ann.bbox_xywh;
                        const boxKey = annotationKey(ann.id);
                        const selected = selectedKey === boxKey;
                        return (
                          <div
                            key={ann.id}
                            data-box-key={boxKey}
                            className={`rounded-lg border p-3 ${selected ? "border-cyan-300 bg-cyan-400/10" : "border-slate-800 bg-slate-950/80"}`}
                            onClick={() => setSelectedKey(boxKey)}
                          >
                            <div className="text-xs font-medium uppercase tracking-[0.18em] text-slate-500">
                              Box {index + 1}
                            </div>
                            <div className="mt-1 font-mono text-[11px] text-slate-400">
                              bbox [{x.toFixed(1)}, {y.toFixed(1)}, {width.toFixed(1)}, {height.toFixed(1)}]
                            </div>
                            <div className="mt-1 text-xs text-slate-500">Area {ann.area.toFixed(1)}</div>
                            <div className="mt-2 flex flex-wrap gap-1">
                              {(ann.tags ?? []).map((tag) => (
                                <button
                                  key={tag}
                                  type="button"
                                  className="rounded-full border border-slate-700 px-2 py-0.5 text-[11px] text-slate-300"
                                  onClick={(event) => {
                                    event.stopPropagation();
                                    onTag?.(image.id, ann.id, tag, "remove");
                                  }}
                                >
                                  {tag} ×
                                </button>
                              ))}
                              <button
                                type="button"
                                className="rounded-full border border-slate-700 px-2 py-0.5 text-[11px] text-slate-400"
                                onClick={(event) => {
                                  event.stopPropagation();
                                  const tag = window.prompt("Tag this box");
                                  if (tag?.trim()) {
                                    onTag?.(image.id, ann.id, tag.trim(), "add");
                                  }
                                }}
                              >
                                Tag box
                              </button>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </details>
                ))
              ) : (
                <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-3 text-sm text-slate-400">
                  No annotations for this image.
                </div>
              )}
            </div>
            <h4 className="mt-4 panel-title text-sm font-semibold">Predictions</h4>
            <p className="mt-2 text-xs text-slate-500">Expand a class to inspect the predicted boxes for that label.</p>
            <div className="mt-3 space-y-3">
              {predictionClassGroups.length > 0 ? (
                predictionClassGroups.map((group) => (
                  <details
                    key={group.className}
                    className="rounded-xl border border-slate-800 bg-slate-900/80 p-3 text-sm"
                  >
                    <summary className="flex cursor-pointer list-none items-center justify-between gap-3">
                      <span className="font-medium text-amber-200">{group.className}</span>
                      <span className="rounded-full border border-slate-700 bg-slate-950/80 px-2.5 py-1 text-[11px] uppercase tracking-[0.18em] text-slate-400">
                        {group.count} instance{group.count === 1 ? "" : "s"}
                      </span>
                    </summary>
                    <div className="mt-3 space-y-2">
                      {group.boxes.map((box, index) => {
                        const [x, y, width, height] = box.bbox_xywh;
                        const boxKey = predictionKey(box.run_id, box.id);
                        const selected = selectedKey === boxKey;
                        return (
                          <div
                            key={`${box.run_id}-${box.id}`}
                            data-box-key={boxKey}
                            className={`rounded-lg border p-3 ${selected ? "border-amber-300 bg-amber-400/10" : "border-slate-800 bg-slate-950/80"}`}
                            onClick={() => setSelectedKey(boxKey)}
                          >
                            <div className="text-xs font-medium uppercase tracking-[0.18em] text-slate-500">
                              Box {index + 1}
                            </div>
                            <div className="mt-1 text-xs text-slate-400">
                              {box.outcome} · score {box.score.toFixed(2)} · IoU {box.iou.toFixed(2)}
                            </div>
                            <div className="mt-1 font-mono text-[11px] text-slate-400">
                              bbox [{x.toFixed(1)}, {y.toFixed(1)}, {width.toFixed(1)}, {height.toFixed(1)}]
                            </div>
                            {predictionRunCount > 1 ? (
                              <div className="mt-1 text-xs" style={{ color: runColors[box.run_id] ?? "#f59e0b" }}>
                                {box.run_name}
                              </div>
                            ) : null}
                          </div>
                        );
                      })}
                    </div>
                  </details>
                ))
              ) : (
                <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-3 text-sm text-slate-400">
                  No predictions for this image.
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

type ImageZoom = { scale: number; x: number; y: number };

function clampZoom(scale: number): number {
  return Math.min(12, Math.max(1, scale));
}

function horizontalPadding(element: HTMLElement): number {
  const style = window.getComputedStyle(element);
  return Number.parseFloat(style.paddingLeft) + Number.parseFloat(style.paddingRight);
}

function verticalPadding(element: HTMLElement): number {
  const style = window.getComputedStyle(element);
  return Number.parseFloat(style.paddingTop) + Number.parseFloat(style.paddingBottom);
}

function fitImageInPane(
  availWidth: number,
  availHeight: number,
  imageWidth: number,
  imageHeight: number
): { width: number; height: number } | null {
  if (availWidth <= 0 || availHeight <= 0 || imageWidth <= 0 || imageHeight <= 0) {
    return null;
  }
  const scale = Math.min(1, availWidth / imageWidth, availHeight / imageHeight);
  return {
    width: Math.max(1, imageWidth * scale),
    height: Math.max(1, imageHeight * scale)
  };
}

function nextImageZoom(current: ImageZoom, nextScale: number, pointerX: number, pointerY: number): ImageZoom {
  if (nextScale <= 1) {
    return { scale: 1, x: 0, y: 0 };
  }
  const ratio = nextScale / current.scale;
  return {
    scale: nextScale,
    x: pointerX - (pointerX - current.x) * ratio,
    y: pointerY - (pointerY - current.y) * ratio
  };
}

function DetailRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-start justify-between gap-3">
      <dt className="text-[11px] uppercase tracking-[0.18em] text-slate-500">{label}</dt>
      <dd className="max-w-[65%] break-all text-right text-sm text-slate-200">{value}</dd>
    </div>
  );
}

function ImageMetadataPanel({
  attributes,
  expanded,
  onExpandedChange
}: {
  attributes?: Record<string, string | number | Array<string | number>>;
  expanded: boolean;
  onExpandedChange: (expanded: boolean) => void;
}) {
  const entries = Object.entries(attributes ?? {});
  return (
    <div className="mt-4 rounded-xl border border-slate-800 bg-slate-900/80 p-3">
      <button
        type="button"
        className="collapse-toggle"
        aria-expanded={expanded}
        onClick={() => onExpandedChange(!expanded)}
      >
        <h4 className="panel-title text-sm font-semibold">Metadata</h4>
        <span className={`collapse-chevron ${expanded ? "rotate-90" : ""}`} aria-hidden="true">
          <svg viewBox="0 0 20 20" className="h-4 w-4 fill-current">
            <path d="M7.2 4.4 12.8 10l-5.6 5.6-1.4-1.4L10 10 5.8 5.8z" />
          </svg>
        </span>
      </button>
      {expanded ? (
        entries.length > 0 ? (
          <dl className="mt-3 space-y-2 text-sm">
            {entries.map(([key, value]) => (
              <DetailRow key={key} label={metadataFieldLabel(key)} value={formatMetadataValue(value)} />
            ))}
          </dl>
        ) : (
          <p className="mt-3 text-sm text-slate-400">This image has no metadata.</p>
        )
      ) : null}
    </div>
  );
}

function metadataFieldLabel(key: string): string {
  const raw = key.replace(/^metadata\./, "");
  return raw
    .split(".")
    .map((part) => part.replace(/_/g, " "))
    .join(" / ");
}

function formatMetadataValue(value: string | number | Array<string | number>): string {
  if (Array.isArray(value)) {
    return value.length === 0 ? "—" : value.map((item) => formatMetadataValue(item)).join(", ");
  }
  if (typeof value === "number" && Number.isInteger(value)) {
    return String(value);
  }
  if (value === "true") {
    return "Yes";
  }
  if (value === "false") {
    return "No";
  }
  return String(value);
}

function BoxLayer({
  image,
  annotations,
  predictions,
  gtMatches,
  showGroundTruth,
  showPredictions,
  colorByError,
  showScores,
  includeScore,
  activeRunId,
  runColors,
  thick,
  selectedKey = null,
  labelScale = 1
}: {
  image: ViewImage;
  annotations: ViewAnnotation[];
  predictions: PredictionBox[];
  gtMatches: Map<number, GtMatch>;
  showGroundTruth: boolean;
  showPredictions: boolean;
  colorByError: boolean;
  showScores: boolean;
  includeScore: boolean;
  activeRunId: string;
  runColors: Record<string, string>;
  thick: boolean;
  selectedKey?: string | null;
  labelScale?: number;
}) {
  return (
    <>
      {showGroundTruth
        ? annotations.map((ann) => {
            const match = gtMatches.get(ann.id);
            const missed = colorByError && (match?.outcome === "fn" || match?.outcome === "localization_miss");
            const mistaken = colorByError && (match?.mistake_score ?? 0) > 0;
            const color = mistaken ? "#f59e0b" : missed ? "#f59e0b" : "#22d3ee";
            const label = mistaken ? `${ann.class_name} ${match?.mistake_score?.toFixed(2)}` : ann.class_name;
            return (
              <BoxFrame
                key={`gt-${ann.id}`}
                image={image}
                bbox={ann.bbox_xywh}
                color={color}
                dashed={colorByError && match?.outcome === "localization_miss"}
                label={label}
                showLabel={showScores || thick}
                thick={thick}
                selected={selectedKey === annotationKey(ann.id)}
                labelScale={labelScale}
              />
            );
          })
        : null}
      {showPredictions
        ? predictions.map((box) => {
            const active = box.run_id === activeRunId;
            const color = active && colorByError ? errorColor(box.outcome) : (runColors[box.run_id] ?? "#f59e0b");
            const label = includeScore ? `${box.class_name} ${box.score.toFixed(2)}` : box.class_name;
            return (
              <BoxFrame
                key={`pred-${box.run_id}-${box.id}`}
                image={image}
                bbox={box.bbox_xywh}
                color={color}
                dashed={active && colorByError && box.outcome === "duplicate"}
                label={label}
                showLabel={showScores || thick}
                thick={thick}
                selected={selectedKey === predictionKey(box.run_id, box.id)}
                labelScale={labelScale}
              />
            );
          })
        : null}
    </>
  );
}

function BoxFrame({
  image,
  bbox,
  color,
  dashed,
  label,
  showLabel,
  thick,
  selected = false,
  labelScale = 1
}: {
  image: ViewImage;
  bbox: [number, number, number, number];
  color: string;
  dashed: boolean;
  label: string;
  showLabel: boolean;
  thick: boolean;
  selected?: boolean;
  labelScale?: number;
}) {
  const [x, y, width, height] = bbox;
  const placeBelow = y / image.height < 0.04;
  const scale = labelScale > 0 ? labelScale : 1;
  const stroke = (selected ? 3 : thick ? 2 : 1) / scale;
  return (
    <div
      className="absolute"
      style={{
        left: `${(x / image.width) * 100}%`,
        top: `${(y / image.height) * 100}%`,
        width: `${(width / image.width) * 100}%`,
        height: `${(height / image.height) * 100}%`,
        outlineStyle: dashed ? "dashed" : "solid",
        outlineWidth: stroke,
        outlineColor: color,
        zIndex: selected ? 2 : 0,
        boxShadow: selected
          ? `0 0 0 ${2 / scale}px #f8fafc, 0 0 0 ${4 / scale}px rgba(2,6,23,0.9)`
          : `0 0 0 ${1 / scale}px rgba(2,6,23,0.75)`
      }}
    >
      {showLabel ? (
        <div
          className="absolute left-0 z-10 w-max whitespace-nowrap rounded-sm px-1 py-0.5 text-[10px] font-semibold leading-none text-slate-950"
          style={{
            backgroundColor: color,
            top: placeBelow ? "100%" : "auto",
            bottom: placeBelow ? "auto" : "100%",
            transform: scale === 1 ? undefined : `scale(${1 / scale})`,
            transformOrigin: placeBelow ? "left top" : "left bottom"
          }}
        >
          {label}
        </div>
      ) : null}
    </div>
  );
}

function PolygonLayer({ image, annotations }: { image: ViewImage; annotations: ViewAnnotation[] }) {
  const rings = annotations.filter((annotation) => annotation.polygon && annotation.polygon.length > 0);
  if (rings.length === 0) {
    return null;
  }
  return (
    <svg
      className="pointer-events-none absolute inset-0 h-full w-full"
      viewBox={`0 0 ${image.width} ${image.height}`}
      preserveAspectRatio="none"
    >
      {rings.map((annotation) =>
        (annotation.polygon ?? []).map((ring, index) => {
          const points = [];
          for (let cursor = 0; cursor + 1 < ring.length; cursor += 2) {
            points.push(`${ring[cursor]},${ring[cursor + 1]}`);
          }
          return (
            <polygon
              key={`${annotation.id}-${index}`}
              points={points.join(" ")}
              fill="rgba(34,211,238,0.15)"
              stroke="#22d3ee"
              strokeWidth={Math.max(image.width, image.height) / 400}
            />
          );
        })
      )}
    </svg>
  );
}

function annotationKey(id: number): string {
  return `gt:${id}`;
}

const FALSE_POSITIVE_OUTCOMES = new Set(["background", "class_confusion", "duplicate"]);
const FALSE_NEGATIVE_OUTCOMES = new Set(["fn", "localization_miss"]);

function groundTruthVisible(match: GtMatch | undefined, boxOutcomes: string[]): boolean {
  if (boxOutcomes.length === 0) {
    return true;
  }
  const outcome = match?.outcome;
  if (boxOutcomes.includes("tp") && outcome === "tp") {
    return true;
  }
  if (boxOutcomes.includes("fn") && outcome != null && FALSE_NEGATIVE_OUTCOMES.has(outcome)) {
    return true;
  }
  return false;
}

function predictionVisible(box: PredictionBox, boxOutcomes: string[]): boolean {
  if (boxOutcomes.length === 0) {
    return true;
  }
  if (boxOutcomes.includes("tp") && box.outcome === "tp") {
    return true;
  }
  if (boxOutcomes.includes("fp") && FALSE_POSITIVE_OUTCOMES.has(box.outcome)) {
    return true;
  }
  return false;
}

function predictionKey(runId: string, id: number): string {
  return `pred:${runId}:${id}`;
}

function pointInBox(bbox: [number, number, number, number], x: number, y: number): boolean {
  const [left, top, width, height] = bbox;
  return x >= left && y >= top && x <= left + width && y <= top + height;
}

function boxesAtPoint(
  annotations: ViewAnnotation[],
  predictions: PredictionBox[],
  showGroundTruth: boolean,
  showPredictions: boolean,
  x: number,
  y: number
): string[] {
  const hits: { key: string; area: number }[] = [];
  if (showGroundTruth) {
    for (const annotation of annotations) {
      if (pointInBox(annotation.bbox_xywh, x, y)) {
        const [, , width, height] = annotation.bbox_xywh;
        hits.push({ key: annotationKey(annotation.id), area: width * height });
      }
    }
  }
  if (showPredictions) {
    for (const box of predictions) {
      if (pointInBox(box.bbox_xywh, x, y)) {
        const [, , width, height] = box.bbox_xywh;
        hits.push({ key: predictionKey(box.run_id, box.id), area: width * height });
      }
    }
  }
  hits.sort((left, right) => left.area - right.area || left.key.localeCompare(right.key));
  return hits.map((hit) => hit.key);
}

function nextBoxKey(hits: string[], current: string | null): string | null {
  if (hits.length === 0) {
    return null;
  }
  const index = current ? hits.indexOf(current) : -1;
  if (index === -1) {
    return hits[0];
  }
  return hits[(index + 1) % hits.length];
}

function errorColor(outcome: string): string {
  if (outcome === "tp") {
    return "#22c55e";
  }
  if (outcome === "class_confusion") {
    return "#d946ef";
  }
  if (outcome === "duplicate") {
    return "#fb7185";
  }
  return "#ef4444";
}
