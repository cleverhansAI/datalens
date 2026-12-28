import type {
  GtMatch,
  PredictionBox,
  PredictionFilter,
  ViewFilter,
  ViewResult,
  ViewSpec
} from "@/lib/api";

export type CatalogImage = ViewResult["images"][number];
export type CatalogAnnotation = ViewResult["annotations"][number];

export type SessionCatalog = {
  images: Map<number, CatalogImage>;
  annotations: Map<number, CatalogAnnotation>;
  annotationsByImage: Map<number, CatalogAnnotation[]>;
  predictions: Map<string, PredictionBox>;
  gtMatches: Map<number, GtMatch>;
};

export function emptyCatalog(): SessionCatalog {
  return {
    images: new Map(),
    annotations: new Map(),
    annotationsByImage: new Map(),
    predictions: new Map(),
    gtMatches: new Map()
  };
}

export function rememberView(catalog: SessionCatalog, view: ViewResult): void {
  for (const image of view.images) {
    catalog.images.set(image.id, image);
  }
  for (const annotation of view.annotations) {
    catalog.annotations.set(annotation.id, annotation);
  }
  catalog.annotationsByImage = new Map();
  for (const annotation of catalog.annotations.values()) {
    const current = catalog.annotationsByImage.get(annotation.image_id) ?? [];
    current.push(annotation);
    catalog.annotationsByImage.set(annotation.image_id, current);
  }
  for (const box of view.predictions ?? []) {
    catalog.predictions.set(`${box.run_id}:${box.id}`, box);
  }
  for (const match of view.gt_matches ?? []) {
    catalog.gtMatches.set(match.annotation_id, match);
  }
}

export function viewCacheKey(
  datasetId: string,
  spec: ViewSpec,
  predictionFilter: PredictionFilter | null
): string {
  return JSON.stringify({
    datasetId,
    filters: spec.filters,
    sort_by: spec.sort_by ?? null,
    sort_desc: spec.sort_desc ?? false,
    unit: spec.unit ?? "image",
    similarity: spec.similarity ?? null,
    predictionFilter
  });
}

export function canEvaluateLocally(spec: ViewSpec, predictionFilter: PredictionFilter | null): boolean {
  if (spec.similarity) {
    return false;
  }
  if (predictionFilter && predictionSelectionActive(predictionFilter)) {
    return false;
  }
  return true;
}

export function optimisticViewFromCatalog(
  catalog: SessionCatalog,
  spec: ViewSpec,
  pageSize: number
): ViewResult | null {
  if (catalog.images.size === 0) {
    return null;
  }
  const imageFilters = spec.filters.filter((clause) => isImageFilter(clause.field));
  const annotationFilters = spec.filters.filter((clause) => isAnnotationFilter(clause.field));
  const tagFilters = spec.filters.filter((clause) => clause.field === "tag");
  const countFilters = spec.filters.filter((clause) => clause.field === "object_count");

  let images = Array.from(catalog.images.values()).filter((image) =>
    imageFilters.every((clause) => imageMatches(image, clause))
  );
  let annotations: CatalogAnnotation[] = [];
  if (annotationFilters.length > 0) {
    const keptIds = new Set(images.map((image) => image.id));
    annotations = Array.from(catalog.annotations.values()).filter(
      (annotation) =>
        keptIds.has(annotation.image_id) && annotationFilters.every((clause) => annotationMatches(annotation, clause))
    );
    const imageIds = new Set(annotations.map((annotation) => annotation.image_id));
    images = images.filter((image) => imageIds.has(image.id));
  } else {
    const imageIds = new Set(images.map((image) => image.id));
    annotations = Array.from(catalog.annotations.values()).filter((annotation) => imageIds.has(annotation.image_id));
  }

  if (tagFilters.length > 0) {
    images = images.filter((image) => {
      const imageTags = new Set(image.tags ?? []);
      const boxTags = new Set((catalog.annotationsByImage.get(image.id) ?? []).flatMap((annotation) => annotation.tags ?? []));
      const tags = new Set([...imageTags, ...boxTags]);
      return tagFilters.every((clause) => tagMatches(tags, clause));
    });
    const kept = new Set(images.map((image) => image.id));
    annotations = annotations.filter((annotation) => kept.has(annotation.image_id));
  }

  if (countFilters.length > 0) {
    const counts = new Map<number, number>();
    for (const annotation of annotations) {
      counts.set(annotation.image_id, (counts.get(annotation.image_id) ?? 0) + 1);
    }
    images = images.filter((image) => countFilters.every((clause) => matchesValue(counts.get(image.id) ?? 0, clause)));
    const kept = new Set(images.map((image) => image.id));
    annotations = annotations.filter((annotation) => kept.has(annotation.image_id));
  }

  if (spec.sort_by) {
    const sortBy = spec.sort_by;
    images = [...images].sort((left, right) => {
      const leftValue = (left as Record<string, unknown>)[sortBy];
      const rightValue = (right as Record<string, unknown>)[sortBy];
      if (typeof leftValue === "number" && typeof rightValue === "number") {
        return spec.sort_desc ? rightValue - leftValue : leftValue - rightValue;
      }
      return String(leftValue ?? "").localeCompare(String(rightValue ?? "")) * (spec.sort_desc ? -1 : 1);
    });
  } else {
    images = [...images].sort((left, right) => left.id - right.id);
  }

  const unit = spec.unit === "object" ? "object" : "image";
  const pageImages = unit === "object" ? images : images.slice(0, pageSize);
  const pageAnnotations = unit === "object" ? annotations.slice(0, pageSize) : annotations.filter((annotation) =>
    pageImages.some((image) => image.id === annotation.image_id)
  );
  const pageImageIds = new Set(
    unit === "object" ? pageAnnotations.map((annotation) => annotation.image_id) : pageImages.map((image) => image.id)
  );
  const visibleImages = unit === "object" ? images.filter((image) => pageImageIds.has(image.id)) : pageImages;
  const predictions = Array.from(catalog.predictions.values()).filter((box) => pageImageIds.has(box.image_id));
  const gtMatches = Array.from(catalog.gtMatches.values()).filter((match) =>
    pageAnnotations.some((annotation) => annotation.id === match.annotation_id)
  );

  return {
    total: images.length,
    unit,
    total_annotations: annotations.length,
    class_distribution: {},
    size_buckets_per_class: {},
    objects_per_image: [],
    objects_per_image_mean: 0,
    objects_per_image_median: 0,
    box_centers: { columns: 0, rows: 0, counts: [] },
    groups: [],
    images: visibleImages,
    annotations: pageAnnotations,
    predictions,
    gt_matches: gtMatches
  };
}

function predictionSelectionActive(filter: PredictionFilter): boolean {
  return Boolean(
    filter.percentile != null ||
      filter.false_alarms ||
      filter.compare_run_id ||
      filter.score_bin != null ||
      filter.confusion_gt ||
      filter.confusion_pred ||
      filter.min_width != null ||
      filter.max_width != null ||
      filter.min_height != null ||
      filter.max_height != null ||
      filter.max_side != null ||
      filter.min_side != null ||
      filter.classes.length > 0
  );
}

function isImageFilter(field: string): boolean {
  return field === "directory" || field === "id" || field === "blur" || field === "brightness" || field === "avg_hue" || field.startsWith("attr.");
}

function isAnnotationFilter(field: string): boolean {
  return field === "class" || field === "area" || field === "bbox_width" || field === "bbox_height";
}

function imageMatches(image: CatalogImage, clause: ViewFilter): boolean {
  if (clause.field === "directory") {
    return matchesValue(image.directory_name, clause);
  }
  if (clause.field === "id") {
    return matchesValue(image.id, clause);
  }
  if (clause.field === "blur" || clause.field === "brightness") {
    const value = image[clause.field];
    return value != null && matchesValue(value, clause);
  }
  if (clause.field.startsWith("attr.")) {
    return matchesAttribute(image.attributes?.[clause.field.slice(5)], clause);
  }
  return true;
}

function annotationMatches(annotation: CatalogAnnotation, clause: ViewFilter): boolean {
  if (clause.field === "class") {
    return matchesValue(annotation.class_name, clause);
  }
  if (clause.field === "area") {
    return matchesValue(annotation.area, clause);
  }
  if (clause.field === "bbox_width") {
    return matchesValue(annotation.bbox_xywh[2], clause);
  }
  if (clause.field === "bbox_height") {
    return matchesValue(annotation.bbox_xywh[3], clause);
  }
  return true;
}

function tagMatches(tags: Set<string>, clause: ViewFilter): boolean {
  if (clause.operator === "eq") {
    return tags.has(String(clause.value));
  }
  if (clause.operator === "in") {
    const values = Array.isArray(clause.value) ? clause.value : [clause.value];
    return values.some((value) => tags.has(String(value)));
  }
  if (clause.operator === "contains") {
    const needle = String(clause.value).toLowerCase();
    return Array.from(tags).some((tag) => tag.toLowerCase().includes(needle));
  }
  return matchesValue(Array.from(tags)[0] ?? "", clause);
}

function matchesAttribute(value: unknown, clause: ViewFilter): boolean {
  if (Array.isArray(value)) {
    if (clause.operator === "eq") {
      return value.some((item) => attributeText(item) === attributeText(clause.value));
    }
    if (clause.operator === "neq") {
      return value.every((item) => attributeText(item) !== attributeText(clause.value));
    }
    if (clause.operator === "in") {
      const wanted = new Set((Array.isArray(clause.value) ? clause.value : [clause.value]).map(attributeText));
      return value.some((item) => wanted.has(attributeText(item)));
    }
    if (clause.operator === "contains") {
      const needle = String(clause.value).toLowerCase();
      return value.some((item) => attributeText(item).toLowerCase().includes(needle));
    }
    if (clause.operator === "gte" || clause.operator === "lte") {
      return value.some((item) => matchesValue(item, clause));
    }
    return false;
  }
  if (value == null) {
    return false;
  }
  if (clause.operator === "eq" || clause.operator === "neq" || clause.operator === "in") {
    if (clause.operator === "in") {
      const wanted = Array.isArray(clause.value) ? clause.value : [clause.value];
      return wanted.some((item) => attributeText(value) === attributeText(item));
    }
    const matched = attributeText(value) === attributeText(clause.value);
    return clause.operator === "eq" ? matched : !matched;
  }
  return matchesValue(value, clause);
}

function attributeText(value: unknown): string {
  if (typeof value === "number" && Number.isInteger(value)) {
    return String(value);
  }
  if (typeof value === "boolean") {
    return value ? "true" : "false";
  }
  return String(value ?? "");
}

function matchesValue(value: unknown, clause: ViewFilter): boolean {
  if (clause.operator === "eq") {
    return value === clause.value;
  }
  if (clause.operator === "neq") {
    return value !== clause.value;
  }
  if (clause.operator === "in") {
    return Array.isArray(clause.value) ? clause.value.includes(value as never) : value === clause.value;
  }
  if (clause.operator === "gte") {
    return Number(value) >= Number(clause.value);
  }
  if (clause.operator === "lte") {
    return Number(value) <= Number(clause.value);
  }
  if (clause.operator === "contains") {
    return String(value ?? "").toLowerCase().includes(String(clause.value).toLowerCase());
  }
  return true;
}
