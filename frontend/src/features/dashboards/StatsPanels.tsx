"use client";

import { useMemo, useState, type ReactNode } from "react";
import ReactECharts from "echarts-for-react";
import type { ObjectCountFilter, ViewResult } from "@/lib/api";

const CLASS_CHART_LIMIT = 20;
const SIZE_BUCKETS = [
  { key: "small", label: "Small", color: "#22d3ee" },
  { key: "medium", label: "Medium", color: "#fbbf24" },
  { key: "large", label: "Large", color: "#34d399" }
] as const;

export function StatsPanels({
  view,
  selectedClasses,
  onClassToggle,
  onClearClassSelection,
  objectCountFilter = null,
  onObjectCountToggle,
  onClearObjectCount,
  embedded = false,
  showImageMetrics = true,
  updating = false
}: {
  view: ViewResult | null;
  selectedClasses: string[];
  onClassToggle: (className: string) => void;
  onClearClassSelection: () => void;
  objectCountFilter?: ObjectCountFilter | null;
  onObjectCountToggle?: (filter: ObjectCountFilter | null) => void;
  onClearObjectCount?: () => void;
  embedded?: boolean;
  showImageMetrics?: boolean;
  updating?: boolean;
}) {
  const classEntries = Object.entries(view?.class_distribution ?? {}).sort(
    (left, right) => right[1] - left[1] || left[0].localeCompare(right[0])
  );
  const [classesExpanded, setClassesExpanded] = useState(false);
  const visibleClassEntries = classesExpanded ? classEntries : classEntries.slice(0, CLASS_CHART_LIMIT);
  const hasClassSelection = selectedClasses.length > 0;
  const selectedClassSet = new Set(selectedClasses);
  const sizeEntries = Object.entries(view?.size_buckets_per_class ?? {})
    .map(([className, buckets]) => ({
      className,
      small: buckets.small ?? 0,
      medium: buckets.medium ?? 0,
      large: buckets.large ?? 0,
      total: (buckets.small ?? 0) + (buckets.medium ?? 0) + (buckets.large ?? 0)
    }))
    .sort((left, right) => right.total - left.total || left.className.localeCompare(right.className));
  const visibleSizeEntries = classesExpanded ? sizeEntries : sizeEntries.slice(0, CLASS_CHART_LIMIT);
  const classChartTotal = Math.max(classEntries.length, sizeEntries.length);
  const imageMetrics = useMemo(() => {
    if (!view || view.images.length === 0) {
      return {
        imageCount: view?.total ?? 0,
        avgWidth: 0,
        avgHeight: 0,
        avgAspectRatio: 0
      };
    }

    const totals = view.images.reduce(
      (accumulator, image) => ({
        width: accumulator.width + image.width,
        height: accumulator.height + image.height,
        aspectRatio: accumulator.aspectRatio + image.aspect_ratio
      }),
      { width: 0, height: 0, aspectRatio: 0 }
    );
    const imageCount = view.images.length;

    return {
      imageCount: view.total,
      avgWidth: totals.width / imageCount,
      avgHeight: totals.height / imageCount,
      avgAspectRatio: totals.aspectRatio / imageCount
    };
  }, [view]);
  const option = {
    backgroundColor: "transparent",
    tooltip: {
      trigger: "item",
      backgroundColor: "rgba(2, 6, 23, 0.94)",
      borderColor: "rgba(56, 189, 248, 0.25)",
      textStyle: { color: "#e2e8f0" }
    },
    grid: { left: 4, right: 16, top: 8, bottom: 36, containLabel: true },
    xAxis: {
      type: "value",
      name: "Instances",
      nameLocation: "middle",
      nameGap: 26,
      nameTextStyle: { color: "#cbd5e1", fontSize: 12, fontWeight: 600 },
      minInterval: 1,
      axisLabel: {
        color: "#cbd5e1",
        fontSize: 12,
        formatter: (value: number) => `${Math.round(value)}`
      },
      axisLine: { show: true, lineStyle: { color: "#475569" } },
      splitLine: { lineStyle: { color: "rgba(51, 65, 85, 0.45)" } }
    },
    yAxis: {
      type: "category",
      inverse: true,
      data: visibleClassEntries.map(([className]) => className),
      axisLabel: { color: "#94a3b8", width: 128, overflow: "truncate" },
      axisLine: { lineStyle: { color: "#334155" } },
      axisTick: { show: false }
    },
    series: [
      {
        type: "bar",
        barMaxWidth: 18,
        data: visibleClassEntries.map(([className, value]) => ({
          value,
          itemStyle: {
            color: hasClassSelection
              ? selectedClassSet.has(className)
                ? "#38bdf8"
                : "rgba(100, 116, 139, 0.5)"
              : "#22c55e",
            borderRadius: [0, 8, 8, 0],
            shadowBlur: selectedClassSet.has(className) ? 16 : 12,
            shadowColor: selectedClassSet.has(className) ? "rgba(56, 189, 248, 0.28)" : "rgba(34, 197, 94, 0.22)"
          }
        })),
        itemStyle: {
          borderRadius: [0, 8, 8, 0],
          shadowBlur: 12,
          shadowColor: "rgba(34, 197, 94, 0.22)"
        },
        emphasis: {
          itemStyle: {
            color: "#38bdf8"
          }
        }
      }
    ]
  };
  const sizeOption = {
    backgroundColor: "transparent",
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "shadow" },
      backgroundColor: "rgba(2, 6, 23, 0.94)",
      borderColor: "rgba(56, 189, 248, 0.25)",
      textStyle: { color: "#e2e8f0" }
    },
    legend: {
      data: SIZE_BUCKETS.map((bucket) => bucket.label),
      top: 0,
      right: 0,
      icon: "roundRect",
      itemWidth: 10,
      itemHeight: 10,
      textStyle: { color: "#94a3b8", fontSize: 11 }
    },
    grid: { left: 4, right: 16, top: 28, bottom: 36, containLabel: true },
    xAxis: {
      type: "value",
      name: "Instances",
      nameLocation: "middle",
      nameGap: 26,
      nameTextStyle: { color: "#cbd5e1", fontSize: 12, fontWeight: 600 },
      minInterval: 1,
      axisLabel: {
        color: "#cbd5e1",
        fontSize: 12,
        formatter: (value: number) => `${Math.round(value)}`
      },
      axisLine: { show: true, lineStyle: { color: "#475569" } },
      splitLine: { lineStyle: { color: "rgba(51, 65, 85, 0.45)" } }
    },
    yAxis: {
      type: "category",
      inverse: true,
      data: visibleSizeEntries.map((entry) => entry.className),
      axisLabel: { color: "#94a3b8", width: 128, overflow: "truncate" },
      axisLine: { lineStyle: { color: "#334155" } },
      axisTick: { show: false }
    },
    series: SIZE_BUCKETS.map((bucket) => ({
      name: bucket.label,
      type: "bar",
      stack: "size",
      barMaxWidth: 18,
      color: bucket.color,
      itemStyle: { color: bucket.color },
      data: visibleSizeEntries.map((entry) => {
        const endBucket = entry.large > 0 ? "large" : entry.medium > 0 ? "medium" : "small";
        const selected = selectedClassSet.has(entry.className);
        return {
          value: entry[bucket.key],
          itemStyle: {
            color: bucket.color,
            borderRadius: endBucket === bucket.key ? [0, 6, 6, 0] : [0, 0, 0, 0],
            opacity: hasClassSelection && !selected ? 0.35 : 1
          }
        };
      }),
      emphasis: { focus: "series" }
    }))
  };
  const objectBins = view?.objects_per_image ?? [];
  const objectCountSelected = (bin: { min_count: number; max_count: number }) =>
    objectCountFilter !== null && objectCountFilter.min === bin.min_count && objectCountFilter.max === bin.max_count;
  const objectCountLabel = objectCountFilter
    ? objectCountFilter.min === objectCountFilter.max
      ? `${objectCountFilter.min} objects`
      : `${objectCountFilter.min}-${objectCountFilter.max} objects`
    : "All densities";
  const objectOption = {
    backgroundColor: "transparent",
    tooltip: {
      trigger: "item",
      backgroundColor: "rgba(2, 6, 23, 0.94)",
      borderColor: "rgba(56, 189, 248, 0.25)",
      textStyle: { color: "#e2e8f0" },
      formatter: (params: { data?: { value?: number; min?: number; max?: number; image_count?: number } }) => {
        const data = params.data;
        const images = data?.image_count ?? data?.value ?? 0;
        const min = data?.min;
        const max = data?.max;
        const objects =
          min == null || max == null
            ? ""
            : min === max
              ? `${min.toLocaleString()} ${min === 1 ? "object" : "objects"}`
              : `${min.toLocaleString()}–${max.toLocaleString()} objects`;
        return `${objects}<br/>${images.toLocaleString()} images`;
      }
    },
    grid: {
      left: 84,
      right: 16,
      top: 24,
      bottom: objectBins.length > 10 ? 72 : 40,
      containLabel: false
    },
    xAxis: {
      type: "category",
      name: "Objects",
      nameLocation: "middle",
      nameGap: objectBins.length > 10 ? 54 : 28,
      nameTextStyle: { color: "#cbd5e1", fontSize: 12, fontWeight: 600 },
      data: objectBins.map((bin) => bin.label),
      axisLabel: {
        color: "#94a3b8",
        fontSize: 11,
        interval: 0,
        rotate: objectBins.length > 10 ? 40 : 0
      },
      axisLine: { lineStyle: { color: "#334155" } }
    },
    yAxis: {
      type: "value",
      name: "Images",
      nameLocation: "middle",
      nameGap: 62,
      nameTextStyle: { color: "#cbd5e1", fontSize: 12, fontWeight: 600 },
      minInterval: 1,
      axisLabel: {
        color: "#cbd5e1",
        fontSize: 12,
        margin: 10,
        formatter: (value: number) => formatAxisCount(value)
      },
      axisLine: { show: true, lineStyle: { color: "#475569" } },
      splitLine: { lineStyle: { color: "rgba(51, 65, 85, 0.45)" } }
    },
    series: [
      {
        type: "bar",
        data: objectBins.map((bin) => {
          const selected = objectCountSelected(bin);
          return {
            value: bin.image_count,
            min: bin.min_count,
            max: bin.max_count,
            image_count: bin.image_count,
            itemStyle: {
              color: selected ? "#38bdf8" : "#22c55e",
              borderRadius: [6, 6, 0, 0],
              opacity: objectCountFilter && !selected ? 0.35 : 1
            }
          };
        })
      }
    ]
  };
  const boxCenters = view?.box_centers;
  const heatColumns = boxCenters?.columns ?? 0;
  const heatRows = boxCenters?.rows ?? 0;
  const heatCounts = boxCenters?.counts ?? [];
  const heatMax = heatCounts.reduce((highest, count) => Math.max(highest, count), 0);
  const centerOption = {
    backgroundColor: "transparent",
    tooltip: {
      backgroundColor: "rgba(2, 6, 23, 0.94)",
      borderColor: "rgba(56, 189, 248, 0.25)",
      textStyle: { color: "#e2e8f0" },
      formatter: (params: { data?: number[] }) => {
        const data = params.data;
        if (!data || heatColumns === 0 || heatRows === 0) {
          return "";
        }
        const [column, row, count] = data;
        const x0 = Math.round((column / heatColumns) * 100);
        const x1 = Math.round(((column + 1) / heatColumns) * 100);
        const y0 = Math.round((row / heatRows) * 100);
        const y1 = Math.round(((row + 1) / heatRows) * 100);
        return `${count} boxes<br/>${x0}–${x1}% across · ${y0}–${y1}% down`;
      }
    },
    grid: { left: 64, right: 96, top: 8, bottom: 32 },
    xAxis: {
      type: "category",
      data: Array.from({ length: heatColumns }, (_, index) => String(index)),
      axisLine: { lineStyle: { color: "#334155" } },
      axisTick: { show: false },
      splitArea: { show: false },
      axisLabel: {
        color: "#94a3b8",
        fontSize: 11,
        interval: 0,
        formatter: (value: string) => {
          const index = Number(value);
          if (index === 0) {
            return "Left";
          }
          if (index === heatColumns - 1) {
            return "Right";
          }
          if (index === Math.floor(heatColumns / 2)) {
            return "Center";
          }
          return "";
        }
      }
    },
    yAxis: {
      type: "category",
      inverse: true,
      data: Array.from({ length: heatRows }, (_, index) => String(index)),
      axisLine: { lineStyle: { color: "#334155" } },
      axisTick: { show: false },
      splitArea: { show: false },
      axisLabel: {
        color: "#94a3b8",
        fontSize: 11,
        formatter: (value: string) => {
          const index = Number(value);
          if (index === 0) {
            return "Top";
          }
          if (index === heatRows - 1) {
            return "Bottom";
          }
          if (index === Math.floor(heatRows / 2)) {
            return "Middle";
          }
          return "";
        }
      }
    },
    visualMap: {
      min: 0,
      max: Math.max(heatMax, 1),
      calculable: false,
      orient: "vertical",
      right: 16,
      top: "middle",
      itemHeight: 120,
      text: ["More", "Fewer"],
      textStyle: { color: "#94a3b8", fontSize: 11 },
      inRange: { color: ["#0f172a", "#155e75", "#22d3ee", "#6ee7b7", "#34d399"] }
    },
    series: [
      {
        type: "heatmap",
        data: heatCounts.map((count, index) => [index % Math.max(heatColumns, 1), Math.floor(index / Math.max(heatColumns, 1)), count]),
        itemStyle: { borderColor: "rgba(2, 6, 23, 0.55)", borderWidth: 1 },
        emphasis: {
          itemStyle: { borderColor: "#e0f2fe", borderWidth: 1 }
        }
      }
    ]
  };
  const panelClassName = embedded
    ? "flex min-h-0 flex-col rounded-lg border border-slate-800 bg-slate-900/60 p-2.5"
    : "card flex min-h-0 flex-col p-4";
  const pairPanelClassName = `${panelClassName} xl:row-span-2 xl:grid xl:grid-rows-subgrid`;
  const chartHeight = embedded ? (showImageMetrics ? 190 : 240) : 250;
  const pairedClassHeight = Math.max(
    chartHeight,
    visibleClassEntries.length * 26 + 64,
    visibleSizeEntries.length * 26 + 64
  );

  return (
    <div className={`grid grid-cols-1 items-start gap-2 ${updating ? "opacity-60" : ""} ${showImageMetrics ? "xl:grid-cols-[minmax(0,280px)_minmax(0,1fr)_minmax(0,1fr)]" : "xl:grid-cols-2"}`}>
      {updating ? (
        <p className="xl:col-span-full text-xs uppercase tracking-[0.16em] text-slate-500">Updating view stats</p>
      ) : null}
      {showImageMetrics ? (
        <div className={panelClassName}>
          <h3 className="panel-title text-sm font-semibold">Image Metrics</h3>
          <div className="mt-2 grid grid-cols-2 gap-1.5 text-sm">
            <div className="rounded-lg border border-slate-800 bg-slate-950/80 p-2">
              <div className="subtle-label mb-0.5 text-[10px] uppercase tracking-[0.22em]">Count</div>
              <div className="text-base font-semibold text-slate-100">{imageMetrics.imageCount}</div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/80 p-2">
              <div className="subtle-label mb-0.5 text-[10px] uppercase tracking-[0.22em]">Avg Width</div>
              <div className="text-base font-semibold text-cyan-200">{imageMetrics.avgWidth.toFixed(0)}</div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/80 p-2">
              <div className="subtle-label mb-0.5 text-[10px] uppercase tracking-[0.22em]">Avg Height</div>
              <div className="text-base font-semibold text-cyan-200">{imageMetrics.avgHeight.toFixed(0)}</div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/80 p-2">
              <div className="subtle-label mb-0.5 text-[10px] uppercase tracking-[0.22em]">Aspect Ratio</div>
              <div className="text-base font-semibold text-emerald-200">{imageMetrics.avgAspectRatio.toFixed(2)}</div>
            </div>
          </div>
        </div>
      ) : null}
      <div className="xl:col-span-2">
        <div className="grid grid-cols-1 gap-2 xl:grid-cols-2 xl:grid-rows-[auto_auto]">
          <div className={pairPanelClassName}>
            <div className="mb-1.5 flex shrink-0 items-center justify-between gap-3">
              <h3 className="panel-title text-sm font-semibold">Class Distribution</h3>
              <button
                type="button"
                className="rounded-full border border-slate-700 bg-slate-950/80 px-3 py-1 text-[11px] uppercase tracking-[0.18em] text-slate-400"
                onClick={onClearClassSelection}
              >
                {hasClassSelection ? `${selectedClasses.length} classes selected` : "All classes"}
              </button>
            </div>
            <FillChart minHeight={pairedClassHeight}>
              <ReactECharts
                option={option}
                notMerge
                style={{ height: "100%", width: "100%" }}
                onEvents={{
                  click: (params: { name?: string }) => {
                    if (params.name) {
                      onClassToggle(params.name);
                    }
                  }
                }}
              />
            </FillChart>
          </div>
          <div className={pairPanelClassName}>
            <div className="mb-1.5 flex shrink-0 items-center justify-between gap-3">
              <h3 className="panel-title text-sm font-semibold">Size Buckets</h3>
              <span className="text-[11px] text-slate-500">Small &lt; 32² · Medium &lt; 96² · Large ≥ 96²</span>
            </div>
            <FillChart minHeight={pairedClassHeight}>
              <ReactECharts
                option={sizeOption}
                notMerge
                style={{ height: "100%", width: "100%" }}
                onEvents={{
                  click: (params: { name?: string; componentType?: string }) => {
                    if (params.componentType === "series" && params.name) {
                      onClassToggle(params.name);
                    }
                  }
                }}
              />
            </FillChart>
          </div>
        </div>
        {classChartTotal > CLASS_CHART_LIMIT ? (
          <div className="mt-2 flex justify-center">
            <ChartClassToggle
              total={classChartTotal}
              expanded={classesExpanded}
              onToggle={() => setClassesExpanded((current) => !current)}
            />
          </div>
        ) : null}
      </div>
      <div className="xl:col-span-full">
        <div className="grid grid-cols-1 gap-2 xl:grid-cols-2 xl:grid-rows-[auto_auto]">
          <div className={pairPanelClassName}>
            <div className="mb-1.5 flex shrink-0 items-center justify-between gap-3">
              <h3 className="panel-title text-sm font-semibold">Objects per Image</h3>
              <div className="flex items-center gap-3">
                <span className="text-[11px] text-slate-500">
                  Median {Math.round(view?.objects_per_image_median ?? 0)} · Mean {(view?.objects_per_image_mean ?? 0).toFixed(1)}
                </span>
                <button
                  type="button"
                  className="rounded-full border border-slate-700 bg-slate-950/80 px-3 py-1 text-[11px] uppercase tracking-[0.18em] text-slate-400"
                  onClick={() => onClearObjectCount?.()}
                >
                  {objectCountLabel}
                </button>
              </div>
            </div>
            <FillChart minHeight={chartHeight}>
              <ReactECharts
                option={objectOption}
                style={{ height: "100%", width: "100%" }}
                onEvents={{
                  click: (params: { data?: { min?: number; max?: number; image_count?: number } }) => {
                    const data = params.data;
                    if (!data || typeof data.min !== "number" || typeof data.max !== "number" || !data.image_count) {
                      return;
                    }
                    const next = { min: data.min, max: data.max };
                    const selected = objectCountFilter !== null && objectCountFilter.min === next.min && objectCountFilter.max === next.max;
                    onObjectCountToggle?.(selected ? null : next);
                  }
                }}
              />
            </FillChart>
          </div>
          <div className={pairPanelClassName}>
            <div className="mb-1.5 flex shrink-0 items-center justify-between gap-3">
              <h3 className="panel-title text-sm font-semibold">Box Centers</h3>
              <span className="text-[11px] text-slate-500">Normalized to each image</span>
            </div>
            <FillChart minHeight={chartHeight}>
              <ReactECharts option={centerOption} style={{ height: "100%", width: "100%" }} />
            </FillChart>
          </div>
        </div>
      </div>
    </div>
  );
}

function FillChart({ minHeight, children }: { minHeight: number; children: ReactNode }) {
  return (
    <div className="relative h-full w-full flex-1" style={{ minHeight }}>
      <div className="absolute inset-0">{children}</div>
    </div>
  );
}

function formatAxisCount(value: number): string {
  const rounded = Math.round(value);
  const sign = rounded < 0 ? "-" : "";
  const abs = Math.abs(rounded);
  if (abs >= 1_000_000) {
    return `${sign}${trimScaled(abs / 1_000_000)}M`;
  }
  if (abs >= 1_000) {
    return `${sign}${trimScaled(abs / 1_000)}k`;
  }
  return `${rounded}`;
}

function trimScaled(value: number): string {
  const digits = value >= 100 ? 0 : 1;
  return value.toFixed(digits).replace(/\.0$/, "");
}

function ChartClassToggle({
  total,
  expanded,
  onToggle
}: {
  total: number;
  expanded: boolean;
  onToggle: () => void;
}) {
  const hidden = total - CLASS_CHART_LIMIT;
  if (hidden <= 0) {
    return null;
  }
  return (
    <button
      type="button"
      className="rounded-full border border-slate-700 bg-slate-950/80 px-3 py-1 text-[11px] uppercase tracking-[0.18em] text-slate-400 hover:border-slate-600 hover:text-slate-200"
      aria-expanded={expanded}
      onClick={onToggle}
    >
      {expanded ? `Show first ${CLASS_CHART_LIMIT}` : `Show ${hidden.toLocaleString()} more`}
    </button>
  );
}
