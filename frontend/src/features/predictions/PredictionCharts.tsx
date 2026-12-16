"use client";

import { useState, type ReactNode } from "react";
import ReactECharts from "echarts-for-react";

import type { PredictionSummary } from "@/lib/api";

const CHART_TEXT = "#94a3b8";
const CHART_LINE = "#334155";
const CLASS_TABLE_LIMIT = 20;

export function PredictionCharts({
  summary,
  colors,
  activeRunId,
  onClassSelect,
  onScoreSelect,
  onBinSelect,
  onConfusionSelect,
  onSizeBinSelect,
  selectedConfusion,
  selectedSizeLabel
}: {
  summary: PredictionSummary;
  colors: Record<string, string>;
  activeRunId: string;
  onClassSelect: (className: string) => void;
  onScoreSelect: (score: number) => void;
  onBinSelect: (index: number) => void;
  onConfusionSelect: (gtClass: string, predClass: string) => void;
  onSizeBinSelect: (low: number, high: number | null, label: string) => void;
  selectedConfusion: { gt: string; pred: string } | null;
  selectedSizeLabel: string | null;
}) {
  const active = summary.runs.find((run) => run.run_id === activeRunId) ?? summary.runs[0];
  const [classesExpanded, setClassesExpanded] = useState(false);
  if (!active) {
    return null;
  }
  const colorFor = (runId: string, index: number) => colors[runId] ?? ["#f59e0b", "#a855f7", "#4ade80"][index % 3];
  const selectedClasses = new Set(summary.class_names ?? []);
  const classRows = [...active.per_class].sort(
    (left, right) =>
      right.tp + right.fn - (left.tp + left.fn) ||
      right.fp - left.fp ||
      left.class_name.localeCompare(right.class_name)
  );
  const visibleClassRows = classesExpanded
    ? classRows
    : classRows.filter((row, index) => index < CLASS_TABLE_LIMIT || selectedClasses.has(row.class_name));

  return (
    <section className="card space-y-4 p-4">
      <div className="flex flex-wrap gap-3">
        {summary.runs.map((run, index) => (
          <div key={run.run_id} className="min-w-[180px] flex-1 rounded-xl border border-slate-800 bg-slate-950/80 p-3">
            <div className="flex items-center gap-2 text-sm font-medium text-slate-100">
              <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: colorFor(run.run_id, index) }} />
              {run.run_name}
            </div>
            <p className="mt-2 text-xs text-slate-400">
              P {formatMetric(run.precision)} · R {formatMetric(run.recall)} · F1 {formatMetric(run.f1)}
            </p>
            <p className="mt-1 text-xs text-slate-500">
              AP50 {formatMetric(run.ap50)} · AP50:95 {formatMetric(run.ap50_95)} · ECE {formatMetric(run.ece)}
            </p>
            <p className="mt-1 text-xs text-slate-500">
              TP {run.tp} · FP {run.fp} · FN {run.fn}
            </p>
          </div>
        ))}
      </div>
      {metricSliceLabel(summary) ? (
        <p className="text-xs text-slate-400">{metricSliceLabel(summary)}</p>
      ) : null}
      {summary.note ? <p className="text-xs text-amber-200/90">{summary.note}</p> : null}
      <div className="overflow-x-auto">
        <table className="w-full min-w-[640px] text-left text-xs text-slate-300">
          <thead className="text-[11px] uppercase tracking-[0.16em] text-slate-500">
            <tr>
              <th className="py-2 pr-3">Class</th>
              <th className="py-2 pr-3">P</th>
              <th className="py-2 pr-3">R</th>
              <th className="py-2 pr-3">F1</th>
              <th className="py-2 pr-3">AP50</th>
              <th className="py-2 pr-3">TP</th>
              <th className="py-2 pr-3">FP</th>
              <th className="py-2">FN</th>
            </tr>
          </thead>
          <tbody>
            {visibleClassRows.map((row) => (
              <tr
                key={row.class_name}
                className={`border-t border-slate-800 ${
                  selectedClasses.size > 0 && selectedClasses.has(row.class_name) ? "bg-cyan-400/10" : ""
                }`}
              >
                <td className="py-2 pr-3">
                  <button type="button" className="text-cyan-200" onClick={() => onClassSelect(row.class_name)}>
                    {row.class_name}
                  </button>
                </td>
                <td className="py-2 pr-3">{formatMetric(row.precision)}</td>
                <td className="py-2 pr-3">{formatMetric(row.recall)}</td>
                <td className="py-2 pr-3">{formatMetric(row.f1)}</td>
                <td className="py-2 pr-3">{formatMetric(row.ap50)}</td>
                <td className="py-2 pr-3">{row.tp}</td>
                <td className="py-2 pr-3">{row.fp}</td>
                <td className="py-2">{row.fn}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <ClassTableToggle
        total={classRows.length}
        expanded={classesExpanded}
        onToggle={() => setClassesExpanded((current) => !current)}
      />
      <div className="grid gap-4 xl:grid-cols-2">
        <ChartCard title={chartTitle(summary, "precision-recall")}>
          <ReactECharts
            style={{ height: 280 }}
            option={prOption(summary, colorFor)}
            onEvents={{ click: (params: { data?: number[] }) => onCurveClick(params, onScoreSelect) }}
          />
        </ChartCard>
        <ChartCard title={chartTitle(summary, "calibration")}>
          <ReactECharts
            style={{ height: 280 }}
            option={calibrationOption(summary, colorFor)}
            onEvents={{
              click: (params: { seriesType?: string; dataIndex?: number }) => {
                if (params.seriesType === "bar" && typeof params.dataIndex === "number") {
                  onBinSelect(params.dataIndex);
                }
              }
            }}
          />
        </ChartCard>
      </div>
      <div>
        <p className="text-xs uppercase tracking-[0.16em] text-slate-500">Recall by longer side</p>
        <div className="mt-2 flex flex-wrap gap-2">
          {active.size_bins.map((bin) => (
            <button
              key={bin.label}
              type="button"
              className={`rounded-lg border px-3 py-2 text-left text-xs text-slate-300 ${
                selectedSizeLabel === bin.label ? "border-cyan-400/60 bg-cyan-400/10" : "border-slate-800 bg-slate-950/80"
              }`}
              onClick={() => onSizeBinSelect(bin.low, bin.high, bin.label)}
            >
              <div className="text-slate-500">{bin.label} px</div>
              <div>{bin.recall == null ? "—" : `${Math.round(bin.recall * 100)}%`} · {bin.matched}/{bin.gt_count}</div>
            </button>
          ))}
        </div>
      </div>
      {active.confusion.length > 0 ? (
        <div>
          <p className="text-xs uppercase tracking-[0.16em] text-slate-500">Confusion at this operating point</p>
          <div className="mt-2 flex flex-wrap gap-2">
            {active.confusion.slice(0, 12).map((cell) => {
              const selected = selectedConfusion?.gt === cell.gt_class && selectedConfusion.pred === cell.pred_class;
              return (
                <button
                  key={`${cell.gt_class}-${cell.pred_class}`}
                  type="button"
                  className={`rounded-lg border px-3 py-2 text-xs text-slate-300 ${
                    selected ? "border-cyan-400/60 bg-cyan-400/10" : "border-slate-800 bg-slate-950/80"
                  }`}
                  onClick={() => onConfusionSelect(cell.gt_class, cell.pred_class)}
                >
                  {cell.gt_class} → {cell.pred_class} · {cell.count}
                </button>
              );
            })}
          </div>
        </div>
      ) : null}
    </section>
  );
}

function ClassTableToggle({
  total,
  expanded,
  onToggle
}: {
  total: number;
  expanded: boolean;
  onToggle: () => void;
}) {
  const hidden = total - CLASS_TABLE_LIMIT;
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
      {expanded ? `Show first ${CLASS_TABLE_LIMIT}` : `Show ${hidden.toLocaleString()} more`}
    </button>
  );
}

function ChartCard({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-3">
      <p className="mb-2 text-xs uppercase tracking-[0.16em] text-slate-500">{title}</p>
      {children}
    </div>
  );
}

function prOption(summary: PredictionSummary, colorFor: (runId: string, index: number) => string) {
  return {
    backgroundColor: "transparent",
    tooltip: { trigger: "item", backgroundColor: "rgba(2, 6, 23, 0.94)", textStyle: { color: "#e2e8f0" } },
    legend: { data: summary.runs.map((run) => run.run_name), textStyle: { color: CHART_TEXT }, top: 0 },
    grid: { left: 48, right: 16, top: 36, bottom: 36 },
    xAxis: { type: "value", min: 0, max: 1, name: "Recall", nameTextStyle: { color: CHART_TEXT }, axisLabel: { color: CHART_TEXT }, splitLine: { lineStyle: { color: CHART_LINE } } },
    yAxis: { type: "value", min: 0, max: 1, name: "Precision", nameTextStyle: { color: CHART_TEXT }, axisLabel: { color: CHART_TEXT }, splitLine: { lineStyle: { color: CHART_LINE } } },
    series: summary.runs.flatMap((run, index) => {
      const color = colorFor(run.run_id, index);
      return [
        {
          name: run.run_name,
          type: "line",
          showSymbol: false,
          data: run.pr_curve.map((point) => [point.recall, point.precision, point.score]),
          lineStyle: { color, width: 2 },
          itemStyle: { color }
        },
        {
          name: `${run.run_name} @ threshold`,
          type: "scatter",
          data: markerData(run.pr_curve, summary.score_threshold),
          symbolSize: 10,
          itemStyle: { color }
        }
      ];
    })
  };
}

function calibrationOption(summary: PredictionSummary, colorFor: (runId: string, index: number) => string) {
  const bins = summary.runs[0]?.calibration ?? [];
  const labels = bins.map((bin) => `${bin.low.toFixed(2)}-${bin.high.toFixed(2)}`);
  return {
    backgroundColor: "transparent",
    tooltip: { trigger: "axis", backgroundColor: "rgba(2, 6, 23, 0.94)", textStyle: { color: "#e2e8f0" } },
    legend: { textStyle: { color: CHART_TEXT }, top: 0 },
    grid: { left: 48, right: 16, top: 36, bottom: 48 },
    xAxis: { type: "category", data: labels, axisLabel: { color: CHART_TEXT, rotate: 40 } },
    yAxis: { type: "value", min: 0, max: 1, axisLabel: { color: CHART_TEXT }, splitLine: { lineStyle: { color: CHART_LINE } } },
    series: [
      ...summary.runs.map((run, index) => ({
        name: run.run_name,
        type: "bar",
        data: run.calibration.map((bin) => bin.precision),
        itemStyle: { color: colorFor(run.run_id, index) }
      })),
      {
        name: "Confidence",
        type: "line",
        data: bins.map((bin) => (bin.low + bin.high) / 2),
        showSymbol: false,
        lineStyle: { type: "dashed", color: "#cbd5e1" }
      }
    ]
  };
}

function markerData(
  curve: PredictionSummary["runs"][number]["pr_curve"],
  threshold: number
): number[][] {
  let chosen: (typeof curve)[number] | null = null;
  for (const point of curve) {
    if (point.score + 1e-6 >= threshold) {
      chosen = point;
    }
  }
  if (!chosen) {
    return [];
  }
  return [[chosen.recall, chosen.precision, threshold]];
}

function onCurveClick(params: { data?: number[] }, onScoreSelect: (score: number) => void) {
  const score = params.data?.[2];
  if (typeof score === "number") {
    onScoreSelect(Number(score.toFixed(2)));
  }
}

function chartTitle(summary: PredictionSummary, chart: string): string {
  const names = summary.class_names ?? [];
  if (names.length === 1) {
    return `${names[0]} ${chart}`;
  }
  if (names.length > 1) {
    return `Combined ${chart}`;
  }
  if (summary.class_name) {
    return `${summary.class_name} ${chart}`;
  }
  return chart === "precision-recall" ? "Micro precision-recall" : "Micro calibration";
}

function metricSliceLabel(summary: PredictionSummary): string | null {
  const names = summary.class_names ?? [];
  const size = sizeWindowLabel(summary);
  if (names.length === 0 && !size) {
    return null;
  }
  const classText = names.length > 0 ? `combined classes ${names.join(", ")}` : "every class";
  return `Metrics for ${classText}${size ? `, boxes ${size}` : ""}, at the current score and IoU.`;
}

function sizeWindowLabel(summary: PredictionSummary): string | null {
  const parts: string[] = [];
  if (summary.min_width != null || summary.max_width != null) {
    parts.push(`width ${summary.min_width ?? 0}–${summary.max_width ?? "∞"}px`);
  }
  if (summary.min_height != null || summary.max_height != null) {
    parts.push(`height ${summary.min_height ?? 0}–${summary.max_height ?? "∞"}px`);
  }
  return parts.length > 0 ? parts.join(", ") : null;
}

function formatMetric(value: number | null | undefined): string {
  if (value == null || Number.isNaN(value)) {
    return "—";
  }
  return value.toFixed(3);
}
