"use client";

import { type KeyboardEvent, useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

import { CloseButton } from "@/components/CloseButton";
import { api, type BrowseEntry, type BrowsePlace, type PredictionRun, type TaskStatus } from "@/lib/api";

export type PredictionSettings = {
  activeRunId: string;
  visibleRunIds: string[];
  scoreThreshold: number;
  iouThreshold: number;
  ignoredText: string;
  classes: string[];
  minWidth: number | null;
  maxWidth: number | null;
  minHeight: number | null;
  maxHeight: number | null;
  metric: "miss_rate" | "mean_iou" | "fp_count" | "f1" | "mistakenness";
  confusionGt: string | null;
  confusionPred: string | null;
  minSide: number | null;
  maxSide: number | null;
  rankEnabled: boolean;
  percentile: number;
  worst: boolean;
  falseAlarms: boolean;
  compareRunId: string;
  scoreBin: number | null;
  showGroundTruth: boolean;
  showPredictions: boolean;
  colorByError: boolean;
  showScores: boolean;
  boxOutcomes: string[];
  failureOutcomes: string[];
  maxCrops: number;
};

export const PREDICTION_RUN_COLORS = ["#f59e0b", "#a855f7", "#4ade80", "#38bdf8", "#fb7185", "#f97316"];

export const BOX_OUTCOME_FILTERS = [
  { id: "tp", label: "True Positive" },
  { id: "fp", label: "False Positive" },
  { id: "fn", label: "False Negative" }
];

export const FAILURE_OUTCOMES = [
  { id: "tp", label: "True positive" },
  { id: "background", label: "Background FP" },
  { id: "class_confusion", label: "Class confusion" },
  { id: "duplicate", label: "Duplicate" },
  { id: "fn", label: "False negative" },
  { id: "localization_miss", label: "Poor localization" }
];

export function defaultPredictionSettings(): PredictionSettings {
  return {
    activeRunId: "",
    visibleRunIds: [],
    scoreThreshold: 0.3,
    iouThreshold: 0.5,
    ignoredText: "ignore, delete_label",
    classes: [],
    minWidth: null,
    maxWidth: null,
    minHeight: null,
    maxHeight: null,
    metric: "miss_rate",
    confusionGt: null,
    confusionPred: null,
    minSide: null,
    maxSide: null,
    rankEnabled: false,
    percentile: 10,
    worst: true,
    falseAlarms: false,
    compareRunId: "",
    scoreBin: null,
    showGroundTruth: true,
    showPredictions: true,
    colorByError: false,
    showScores: true,
    boxOutcomes: [],
    failureOutcomes: ["background", "fn"],
    maxCrops: 2000
  };
}

export function PredictionPanel({
  runs,
  settings,
  classNames,
  widthLimit,
  heightLimit,
  path,
  datasetPath,
  name,
  busy,
  loadTask,
  onPathChange,
  onNameChange,
  onLoad,
  onSettingsChange,
  onDelete,
  onEmbed,
  embedTask
}: {
  runs: PredictionRun[];
  settings: PredictionSettings;
  classNames: string[];
  widthLimit: number;
  heightLimit: number;
  path: string;
  datasetPath: string;
  name: string;
  busy: boolean;
  loadTask: TaskStatus | null;
  onPathChange: (value: string) => void;
  onNameChange: (value: string) => void;
  onLoad: () => void;
  onSettingsChange: (update: PredictionSettings | ((current: PredictionSettings) => PredictionSettings)) => void;
  onDelete: (runId: string) => void;
  onEmbed: () => void;
  embedTask: TaskStatus | null;
}) {
  const [scoreDraft, setScoreDraft] = useState(settings.scoreThreshold);
  const [iouDraft, setIouDraft] = useState(settings.iouThreshold);
  const [widthDraft, setWidthDraft] = useState(() => rangeFromBounds(settings.minWidth, settings.maxWidth, widthLimit));
  const [heightDraft, setHeightDraft] = useState(() => rangeFromBounds(settings.minHeight, settings.maxHeight, heightLimit));
  const [browsing, setBrowsing] = useState(false);

  useEffect(() => {
    setScoreDraft(settings.scoreThreshold);
  }, [settings.scoreThreshold]);

  useEffect(() => {
    setIouDraft(settings.iouThreshold);
  }, [settings.iouThreshold]);

  useEffect(() => {
    setWidthDraft(rangeFromBounds(settings.minWidth, settings.maxWidth, widthLimit));
  }, [settings.minWidth, settings.maxWidth, widthLimit]);

  useEffect(() => {
    setHeightDraft(rangeFromBounds(settings.minHeight, settings.maxHeight, heightLimit));
  }, [settings.minHeight, settings.maxHeight, heightLimit]);

  function update(patch: Partial<PredictionSettings>) {
    onSettingsChange((current) => ({ ...current, ...patch }));
  }

  function commitScore() {
    update({ scoreThreshold: scoreDraft });
  }

  function commitIou() {
    update({ iouThreshold: iouDraft });
  }

  function commitWidth(range: SizeRange) {
    const width = boundsFromRange(range, widthLimit);
    const height = boundsFromRange(heightDraft, heightLimit);
    update({
      minWidth: width.min,
      maxWidth: width.max,
      minHeight: height.min,
      maxHeight: height.max
    });
  }

  function commitHeight(range: SizeRange) {
    const width = boundsFromRange(widthDraft, widthLimit);
    const height = boundsFromRange(range, heightLimit);
    update({
      minWidth: width.min,
      maxWidth: width.max,
      minHeight: height.min,
      maxHeight: height.max
    });
  }

  function selectRun(runId: string) {
    if (!runId) {
      update({ activeRunId: "", visibleRunIds: [] });
      return;
    }
    update({
      activeRunId: runId,
      visibleRunIds: [runId],
      compareRunId: settings.compareRunId === runId ? "" : settings.compareRunId
    });
  }

  return (
    <div className="mt-4 space-y-4">
      <PredictionRunSelect
        runs={runs}
        activeRunId={settings.activeRunId}
        busy={busy}
        onSelect={selectRun}
        onDelete={onDelete}
      />
      <div className="space-y-2">
        <div className="flex gap-2">
          <input
            className="input-surface min-w-0 flex-1 px-3 py-2 text-sm"
            placeholder="/path/to/detections.json"
            value={path}
            onChange={(event) => onPathChange(event.target.value)}
          />
          <button
            type="button"
            className="action-button-secondary shrink-0 px-3 py-2 text-sm font-medium"
            onClick={() => setBrowsing(true)}
            disabled={busy}
          >
            Browse
          </button>
        </div>
        <input
          className="input-surface w-full px-3 py-2 text-sm"
          placeholder="Run name, optional"
          value={name}
          onChange={(event) => onNameChange(event.target.value)}
        />
        <button type="button" className="action-button w-full px-3 py-2 text-sm font-medium" onClick={onLoad} disabled={busy || !path.trim()}>
          {busy ? "Loading predictions..." : "Import prediction file"}
        </button>
        {loadTask && loadTask.state !== "done" ? (
          <PredictionLoadProgress
            state={loadTask.state}
            progress={loadTask.progress}
            completed={loadTask.completed}
            total={loadTask.total}
            message={loadTask.message}
          />
        ) : null}
      </div>
      {browsing ? (
        <DirectoryBrowser
          initialPath={path}
          datasetPath={datasetPath}
          onSelect={(selected) => {
            onPathChange(selected);
            setBrowsing(false);
          }}
          onClose={() => setBrowsing(false)}
        />
      ) : null}
      <label className="block text-xs text-slate-400">
        Score threshold {scoreDraft.toFixed(2)}
        <input
          type="range"
          min={0}
          max={1}
          step={0.01}
          value={scoreDraft}
          onChange={(event) => setScoreDraft(Number(event.target.value))}
          onPointerUp={commitScore}
          onKeyUp={commitScore}
          className="mt-1 w-full"
        />
      </label>
      <label className="block text-xs text-slate-400">
        IoU threshold {iouDraft.toFixed(2)}
        <input
          type="range"
          min={0.05}
          max={0.95}
          step={0.05}
          value={iouDraft}
          onChange={(event) => setIouDraft(Number(event.target.value))}
          onPointerUp={commitIou}
          onKeyUp={commitIou}
          className="mt-1 w-full"
        />
      </label>
      <p className="text-xs text-slate-500">
        Width and height select which boxes the metrics use. Leave both sliders at full span to include every box. Metrics refresh when you release a slider, same as score and IoU.
      </p>
      <SizeRangeControl
        title="Box width"
        range={widthDraft}
        limit={widthLimit}
        onChange={setWidthDraft}
        onCommit={commitWidth}
      />
      <SizeRangeControl
        title="Box height"
        range={heightDraft}
        limit={heightLimit}
        onChange={setHeightDraft}
        onCommit={commitHeight}
      />
      <label className="block text-xs text-slate-400">
        Ignored classes
        <input
          className="input-surface mt-1 w-full px-3 py-2 text-sm"
          value={settings.ignoredText}
          onChange={(event) => update({ ignoredText: event.target.value })}
        />
      </label>
      <div className="grid grid-cols-2 gap-2 text-xs text-slate-300">
        <Toggle label="Ground truth" checked={settings.showGroundTruth} onChange={(showGroundTruth) => update({ showGroundTruth })} />
        <Toggle label="Predictions" checked={settings.showPredictions} onChange={(showPredictions) => update({ showPredictions })} />
        <Toggle label="Color by error" checked={settings.colorByError} onChange={(colorByError) => update({ colorByError })} />
        <Toggle label="Scores" checked={settings.showScores} onChange={(showScores) => update({ showScores })} />
      </div>
      <div>
        <p className="text-xs text-slate-400">
          Show boxes by match. Leave all unchecked to show every ground-truth and prediction box.
        </p>
        <div className="mt-2 grid grid-cols-1 gap-2 text-xs text-slate-300">
          {BOX_OUTCOME_FILTERS.map((outcome) => (
            <Toggle
              key={outcome.id}
              label={outcome.label}
              checked={settings.boxOutcomes.includes(outcome.id)}
              onChange={() => {
                const boxOutcomes = settings.boxOutcomes.includes(outcome.id)
                  ? settings.boxOutcomes.filter((value) => value !== outcome.id)
                  : [...settings.boxOutcomes, outcome.id];
                update({ boxOutcomes });
              }}
            />
          ))}
        </div>
      </div>
      <div>
        <p className="text-xs text-slate-400">
          Slice classes. Checked classes are the only predictions drawn, and the metrics combine just those classes with the score, IoU, and box-size sliders. Ground truth still follows the dataset filters.
        </p>
        <div className="mt-2 max-h-40 space-y-1 overflow-y-auto">
          {classNames.map((className) => (
            <label key={className} className="flex items-center gap-2 text-sm text-slate-300">
              <input
                type="checkbox"
                checked={settings.classes.includes(className)}
                onChange={() => {
                  const classes = settings.classes.includes(className)
                    ? settings.classes.filter((value) => value !== className)
                    : [...settings.classes, className];
                  update({ classes });
                }}
              />
              {className}
            </label>
          ))}
        </div>
      </div>
      <div className={`rounded-xl border p-3 ${settings.rankEnabled ? "border-cyan-400/45 bg-cyan-400/5" : "border-slate-800"}`}>
        <div className="text-xs text-slate-300">
          <Toggle label="Show percentile" checked={settings.rankEnabled} onChange={(rankEnabled) => update({ rankEnabled })} />
        </div>
        <fieldset
          disabled={!settings.rankEnabled}
          className={`mt-3 min-w-0 space-y-3 border-0 p-0 ${settings.rankEnabled ? "" : "opacity-40"}`}
        >
          <div className="grid grid-cols-2 gap-2">
            <label className="text-xs text-slate-400">
              Rank by
              <select
                className="input-surface mt-1 w-full px-2 py-2 text-sm"
                value={settings.metric}
                onChange={(event) => update({ metric: event.target.value as PredictionSettings["metric"] })}
              >
                <option value="miss_rate">Miss rate</option>
                <option value="mean_iou">Mean IoU</option>
                <option value="fp_count">False positives</option>
                <option value="f1">F1</option>
                <option value="mistakenness">Likely wrong labels</option>
              </select>
            </label>
            <label className="text-xs text-slate-400">
              Sort by
              <select
                className="input-surface mt-1 w-full px-2 py-2 text-sm"
                value={settings.worst ? "worst" : "best"}
                onChange={(event) => update({ worst: event.target.value === "worst" })}
              >
                <option value="best">Best</option>
                <option value="worst">Worst</option>
              </select>
            </label>
          </div>
          <label className="block text-xs text-slate-400">
            Percentile {settings.percentile}
            <input
              type="range"
              min={1}
              max={100}
              step={1}
              value={settings.percentile}
              onChange={(event) => update({ percentile: Number(event.target.value) })}
              className="mt-2 w-full"
            />
          </label>
        </fieldset>
      </div>
      <div className="text-xs text-slate-300">
        <Toggle
          label="Show false-alarm images"
          checked={settings.falseAlarms}
          onChange={(falseAlarms) => update({ falseAlarms })}
        />
      </div>
      <label className="block text-xs text-slate-400">
        Disagreement against
        <select
          className="input-surface mt-1 w-full px-2 py-2 text-sm"
          value={settings.compareRunId}
          onChange={(event) => update({ compareRunId: event.target.value })}
        >
          <option value="">None</option>
          {runs.filter((run) => run.id !== settings.activeRunId).map((run) => (
            <option key={run.id} value={run.id}>{run.name}</option>
          ))}
        </select>
      </label>
      {settings.scoreBin != null ? (
        <button type="button" className="text-xs text-cyan-200" onClick={() => update({ scoreBin: null })}>
          Clear score-bin filter ({settings.scoreBin + 1} of 15)
        </button>
      ) : null}
      <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-3">
        <p className="text-xs text-slate-400">Embed crops from the current slice. The cap of {settings.maxCrops} is split across the checked outcomes.</p>
        <div className="mt-2 space-y-1">
          {FAILURE_OUTCOMES.map((outcome) => (
            <label key={outcome.id} className="flex items-center gap-2 text-xs text-slate-300">
              <input
                type="checkbox"
                checked={settings.failureOutcomes.includes(outcome.id)}
                onChange={() => {
                  const failureOutcomes = settings.failureOutcomes.includes(outcome.id)
                    ? settings.failureOutcomes.filter((value) => value !== outcome.id)
                    : [...settings.failureOutcomes, outcome.id];
                  update({ failureOutcomes });
                }}
              />
              {outcome.label}
            </label>
          ))}
        </div>
        <label className="mt-2 block text-xs text-slate-400">
          Max crops
          <input
            className="input-surface mt-1 w-full px-3 py-2 text-sm"
            inputMode="numeric"
            value={String(settings.maxCrops)}
            onChange={(event) => update({ maxCrops: Math.max(1, Number(event.target.value) || 1) })}
          />
        </label>
        <button
          type="button"
          className="action-button-secondary mt-3 w-full px-3 py-2 text-sm font-medium"
          onClick={onEmbed}
          disabled={!settings.activeRunId || busy || cropEmbedRunning(embedTask)}
        >
          {cropEmbedRunning(embedTask) ? "Embedding crops..." : "Embed crops"}
        </button>
        {embedTask && embedTask.state !== "done" ? <CropEmbedProgress task={embedTask} /> : null}
      </div>
    </div>
  );
}

function PredictionRunSelect({
  runs,
  activeRunId,
  busy,
  onSelect,
  onDelete
}: {
  runs: PredictionRun[];
  activeRunId: string;
  busy: boolean;
  onSelect: (runId: string) => void;
  onDelete: (runId: string) => void;
}) {
  const [menuOpen, setMenuOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const activeRun = runs.find((run) => run.id === activeRunId) ?? null;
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
    function closeOnEscape(event: globalThis.KeyboardEvent) {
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

  const menuLabel = activeRun
    ? predictionRunCaption(activeRun)
    : runs.length === 0
      ? "No saved predictions"
      : "No predictions";

  function removeRun(run: PredictionRun) {
    const label = run.name.trim() || predictionRunCaption(run);
    if (!window.confirm(`Delete prediction "${label}"?`)) {
      return;
    }
    onDelete(run.id);
  }

  return (
    <div className="text-xs text-slate-400" ref={menuRef}>
      Load predictions
      <div className="mt-1">
        <button
          type="button"
          className="input-surface flex w-full min-w-0 items-center justify-between gap-2 overflow-hidden px-3 py-2 text-left text-sm disabled:opacity-50"
          disabled={runs.length === 0 || busy}
          aria-expanded={menuOpen}
          aria-haspopup="listbox"
          onClick={() => setMenuOpen((current) => !current)}
        >
          <span className="flex min-w-0 items-center gap-2">
            {activeRun ? <PredictionRunDot run={activeRun} runs={runs} /> : null}
            <span className="min-w-0 truncate">{menuLabel}</span>
          </span>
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
              aria-selected={!activeRun}
              className={`w-full px-3 py-2 text-left text-sm hover:bg-slate-800 ${
                !activeRun ? "text-cyan-200" : "text-slate-200"
              }`}
              onClick={() => {
                setMenuOpen(false);
                if (activeRun) {
                  onSelect("");
                }
              }}
            >
              No predictions
            </button>
            {runs.map((run) => {
              const caption = predictionRunCaption(run);
              const selected = run.id === activeRunId;
              return (
                <div key={run.id} role="option" aria-selected={selected} className="flex items-stretch">
                  <button
                    type="button"
                    className={`flex min-w-0 flex-1 items-center gap-2 px-3 py-2 text-left text-sm hover:bg-slate-800 ${
                      selected ? "text-cyan-200" : "text-slate-200"
                    }`}
                    onClick={() => {
                      setMenuOpen(false);
                      onSelect(run.id);
                    }}
                  >
                    <PredictionRunDot run={run} runs={runs} />
                    <span className="min-w-0 truncate">{caption}</span>
                  </button>
                  <button
                    type="button"
                    className="shrink-0 px-3 text-base font-semibold leading-none text-red-500 hover:bg-red-950/50 hover:text-red-400"
                    aria-label={`Delete ${caption}`}
                    onClick={() => removeRun(run)}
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
  );
}

function PredictionRunDot({ run, runs }: { run: PredictionRun; runs: PredictionRun[] }) {
  const index = Math.max(0, runs.findIndex((candidate) => candidate.id === run.id));
  const color = PREDICTION_RUN_COLORS[index % PREDICTION_RUN_COLORS.length];
  return <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ backgroundColor: color }} />;
}

function predictionRunCaption(run: PredictionRun): string {
  const count = `${run.detection_count.toLocaleString()} boxes`;
  const scores = run.score_max > 0 || run.score_min > 0
    ? `scores ${run.score_min.toFixed(2)}–${run.score_max.toFixed(2)}`
    : "";
  const unknown = run.unknown_image_count > 0 ? `${run.unknown_image_count.toLocaleString()} unknown images` : "";
  const detail = [formatPredictionRunTime(run.created_at), count, scores, unknown].filter((part) => part.length > 0).join(" · ");
  const name = run.name.trim();
  return name ? `${name} · ${detail}` : detail;
}

function formatPredictionRunTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return "";
  }
  return date.toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

type SizeRange = { min: number; max: number };

function SizeRangeControl({
  title,
  range,
  limit,
  onChange,
  onCommit
}: {
  title: string;
  range: SizeRange;
  limit: number;
  onChange: (range: SizeRange) => void;
  onCommit: (range: SizeRange) => void;
}) {
  const safeLimit = Math.max(1, limit);
  const latest = useRef(range);
  latest.current = range;
  const minPercent = (range.min / safeLimit) * 100;
  const maxPercent = (range.max / safeLimit) * 100;
  const open = range.min <= 0 && range.max >= safeLimit;

  function change(next: SizeRange) {
    latest.current = next;
    onChange(next);
  }

  return (
    <div className="text-xs text-slate-400">
      <div className="flex items-center justify-between gap-3">
        <span>{title}</span>
        <span className="tabular-nums text-slate-300">
          {open ? "Any size" : `${range.min}–${range.max}px`}
        </span>
      </div>
      <div className="range-slider mt-2">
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
          aria-label={`${title} minimum`}
          onChange={(event) => change({ min: Math.min(Number(event.target.value), range.max), max: range.max })}
          onPointerUp={() => onCommit(latest.current)}
          onKeyUp={() => onCommit(latest.current)}
        />
        <input
          className="range-slider__input"
          type="range"
          min={0}
          max={safeLimit}
          step={1}
          value={range.max}
          aria-label={`${title} maximum`}
          onChange={(event) => change({ min: range.min, max: Math.max(Number(event.target.value), range.min) })}
          onPointerUp={() => onCommit(latest.current)}
          onKeyUp={() => onCommit(latest.current)}
        />
      </div>
    </div>
  );
}

function rangeFromBounds(min: number | null, max: number | null, limit: number): SizeRange {
  const safeLimit = Math.max(1, limit);
  const nextMin = Math.max(0, Math.min(min ?? 0, safeLimit));
  const nextMax = Math.max(nextMin, Math.min(max ?? safeLimit, safeLimit));
  return { min: nextMin, max: nextMax };
}

function boundsFromRange(range: SizeRange, limit: number): { min: number | null; max: number | null } {
  const safeLimit = Math.max(1, limit);
  return {
    min: range.min <= 0 ? null : range.min,
    max: range.max >= safeLimit ? null : range.max
  };
}

function cropEmbedRunning(task: TaskStatus | null): boolean {
  return task?.state === "queued" || task?.state === "running";
}

function CropEmbedProgress({ task }: { task: TaskStatus }) {
  const fraction = cropEmbedFraction(task.progress, task.message);
  const failed = task.state === "failed";
  const waiting = !failed && fraction <= 0;

  return (
    <div className="mt-3 rounded-xl border border-slate-800 bg-slate-950/80 p-3">
      <div className="mb-2 flex items-center justify-between gap-3">
        <p className="text-xs uppercase tracking-[0.16em] text-slate-500">Embedding crops</p>
        <span className="font-mono text-sm tabular-nums text-slate-200">
          {waiting ? "…" : `${Math.round(fraction * 100)}%`}
        </span>
      </div>
      <div className="h-2 overflow-hidden rounded-full bg-slate-800">
        <div
          className={`h-full rounded-full transition-[width] duration-300 ${
            failed ? "bg-rose-500" : "bg-cyan-400"
          } ${waiting ? "w-full animate-pulse opacity-60" : ""}`}
          style={waiting ? undefined : { width: `${fraction * 100}%` }}
        />
      </div>
      <p className="mt-2 text-sm text-slate-300">{task.message || "Starting..."}</p>
    </div>
  );
}

function cropEmbedFraction(progress: number, message: string): number {
  const match = message.match(/(\d[\d,]*)\s+of\s+(\d[\d,]*)/);
  let phase = Number.isFinite(progress) ? Math.min(1, Math.max(0, progress)) : 0;
  if (match) {
    const done = Number(match[1].replaceAll(",", ""));
    const total = Number(match[2].replaceAll(",", ""));
    if (Number.isFinite(done) && Number.isFinite(total) && total > 0) {
      phase = Math.min(1, Math.max(0, done / total));
    }
  }
  if (message.startsWith("Embedded")) {
    return 0.5 + phase * 0.5;
  }
  if (message.startsWith("Cropp")) {
    return phase * 0.5;
  }
  return 0;
}

function Toggle({
  label,
  checked,
  onChange
}: {
  label: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
}) {
  return (
    <label className="flex items-center gap-2">
      <input type="checkbox" checked={checked} onChange={(event) => onChange(event.target.checked)} />
      {label}
    </label>
  );
}

export function DirectoryBrowser({
  initialPath,
  datasetPath,
  onSelect,
  onClose,
  mode = "file",
  title = "Choose a JSON file",
  eyebrow = "Prediction file"
}: {
  initialPath: string;
  datasetPath: string;
  onSelect: (path: string) => void;
  onClose: () => void;
  mode?: "file" | "folder";
  title?: string;
  eyebrow?: string;
}) {
  const dialogRef = useRef<HTMLDivElement>(null);
  const highlightRef = useRef<HTMLButtonElement>(null);
  const placesLoaded = useRef(false);
  const mounted = useRef(true);
  const [currentPath, setCurrentPath] = useState("");
  const [parent, setParent] = useState<string | null>(null);
  const [entries, setEntries] = useState<BrowseEntry[]>([]);
  const [places, setPlaces] = useState<BrowsePlace[]>([]);
  const [draft, setDraft] = useState("");
  const [filter, setFilter] = useState("");
  const [highlight, setHighlight] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  const datasetDirectory = directoryOf(datasetPath);
  const crumbs = crumbsFor(currentPath);
  const query = filter.trim().toLowerCase();
  const visible = mode === "folder" ? entries.filter((entry) => entry.kind === "dir") : entries;
  const filtered = query ? visible.filter((entry) => entry.name.toLowerCase().includes(query)) : visible;
  const rows: BrowseRow[] = parent ? [{ name: "..", path: parent, kind: "dir", up: true }, ...filtered] : filtered;
  const highlighted = rows.find((row) => row.path === highlight) ?? null;

  async function openDirectory(path?: string, selectName?: string) {
    setLoading(true);
    setError("");
    setFilter("");
    try {
      const result = await api.browseFiles(path);
      if (!mounted.current) {
        return;
      }
      const selected = selectName ? result.entries.find((entry) => entry.name === selectName) : undefined;
      setCurrentPath(result.path);
      setDraft(result.path);
      setParent(result.parent);
      setEntries(result.entries);
      setHighlight(selected?.path ?? "");
      if (!placesLoaded.current) {
        placesLoaded.current = true;
        if (result.places && result.places.length > 0) {
          setPlaces(withDatasetPlace(result.places, datasetDirectory));
        } else {
          void loadFallbackPlaces(datasetDirectory)
            .then((fallback) => {
              if (mounted.current) {
                setPlaces(fallback);
              }
            })
            .catch(() => {
              if (mounted.current) {
                setPlaces(withDatasetPlace([{ name: "Computer", path: "/" }], datasetDirectory));
              }
            });
        }
      }
    } catch (browseError) {
      if (!mounted.current) {
        return;
      }
      setError(browseError instanceof Error ? browseError.message : String(browseError));
    } finally {
      if (mounted.current) {
        setLoading(false);
      }
    }
  }

  useEffect(() => {
    mounted.current = true;
    const typed = initialPath.trim();
    if (mode === "folder") {
      void openDirectory(typed || undefined);
    } else if (typed) {
      const location = pathParent(typed);
      if (location) {
        void openDirectory(location.parent, location.name);
      } else {
        void openDirectory(typed);
      }
    } else if (datasetDirectory) {
      const location = pathParent(datasetPath.trim());
      const fileName = datasetPath.trim().toLowerCase().endsWith(".json") ? location?.name : undefined;
      void openDirectory(datasetDirectory, fileName);
    } else {
      void openDirectory();
    }
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      mounted.current = false;
      document.body.style.overflow = previousOverflow;
    };
    // Open from the path in the box, without descending into that folder.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!loading) {
      dialogRef.current?.focus();
    }
  }, [loading, currentPath]);

  useEffect(() => {
    highlightRef.current?.scrollIntoView({ block: "nearest" });
  }, [highlight, currentPath, filter]);

  function activate(row: BrowseRow) {
    if (row.kind === "dir") {
      void openDirectory(row.path);
      return;
    }
    onSelect(row.path);
  }

  function moveHighlight(delta: number) {
    if (rows.length === 0) {
      return;
    }
    const current = rows.findIndex((row) => row.path === highlight);
    const start = current < 0 ? (delta > 0 ? -1 : 0) : current;
    const next = (start + delta + rows.length) % rows.length;
    setHighlight(rows[next].path);
  }

  function onDialogKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    const target = event.target as HTMLElement;
    const inField = target.dataset.role === "path" || target.dataset.role === "filter";
    if (event.key === "Escape") {
      event.preventDefault();
      onClose();
      return;
    }
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      moveHighlight(event.key === "ArrowDown" ? 1 : -1);
      return;
    }
    if (event.key === "Enter" && target.dataset.role !== "path") {
      event.preventDefault();
      if (highlighted) {
        activate(highlighted);
      }
      return;
    }
    if (event.key === "Backspace" && parent && (!inField || (target instanceof HTMLInputElement && target.value === ""))) {
      event.preventDefault();
      void openDirectory(parent);
    }
  }

  function goToDraft() {
    const typed = draft.trim();
    if (!typed) {
      void openDirectory();
      return;
    }
    if (typed.toLowerCase().endsWith(".json")) {
      const location = pathParent(typed);
      if (location) {
        void openDirectory(location.parent, location.name);
        return;
      }
    }
    void openDirectory(typed);
  }

  const dialog = (
    <div className="fixed inset-0 z-[80] flex items-center justify-center bg-slate-950/75 p-4" onClick={onClose}>
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="prediction-browser-title"
        tabIndex={-1}
        className="flex h-[min(680px,88vh)] w-full max-w-3xl flex-col rounded-2xl border border-slate-800 bg-slate-950 p-4 shadow-[0_30px_80px_rgba(2,6,23,0.65)] outline-none"
        onClick={(event) => event.stopPropagation()}
        onKeyDown={onDialogKeyDown}
      >
        <div className="flex items-start justify-between gap-3">
          <div>
            <p className="text-xs uppercase tracking-[0.16em] text-slate-500">{eyebrow}</p>
            <h3 id="prediction-browser-title" className="mt-1 text-lg font-semibold text-slate-100">
              {title}
            </h3>
            {mode === "folder" ? (
              <p className="mt-1 max-w-md text-sm text-slate-400">
                Open a folder to look inside it. Use this folder when it is the one that contains the images.
              </p>
            ) : null}
          </div>
          <CloseButton onClick={onClose} />
        </div>
        {places.length > 0 ? (
          <div className="mt-3 flex gap-2 overflow-x-auto pb-1">
            {places.map((place) => {
              const active = currentPath === place.path;
              return (
                <button
                  key={place.path}
                  type="button"
                  title={place.path}
                  className={`shrink-0 rounded-full border px-3 py-1 text-xs ${
                    active
                      ? "border-cyan-400/60 bg-cyan-400/10 text-cyan-100"
                      : "border-slate-700 text-slate-300 hover:border-slate-500"
                  }`}
                  onClick={() => void openDirectory(place.path)}
                >
                  {place.name}
                </button>
              );
            })}
          </div>
        ) : null}
        <div className="mt-3 flex items-start gap-2">
          <button
            type="button"
            className="action-button-secondary shrink-0 px-3 py-1.5 text-sm"
            disabled={!parent || loading}
            onClick={() => parent && void openDirectory(parent)}
          >
            Up
          </button>
          <nav aria-label="Current folder" className="flex min-w-0 flex-1 flex-wrap items-center gap-1">
            {crumbs.map((crumb, index) => {
              const last = index === crumbs.length - 1;
              return (
                <span key={crumb.path} className="flex min-w-0 items-center gap-1">
                  {index > 0 ? <span className="text-slate-600">/</span> : null}
                  <button
                    type="button"
                    title={crumb.path}
                    className={`max-w-[11rem] truncate rounded px-1.5 py-0.5 text-left text-sm ${
                      last ? "text-slate-100" : "text-cyan-100 hover:bg-slate-800"
                    }`}
                    onClick={() => void openDirectory(crumb.path)}
                  >
                    {crumb.name}
                  </button>
                </span>
              );
            })}
          </nav>
        </div>
        <form
          className="mt-3 flex gap-2"
          onSubmit={(event) => {
            event.preventDefault();
            goToDraft();
          }}
        >
          <input
            data-role="path"
            className="input-surface min-w-0 flex-1 px-3 py-2 font-mono text-sm"
            value={draft}
            aria-label="Folder path"
            onChange={(event) => setDraft(event.target.value)}
          />
          <button type="submit" className="action-button-secondary px-3 py-2 text-sm font-medium">
            Go
          </button>
        </form>
        <input
          data-role="filter"
          className="input-surface mt-2 w-full px-3 py-2 text-sm"
          value={filter}
          placeholder="Filter this folder"
          aria-label="Filter this folder"
          onChange={(event) => setFilter(event.target.value)}
        />
        <div className="mt-3 min-h-0 flex-1 overflow-y-auto rounded-xl border border-slate-800 bg-slate-900/70">
          {loading ? <p className="p-3 text-sm text-slate-400">Reading directory…</p> : null}
          {error ? <p className="p-3 text-sm text-rose-300">{error}</p> : null}
          {!loading && !error && filtered.length === 0 ? (
            <p className="p-3 text-sm text-slate-400">
              {query ? `Nothing matches "${filter.trim()}".` : mode === "folder" ? "No folders here." : "No folders or JSON files here."}
            </p>
          ) : null}
          <ul>
            {rows.map((entry) => {
              const active = entry.path === highlight;
              return (
                <li key={`${entry.up ? "up" : "entry"}-${entry.path}`}>
                  <button
                    ref={active ? highlightRef : undefined}
                    type="button"
                    title={entry.path}
                    className={`flex w-full items-center justify-between gap-3 px-3 py-2 text-left text-sm ${
                      active ? "bg-cyan-400/15" : "hover:bg-slate-800/80"
                    }`}
                    onClick={() => {
                      setHighlight(entry.path);
                      if (entry.kind === "dir") {
                        void openDirectory(entry.path);
                      }
                    }}
                    onDoubleClick={() => {
                      if (entry.kind === "file") {
                        onSelect(entry.path);
                      }
                    }}
                  >
                    <span className={entry.kind === "dir" ? "truncate text-cyan-100" : "truncate text-slate-100"}>
                      {entry.up ? ".." : entry.name}
                    </span>
                    <span className="shrink-0 text-[11px] uppercase tracking-[0.14em] text-slate-500">
                      {entry.up ? "Up" : entry.kind === "dir" ? "Folder" : "JSON"}
                    </span>
                  </button>
                </li>
              );
            })}
          </ul>
        </div>
        <div className="mt-3 flex items-center justify-between gap-3">
          <p className="min-w-0 truncate font-mono text-xs text-slate-400">
            {mode === "folder"
              ? currentPath || "Open the image folder"
              : highlighted && highlighted.kind === "file"
                ? highlighted.path
                : "Select a JSON file"}
          </p>
          <button
            type="button"
            className="action-button shrink-0 px-3 py-2 text-sm font-medium disabled:opacity-40"
            disabled={mode === "folder" ? !currentPath || loading : !highlighted || highlighted.kind !== "file"}
            onClick={() => {
              if (mode === "folder") {
                if (currentPath) {
                  onSelect(currentPath);
                }
                return;
              }
              if (highlighted && highlighted.kind === "file") {
                onSelect(highlighted.path);
              }
            }}
          >
            {mode === "folder" ? "Use this folder" : "Use this file"}
          </button>
        </div>
      </div>
    </div>
  );

  // The predictions card uses backdrop-filter, which would trap a fixed dialog in the sidebar.
  if (typeof document === "undefined") {
    return null;
  }
  return createPortal(dialog, document.body);
}

type BrowseRow = BrowseEntry & { up?: boolean };

function pathParent(path: string): { parent: string; name: string } | null {
  const trimmed = path.trim().replace(/\/+$/, "");
  if (!trimmed || trimmed === "/") {
    return null;
  }
  const slash = trimmed.lastIndexOf("/");
  if (slash < 0) {
    return null;
  }
  return {
    parent: slash === 0 ? "/" : trimmed.slice(0, slash),
    name: trimmed.slice(slash + 1)
  };
}

function directoryOf(path: string): string | null {
  const trimmed = path.trim();
  if (!trimmed) {
    return null;
  }
  if (trimmed.toLowerCase().endsWith(".json")) {
    return pathParent(trimmed)?.parent ?? null;
  }
  return trimmed.replace(/\/+$/, "") || "/";
}

function crumbsFor(path: string): BrowsePlace[] {
  if (!path) {
    return [];
  }
  const crumbs: BrowsePlace[] = [{ name: "Computer", path: "/" }];
  let current = "";
  for (const part of path.split("/").filter(Boolean)) {
    current += `/${part}`;
    crumbs.push({ name: part, path: current });
  }
  return crumbs;
}

function withDatasetPlace(places: BrowsePlace[], datasetDirectory: string | null): BrowsePlace[] {
  const next = datasetDirectory ? [{ name: "Dataset", path: datasetDirectory }, ...places] : places;
  return dedupePlaces(next);
}

function dedupePlaces(places: BrowsePlace[]): BrowsePlace[] {
  const seen = new Set<string>();
  const result: BrowsePlace[] = [];
  for (const place of places) {
    if (seen.has(place.path)) {
      continue;
    }
    seen.add(place.path);
    result.push(place);
  }
  return result;
}

async function loadFallbackPlaces(datasetDirectory: string | null): Promise<BrowsePlace[]> {
  const places: BrowsePlace[] = [];
  try {
    const home = await api.browseFiles();
    places.push({ name: "Home", path: home.path });
  } catch {
    // Home stays unavailable when the listing fails.
  }
  try {
    const media = await api.browseFiles("/media");
    for (const entry of media.entries) {
      if (entry.kind !== "dir") {
        continue;
      }
      try {
        const nested = await api.browseFiles(entry.path);
        const dirs = nested.entries.filter((item) => item.kind === "dir").slice(0, 8);
        if (dirs.length > 0) {
          places.push(...dirs.map((dir) => ({ name: dir.name, path: dir.path })));
        } else {
          places.push({ name: entry.name, path: entry.path });
        }
      } catch {
        places.push({ name: entry.name, path: entry.path });
      }
    }
  } catch {
    // /media is absent on some machines.
  }
  places.push({ name: "Computer", path: "/" });
  return withDatasetPlace(places, datasetDirectory);
}

function PredictionLoadProgress({
  state,
  progress,
  completed,
  total,
  message
}: {
  state: TaskStatus["state"];
  progress: number;
  completed?: number | null;
  total?: number | null;
  message: string;
}) {
  const samplesRef = useRef<PaceSample[]>([]);
  const phaseRef = useRef("");
  const [now, setNow] = useState(() => Date.now());
  const fraction = Math.min(1, Math.max(0, progress));
  const phase = progressPhase(message);
  const counts = boxCounts(message, completed, total);

  useEffect(() => {
    if (phase !== phaseRef.current) {
      phaseRef.current = phase;
      samplesRef.current = [];
    }
    const samples = samplesRef.current;
    const last = samples[samples.length - 1];
    const moved = counts
      ? !last || last.total !== counts.total || counts.completed > (last.completed ?? -1)
      : !last || fraction > last.progress + 0.001;
    if (moved) {
      samples.push({
        at: Date.now(),
        progress: fraction,
        completed: counts?.completed ?? null,
        total: counts?.total ?? null
      });
      if (samples.length > 40) {
        samples.shift();
      }
    }
  }, [counts, fraction, phase]);

  useEffect(() => {
    if (state !== "running" && state !== "queued") {
      return;
    }
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [state]);

  const estimate = state === "running" || state === "queued" ? estimateSecondsLeft(samplesRef.current, now) : null;
  const eta = estimate ? formatTimeLeft(estimate) : null;
  const barColor = state === "failed" ? "bg-rose-500" : "bg-cyan-400";
  const countLabel = counts ? `${counts.completed.toLocaleString()} / ${counts.total.toLocaleString()} boxes` : null;

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-3">
      <div className="mb-2 flex items-center justify-between gap-3">
        <p className="text-xs uppercase tracking-[0.16em] text-slate-500">Loading predictions</p>
        <div className="text-right">
          <span className="font-mono text-sm tabular-nums text-slate-200">{Math.round(fraction * 100)}%</span>
          {eta ? <p className="mt-1 text-xs tabular-nums text-slate-400">{eta}</p> : null}
        </div>
      </div>
      <div className="h-2 overflow-hidden rounded-full bg-slate-800">
        <div className={`h-full rounded-full transition-[width] duration-300 ${barColor}`} style={{ width: `${fraction * 100}%` }} />
      </div>
      {countLabel ? <p className="mt-2 font-mono text-sm tabular-nums text-slate-100">{countLabel}</p> : null}
      <p className="mt-2 text-sm text-slate-300">{message || "Starting..."}</p>
    </div>
  );
}

type PaceSample = { at: number; progress: number; completed: number | null; total: number | null };

function progressPhase(message: string): string {
  if (message.startsWith("Saving")) {
    return "save";
  }
  if (message.startsWith("Reading file")) {
    return "read";
  }
  return "parse";
}

function boxCounts(
  message: string,
  completed: number | null | undefined,
  total: number | null | undefined
): { completed: number; total: number } | null {
  if (!/box/i.test(message)) {
    return null;
  }
  if (typeof completed === "number" && typeof total === "number" && total > 0) {
    return { completed, total };
  }
  const match = message.match(/([\d,]+)\s+\/\s+([\d,]+)/);
  if (!match) {
    return null;
  }
  return {
    completed: Number(match[1].replaceAll(",", "")),
    total: Number(match[2].replaceAll(",", ""))
  };
}

function estimateSecondsLeft(samples: PaceSample[], now: number): { seconds: number | null; stalled: boolean } {
  const measured = samples.filter((sample) => sample.progress > 0 && sample.progress < 1);
  if (measured.length < 2) {
    return { seconds: null, stalled: false };
  }
  const latest = measured[measured.length - 1];
  const sinceLast = (now - latest.at) / 1000;
  const recent = measured.filter((sample) => latest.at - sample.at <= 20_000 && latest.at - sample.at > 0);
  const earlier = recent.length > 0 ? recent[0] : measured[0];
  const byCount = latest.completed != null && earlier.completed != null && latest.total != null && latest.total === earlier.total;
  const done = byCount ? (latest.completed ?? 0) - (earlier.completed ?? 0) : latest.progress - earlier.progress;
  const elapsed = (latest.at - earlier.at) / 1000;
  if (done <= 0 || elapsed <= 0) {
    return { seconds: null, stalled: sinceLast > 4 };
  }
  const remainingUnits = byCount ? (latest.total ?? 0) - (latest.completed ?? 0) : 1 - latest.progress;
  const remaining = remainingUnits / (done / elapsed);
  if (sinceLast > 4 && sinceLast > remaining * 0.75) {
    return { seconds: null, stalled: true };
  }
  return { seconds: Math.max(0, remaining - sinceLast), stalled: false };
}

function formatTimeLeft(estimate: { seconds: number | null; stalled: boolean }): string {
  if (estimate.seconds === null) {
    return estimate.stalled ? "Still working…" : "Estimating time left…";
  }
  const remaining = Math.max(0, Math.round(estimate.seconds));
  if (remaining < 60) {
    return remaining <= 1 ? "About 1s left" : `About ${remaining}s left`;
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
