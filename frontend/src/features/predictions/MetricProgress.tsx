"use client";

import { useEffect, useRef, useState } from "react";

import {
  activeStepLabel,
  estimateRemainingSeconds,
  formatRemaining,
  recordStepSample,
  stepFraction,
  visibleLoadSteps,
  type LoadStep,
  type StepSample
} from "@/features/datasets/loadProgress";
import type { TaskStatus } from "@/lib/api";

export function MetricProgress({
  task,
  title = "Calculating metrics",
  pinned = true
}: {
  task: TaskStatus;
  title?: string;
  pinned?: boolean;
}) {
  const [now, setNow] = useState(() => Date.now());
  const samplesRef = useRef<Record<string, StepSample[]>>({});
  const calculating = task.state === "queued" || task.state === "running";

  useEffect(() => {
    samplesRef.current = {};
  }, [task.task_id]);

  useEffect(() => {
    if (!calculating) {
      return;
    }
    const timer = window.setInterval(() => setNow(Date.now()), 250);
    return () => window.clearInterval(timer);
  }, [calculating]);

  useEffect(() => {
    const steps = task.steps;
    if (!steps || steps.length === 0) {
      return;
    }
    const sampledAt = Date.now();
    for (const step of steps) {
      const previous = samplesRef.current[step.id] ?? [];
      samplesRef.current[step.id] = recordStepSample(previous, step.completed, sampledAt);
    }
  }, [task]);

  const steps = visibleLoadSteps((task.steps ?? []) as LoadStep[]);
  const failed = task.state === "failed";
  const current = steps.length > 0 ? activeStepLabel(steps) : task.message || "Starting";
  const remaining = failed || steps.length === 0 ? null : estimateRemainingSeconds(steps, samplesRef.current, now);
  const eta = failed ? "Could not finish" : steps.length === 0 ? "Estimating time left…" : formatRemaining(remaining);

  return (
    <div
      className={
        pinned
          ? "sticky top-0 z-30 rounded-xl border border-cyan-900/80 bg-slate-950 p-3 shadow-[0_16px_40px_rgba(2,6,23,0.9)]"
          : "rounded-xl border border-slate-800 bg-slate-950/80 p-3"
      }
    >
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs uppercase tracking-[0.16em] text-slate-500">{title}</p>
          <p className="mt-1 text-sm text-slate-100">{failed ? task.message || "Could not calculate metrics." : current}</p>
        </div>
        <p className="shrink-0 text-right font-mono text-xs tabular-nums text-slate-300">{eta}</p>
      </div>
      {steps.length > 0 ? (
        <ul className="mt-3 space-y-3">
          {steps.map((step) => {
            const samples = samplesRef.current[step.id] ?? [];
            const fraction = stepFraction(step, samples, now);
            const stepFailed = failed && step.state === "running";
            const barClass = stepFailed ? "bg-rose-500" : step.state === "done" ? "bg-emerald-400" : "bg-cyan-400";
            const labelClass = stepFailed
              ? "text-rose-200"
              : step.state === "running"
                ? "text-cyan-100"
                : step.state === "done"
                  ? "text-slate-300"
                  : "text-slate-500";
            return (
              <li key={step.id}>
                <div className="mb-1 flex items-center justify-between gap-3">
                  <span className={`text-xs ${labelClass}`}>
                    {step.state === "running" ? "Current · " : ""}
                    {step.label}
                  </span>
                  <span className="font-mono text-[11px] tabular-nums text-slate-400">{stepCount(step)}</span>
                </div>
                <div
                  className="h-2.5 overflow-hidden rounded-full bg-slate-800"
                  role="progressbar"
                  aria-valuemin={0}
                  aria-valuemax={Math.max(step.total, 1)}
                  aria-valuenow={step.completed}
                  aria-valuetext={step.label}
                  aria-label={step.label}
                >
                  <div className={`h-full rounded-full ${barClass}`} style={{ width: `${fraction * 100}%` }} />
                </div>
              </li>
            );
          })}
        </ul>
      ) : (
        <div className="mt-3 h-2.5 overflow-hidden rounded-full bg-slate-800">
          <div className={`h-full rounded-full ${failed ? "bg-rose-500" : "bg-cyan-400"}`} style={{ width: failed ? "100%" : "8%" }} />
        </div>
      )}
    </div>
  );
}

function stepCount(step: LoadStep): string {
  if (step.total <= 0) {
    return step.state === "running" ? "Working" : "Done";
  }
  return `${step.completed.toLocaleString()} / ${step.total.toLocaleString()}`;
}
