export type LoadStep = {
  id: string;
  label: string;
  state: "pending" | "running" | "done";
  completed: number;
  total: number;
};

export type StepSample = {
  at: number;
  completed: number;
};

const PRIOR_ITEMS_PER_SECOND: Record<string, number> = {
  read: 2,
  prepare_images: 40000,
  prepare_annotations: 80000,
  measure: 20,
  write_images: 3000,
  write_annotations: 1000,
  saved: 2,
  load_gt: 150000,
  load_detections: 80000,
  match: 4000,
  ap: 4000,
  summarize: 1,
  view: 1,
  load: 2,
  filter: 40000,
  rank: 8000,
  stats: 2,
  page: 2,
  overlays: 200
};

export function recordStepSample(previous: StepSample[], completed: number, now: number): StepSample[] {
  const last = previous[previous.length - 1];
  if (last && last.completed === completed) {
    return previous;
  }
  const next = previous.length >= 30 ? previous.slice(previous.length - 29) : previous.slice();
  next.push({ at: now, completed });
  return next;
}

export function visibleLoadSteps(steps: LoadStep[]): LoadStep[] {
  return steps.filter((step) => step.total > 0 || step.state === "running");
}

export function activeStepLabel(steps: LoadStep[]): string {
  const running = steps.find((step) => step.state === "running");
  if (running) {
    return running.label;
  }
  const pending = steps.find((step) => step.state === "pending" && step.total > 0);
  if (pending) {
    return pending.label;
  }
  const done = [...steps].reverse().find((step) => step.state === "done");
  return done ? done.label : "Starting";
}

export function stepFraction(step: LoadStep, samples: StepSample[], now: number): number {
  if (step.state === "done") {
    return 1;
  }
  if (step.total <= 0) {
    return 0;
  }
  const base = Math.min(1, step.completed / step.total);
  if (step.state !== "running") {
    return base;
  }
  const rate = observedRate(samples);
  const last = samples[samples.length - 1];
  if (!rate || !last) {
    return base;
  }
  const elapsed = Math.max(0, (now - last.at) / 1000);
  const projected = Math.min(step.total * 0.98, step.completed + rate * elapsed);
  return Math.max(base, projected / step.total);
}

export function estimateRemainingSeconds(
  steps: LoadStep[],
  samplesById: Record<string, StepSample[]>,
  now: number
): number | null {
  const sized = steps.some((step) => step.total > 0 && step.id !== "read" && step.id !== "saved");
  if (!sized) {
    return null;
  }
  let seconds = 0;
  for (const step of steps) {
    if (step.state === "done" || step.total <= 0) {
      continue;
    }
    const samples = samplesById[step.id] ?? [];
    const measured = step.state === "running" ? observedRate(samples) : null;
    const rate = measured && measured > 0 ? measured : (PRIOR_ITEMS_PER_SECOND[step.id] ?? 1);
    const last = samples[samples.length - 1];
    const elapsed = step.state === "running" && last ? Math.max(0, (now - last.at) / 1000) : 0;
    const projected = measured ? Math.min(step.total * 0.98, step.completed + measured * elapsed) : step.completed;
    seconds += Math.max(0, (step.total - projected) / rate);
  }
  return seconds;
}

export function formatRemaining(seconds: number | null): string {
  if (seconds == null || !Number.isFinite(seconds)) {
    return "Estimating time left…";
  }
  const total = Math.max(0, Math.round(seconds));
  if (total <= 0) {
    return "Less than 1 sec left";
  }
  const minutes = Math.floor(total / 60);
  const rest = total % 60;
  if (minutes <= 0) {
    return total === 1 ? "About 1 sec left" : `About ${total} sec left`;
  }
  return `About ${minutes} min ${rest.toString().padStart(2, "0")} sec left`;
}

function observedRate(samples: StepSample[]): number | null {
  if (samples.length < 2) {
    return null;
  }
  const last = samples[samples.length - 1];
  const recent = samples.filter((sample) => last.at - sample.at <= 30_000);
  const first = recent.length >= 2 ? recent[0] : samples[0];
  const elapsed = (last.at - first.at) / 1000;
  const done = last.completed - first.completed;
  if (elapsed < 0.4 || done <= 0) {
    return null;
  }
  return done / elapsed;
}
