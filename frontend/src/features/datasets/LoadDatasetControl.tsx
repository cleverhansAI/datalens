"use client";

import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

import { DirectoryBrowser } from "@/features/predictions/PredictionPanel";
import { api, type Dataset, type TaskStatus } from "@/lib/api";

export function LoadDatasetControl({
  suggestedPath,
  onLoaded
}: {
  suggestedPath: string;
  onLoaded: (dataset: Dataset) => void;
}) {
  const [open, setOpen] = useState(false);

  return (
    <>
      <button type="button" className="action-button w-full px-3 py-2 text-sm font-medium" onClick={() => setOpen(true)}>
        Load new dataset
      </button>
      {open ? (
        <LoadDatasetDialog
          suggestedPath={suggestedPath}
          onClose={() => setOpen(false)}
          onLoaded={(dataset) => {
            onLoaded(dataset);
            setOpen(false);
          }}
        />
      ) : null}
    </>
  );
}

function LoadDatasetDialog({
  suggestedPath,
  onClose,
  onLoaded
}: {
  suggestedPath: string;
  onClose: () => void;
  onLoaded: (dataset: Dataset) => void;
}) {
  const alive = useRef(true);
  const nameEdited = useRef(false);
  const [annotationsPath, setAnnotationsPath] = useState("");
  const [imageRoot, setImageRoot] = useState("");
  const [name, setName] = useState("");
  const [browser, setBrowser] = useState<"annotations" | "images" | null>(null);
  const [task, setTask] = useState<TaskStatus | null>(null);
  const [error, setError] = useState("");
  const loading = task?.state === "queued" || task?.state === "running";

  useEffect(() => {
    alive.current = true;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      alive.current = false;
      document.body.style.overflow = previousOverflow;
    };
  }, []);

  async function loadDataset() {
    const source = annotationsPath.trim();
    const datasetName = name.trim();
    if (!source || !datasetName || loading) {
      return;
    }
    setError("");
    setTask({
      task_id: "",
      state: "queued",
      progress: 0,
      message: "Starting"
    });
    try {
      const created = await api.createDatasetAsync(datasetName, source, imageRoot.trim() || null);
      let status = created;
      while (alive.current && (status.state === "queued" || status.state === "running")) {
        setTask(status);
        await wait(400);
        status = await api.taskStatus(status.task_id);
      }
      if (!alive.current) {
        return;
      }
      if (status.state === "failed") {
        setTask(status);
        setError(status.message || "Could not load this dataset.");
        return;
      }
      const dataset = datasetFromResult(status.result);
      if (!dataset) {
        setTask(null);
        setError("The dataset finished loading, but the result was empty.");
        return;
      }
      setTask({ ...status, state: "done", progress: 1, message: status.message || "Dataset ready" });
      onLoaded(dataset);
    } catch (loadError) {
      if (!alive.current) {
        return;
      }
      setTask(null);
      setError(errorText(loadError));
    }
  }

  const dialog = (
    <div
      className="fixed inset-0 z-[70] flex items-center justify-center bg-slate-950/75 p-4"
      onClick={() => {
        if (!loading) {
          onClose();
        }
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="load-dataset-title"
        className="w-full max-w-lg rounded-2xl border border-slate-800 bg-slate-950 p-5 shadow-[0_30px_80px_rgba(2,6,23,0.65)]"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-3">
          <div>
            <p className="text-xs uppercase tracking-[0.16em] text-slate-500">Mission Controls</p>
            <h3 id="load-dataset-title" className="mt-1 text-lg font-semibold text-slate-100">
              Load new dataset
            </h3>
            <p className="mt-2 text-sm text-slate-400">
              Choose a COCO annotations file. Images stay where they are, and the dataset opens in the gallery. A file that was loaded before opens the saved copy.
            </p>
          </div>
          <button type="button" className="action-button-secondary px-3 py-2 text-sm disabled:opacity-40" disabled={loading} onClick={onClose}>
            Close
          </button>
        </div>

        <div className="mt-5 space-y-4">
          <label className="block">
            <span className="subtle-label text-xs uppercase tracking-[0.16em]">Annotations file</span>
            <div className="mt-2 flex gap-2">
              <input
                className="input-surface min-w-0 flex-1 px-3 py-2 font-mono text-sm"
                value={annotationsPath}
                placeholder="annotations.json"
                aria-label="Annotations file"
                disabled={loading}
                onChange={(event) => {
                  const nextPath = event.target.value;
                  setAnnotationsPath(nextPath);
                  if (!nameEdited.current) {
                    setName(fileStem(nextPath));
                  }
                }}
              />
              <button
                type="button"
                className="action-button-secondary shrink-0 px-3 py-2 text-sm font-medium disabled:opacity-40"
                disabled={loading}
                onClick={() => setBrowser("annotations")}
              >
                Browse
              </button>
            </div>
          </label>

          <label className="block">
            <span className="subtle-label text-xs uppercase tracking-[0.16em]">Dataset name</span>
            <input
              className="input-surface mt-2 w-full px-3 py-2 text-sm"
              value={name}
              placeholder="Name shown in the dataset list"
              aria-label="Dataset name"
              disabled={loading}
              onChange={(event) => {
                nameEdited.current = true;
                setName(event.target.value);
              }}
            />
          </label>

          <div>
            <span className="subtle-label text-xs uppercase tracking-[0.16em]">Image folder</span>
            <p className="mt-1 text-xs text-slate-500">
              Leave this empty when the file already contains full image paths.
            </p>
            <div className="mt-2 flex gap-2">
              <input
                className="input-surface min-w-0 flex-1 px-3 py-2 font-mono text-sm"
                value={imageRoot}
                placeholder="Optional"
                aria-label="Image folder"
                disabled={loading}
                onChange={(event) => setImageRoot(event.target.value)}
              />
              <button
                type="button"
                className="action-button-secondary shrink-0 px-3 py-2 text-sm font-medium disabled:opacity-40"
                disabled={loading}
                onClick={() => setBrowser("images")}
              >
                Browse
              </button>
              {imageRoot ? (
                <button
                  type="button"
                  className="action-button-secondary shrink-0 px-3 py-2 text-sm disabled:opacity-40"
                  disabled={loading}
                  onClick={() => setImageRoot("")}
                >
                  Clear
                </button>
              ) : null}
            </div>
          </div>
        </div>

        {task ? (
          <div className="mt-4 rounded-xl border border-slate-800 bg-slate-950/80 p-3">
            <div className="mb-2 flex items-center justify-between gap-3">
              <p className="text-xs uppercase tracking-[0.16em] text-slate-500">Loading dataset</p>
              <span className="font-mono text-sm tabular-nums text-slate-200">
                {Math.round(Math.min(1, Math.max(0, task.progress)) * 100)}%
              </span>
            </div>
            <div className="h-2 overflow-hidden rounded-full bg-slate-800">
              <div
                className={`h-full rounded-full transition-[width] duration-300 ${task.state === "failed" ? "bg-rose-500" : "bg-cyan-400"}`}
                style={{ width: `${Math.min(1, Math.max(0, task.progress)) * 100}%` }}
              />
            </div>
            <p className="mt-2 text-sm text-slate-300">{task.message || "Starting..."}</p>
          </div>
        ) : null}
        {error ? <p className="mt-3 text-sm text-rose-300">{error}</p> : null}

        <div className="mt-5 flex justify-end">
          <button
            type="button"
            className="action-button px-4 py-2 text-sm font-medium disabled:opacity-40"
            disabled={loading || !annotationsPath.trim() || !name.trim()}
            onClick={() => void loadDataset()}
          >
            {loading ? "Loading..." : "Load and view"}
          </button>
        </div>
      </div>
      {browser === "annotations" ? (
        <DirectoryBrowser
          mode="file"
          eyebrow="Annotations"
          title="Choose an annotations file"
          initialPath={annotationsPath || suggestedPath}
          datasetPath={suggestedPath}
          onClose={() => setBrowser(null)}
          onSelect={(path) => {
            setAnnotationsPath(path);
            if (!nameEdited.current) {
              setName(fileStem(path));
            }
            setBrowser(null);
          }}
        />
      ) : null}
      {browser === "images" ? (
        <DirectoryBrowser
          mode="folder"
          eyebrow="Images"
          title="Choose the image folder"
          initialPath={imageRoot || annotationsPath || suggestedPath}
          datasetPath={annotationsPath || suggestedPath}
          onClose={() => setBrowser(null)}
          onSelect={(path) => {
            setImageRoot(path);
            setBrowser(null);
          }}
        />
      ) : null}
    </div>
  );

  if (typeof document === "undefined") {
    return null;
  }
  return createPortal(dialog, document.body);
}

function fileStem(path: string): string {
  const base = path.trim().split("/").pop() ?? "";
  const stem = base.replace(/\.json$/i, "").trim();
  return stem;
}

function datasetFromResult(result: Record<string, unknown> | null | undefined): Dataset | null {
  if (!result || typeof result.id !== "string" || typeof result.name !== "string") {
    return null;
  }
  return {
    id: result.id,
    name: result.name,
    source_uri: typeof result.source_uri === "string" ? result.source_uri : undefined,
    image_count: Number(result.image_count ?? 0),
    annotation_count: Number(result.annotation_count ?? 0)
  };
}

function errorText(error: unknown): string {
  const raw = error instanceof Error ? error.message : String(error);
  try {
    const parsed = JSON.parse(raw) as { detail?: unknown };
    if (typeof parsed.detail === "string" && parsed.detail.trim()) {
      return parsed.detail;
    }
    if (Array.isArray(parsed.detail)) {
      const messages = parsed.detail
        .map((item) => {
          if (typeof item === "string") {
            return item;
          }
          if (item && typeof item === "object" && "msg" in item) {
            return String(item.msg);
          }
          return "";
        })
        .filter(Boolean);
      if (messages.length > 0) {
        return messages.join(" ");
      }
    }
  } catch {
    // The response body is already plain text.
  }
  return raw || "Could not load this dataset.";
}

function wait(ms: number): Promise<void> {
  return new Promise((resolve) => {
    window.setTimeout(resolve, ms);
  });
}
