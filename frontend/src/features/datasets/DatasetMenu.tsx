"use client";

import { useEffect, useRef, useState } from "react";

import type { Dataset } from "@/lib/api";

type Props = {
  datasets: Dataset[];
  value: string;
  disabled?: boolean;
  onChange: (datasetId: string) => void;
  onDelete: (dataset: Dataset) => void;
};

export function DatasetMenu({ datasets, value, disabled = false, onChange, onDelete }: Props) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const selected = datasets.find((dataset) => dataset.id === value) ?? null;
  const label = selected ? datasetLabel(selected) : "Select dataset";

  useEffect(() => {
    function onPointerDown(event: PointerEvent) {
      if (!rootRef.current || !(event.target instanceof Node) || rootRef.current.contains(event.target)) {
        return;
      }
      setOpen(false);
    }
    window.addEventListener("pointerdown", onPointerDown);
    return () => window.removeEventListener("pointerdown", onPointerDown);
  }, []);

  return (
    <div ref={rootRef} className="relative">
      <button
        type="button"
        className="input-surface flex w-full items-center justify-between gap-2 px-3 py-2 text-left text-sm disabled:opacity-50"
        disabled={disabled}
        aria-expanded={open}
        aria-haspopup="listbox"
        onClick={() => setOpen((current) => !current)}
      >
        <span className="min-w-0 truncate">{label}</span>
        <span aria-hidden="true" className="shrink-0 text-slate-500">
          ▾
        </span>
      </button>
      {open ? (
        <div
          role="listbox"
          className="absolute left-0 right-0 z-20 mt-1 max-h-72 overflow-auto rounded-xl border border-slate-700 bg-slate-950 py-1 shadow-xl"
        >
          <button
            type="button"
            role="option"
            aria-selected={value === ""}
            className={`w-full px-3 py-2 text-left text-sm hover:bg-slate-800 ${
              value === "" ? "text-cyan-200" : "text-slate-200"
            }`}
            onClick={() => {
              setOpen(false);
              onChange("");
            }}
          >
            Select dataset
          </button>
          {datasets.map((dataset) => {
            const caption = datasetLabel(dataset);
            const isSelected = dataset.id === value;
            return (
              <div key={dataset.id} role="option" aria-selected={isSelected} className="flex items-stretch">
                <button
                  type="button"
                  className={`min-w-0 flex-1 px-3 py-2 text-left text-sm hover:bg-slate-800 ${
                    isSelected ? "text-cyan-200" : "text-slate-200"
                  }`}
                  onClick={() => {
                    setOpen(false);
                    onChange(dataset.id);
                  }}
                >
                  <span className="block truncate">{caption}</span>
                </button>
                <button
                  type="button"
                  className="shrink-0 px-3 text-base font-semibold leading-none text-red-500 hover:bg-red-950/50 hover:text-red-400"
                  aria-label={`Delete ${dataset.name}`}
                  onClick={() => {
                    setOpen(false);
                    onDelete(dataset);
                  }}
                >
                  ×
                </button>
              </div>
            );
          })}
        </div>
      ) : null}
    </div>
  );
}

function datasetLabel(dataset: Dataset): string {
  return `${dataset.name} (${dataset.image_count} imgs / ${dataset.annotation_count} anns)`;
}
