"use client";

import { useEffect, useMemo, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from "react";

type Props = {
  options: Array<[string, number]>;
  selected: string[];
  allLabel: string;
  allHint: string;
  searchPlaceholder: string;
  emptyLabel: string;
  match?: "prefix" | "contains";
  onToggle: (name: string) => void;
  onClear: () => void;
};

const RECOMMENDATION_LIMIT = 8;

export function SearchableFilterList({
  options,
  selected,
  allLabel,
  allHint,
  searchPlaceholder,
  emptyLabel,
  match = "prefix",
  onToggle,
  onClear
}: Props) {
  const [query, setQuery] = useState("");
  const [open, setOpen] = useState(false);
  const [highlight, setHighlight] = useState(0);
  const rootRef = useRef<HTMLDivElement>(null);
  const needle = query.trim().toLowerCase();
  const matches = useMemo(() => {
    const items = options.map(([name, count]) => ({ name, count }));
    if (!needle) {
      return items;
    }
    return items.filter((item) => {
      const name = item.name.toLowerCase();
      return match === "contains" ? name.includes(needle) : name.startsWith(needle);
    });
  }, [match, needle, options]);
  const recommendations = needle ? matches.slice(0, RECOMMENDATION_LIMIT) : [];

  useEffect(() => {
    setHighlight(0);
  }, [needle]);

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

  function chooseRecommendation(name: string) {
    onToggle(name);
    setQuery("");
    setOpen(false);
  }

  function onSearchKeyDown(event: ReactKeyboardEvent<HTMLInputElement>) {
    if (!needle) {
      return;
    }
    if (event.key === "ArrowDown") {
      event.preventDefault();
      setOpen(true);
      setHighlight((current) => (recommendations.length === 0 ? 0 : (current + 1) % recommendations.length));
      return;
    }
    if (event.key === "ArrowUp") {
      event.preventDefault();
      setOpen(true);
      setHighlight((current) =>
        recommendations.length === 0 ? 0 : (current - 1 + recommendations.length) % recommendations.length
      );
      return;
    }
    if (event.key === "Enter") {
      const choice = recommendations[highlight] ?? recommendations[0];
      if (choice) {
        event.preventDefault();
        chooseRecommendation(choice.name);
      }
      return;
    }
    if (event.key === "Escape") {
      event.preventDefault();
      setQuery("");
      setOpen(false);
    }
  }

  return (
    <div ref={rootRef} className="space-y-3">
      <div className="relative">
        <input
          type="search"
          value={query}
          placeholder={searchPlaceholder}
          aria-label={searchPlaceholder}
          aria-autocomplete="list"
          aria-expanded={open && recommendations.length > 0}
          className="input-surface w-full px-3 py-2 text-sm"
          onFocus={() => setOpen(true)}
          onChange={(event) => {
            setQuery(event.target.value);
            setOpen(true);
          }}
          onKeyDown={onSearchKeyDown}
        />
        {open && needle ? (
          <ul className="absolute left-0 right-0 top-full z-20 mt-1 max-h-48 overflow-y-auto rounded-xl border border-slate-700 bg-slate-950 py-1 shadow-lg">
            {recommendations.length === 0 ? (
              <li className="px-3 py-2 text-xs text-slate-500">{emptyLabel}</li>
            ) : (
              recommendations.map((item, index) => {
                const isSelected = selected.includes(item.name);
                return (
                  <li key={item.name}>
                    <button
                      type="button"
                      className={`flex w-full items-center justify-between gap-3 px-3 py-2 text-left text-sm ${
                        index === highlight ? "bg-slate-800 text-slate-100" : "text-slate-200 hover:bg-slate-800"
                      }`}
                      onMouseEnter={() => setHighlight(index)}
                      onMouseDown={(event) => event.preventDefault()}
                      onClick={() => chooseRecommendation(item.name)}
                    >
                      <span className="min-w-0 truncate">
                        {item.name}
                        {isSelected ? <span className="ml-2 text-xs text-cyan-300">selected</span> : null}
                      </span>
                      <span className="shrink-0 text-xs text-slate-500">{item.count.toLocaleString()}</span>
                    </button>
                  </li>
                );
              })
            )}
          </ul>
        ) : null}
      </div>
      <div className="max-h-72 space-y-2 overflow-y-auto pr-1">
        <FilterChoice
          label={allLabel}
          hint={allHint}
          checked={selected.length === 0}
          onChange={onClear}
        />
        {matches.map((item) => (
          <FilterChoice
            key={item.name}
            label={item.name}
            hint={`(${item.count.toLocaleString()})`}
            checked={selected.includes(item.name)}
            onChange={() => onToggle(item.name)}
          />
        ))}
        {needle && matches.length === 0 ? (
          <p className="px-1 text-xs text-slate-500">{emptyLabel}</p>
        ) : null}
      </div>
    </div>
  );
}

function FilterChoice({
  label,
  hint,
  checked,
  onChange
}: {
  label: string;
  hint: string;
  checked: boolean;
  onChange: () => void;
}) {
  return (
    <label
      className={`flex cursor-pointer items-center gap-3 rounded-xl border px-3 py-2 transition ${
        checked
          ? "border-cyan-400/45 bg-cyan-400/10 text-slate-100"
          : "border-slate-800 bg-slate-950/80 text-slate-300 hover:border-slate-700"
      }`}
    >
      <input type="checkbox" className="sr-only" checked={checked} onChange={onChange} />
      <span
        aria-hidden="true"
        className={`flex h-5 w-5 items-center justify-center rounded-md border text-[11px] font-bold ${
          checked ? "border-cyan-300 bg-cyan-400/90 text-slate-950" : "border-slate-700 bg-slate-900 text-transparent"
        }`}
      >
        ✓
      </span>
      <span className="min-w-0 flex-1">
        <span className="block truncate text-sm font-medium">
          {label} {hint.startsWith("(") ? <span className="text-slate-500">{hint}</span> : null}
        </span>
        {!hint.startsWith("(") ? (
          <span className="block text-xs uppercase tracking-[0.18em] text-slate-500">{hint}</span>
        ) : null}
      </span>
    </label>
  );
}
