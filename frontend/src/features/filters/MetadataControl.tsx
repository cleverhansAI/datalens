"use client";

import { SearchableFilterList } from "@/features/filters/SearchableFilterList";
import type { AttributeSummary, ViewFilter } from "@/lib/api";

const SEARCH_THRESHOLD = 12;

type Props = {
  fields: AttributeSummary[];
  filters: ViewFilter[];
  onChange: (filters: ViewFilter[]) => void;
};

export function MetadataControl({ fields, filters, onChange }: Props) {
  if (fields.length === 0) {
    return <p className="text-sm text-slate-400">This dataset has no image metadata to filter.</p>;
  }

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between gap-3">
        <p className="text-xs text-slate-500">
          Choose metadata values to keep matching images. Flag fields require every selected value.
        </p>
        {metadataFilters(filters).length > 0 ? (
          <button
            type="button"
            className="shrink-0 text-xs text-cyan-200"
            onClick={() => onChange(filters.filter((filter) => !isMetadataField(filter.field)))}
          >
            Clear metadata
          </button>
        ) : null}
      </div>
      {fields.map((field) => (
        <MetadataFieldControl
          key={field.key}
          field={field}
          filters={filters}
          onChange={onChange}
        />
      ))}
    </div>
  );
}

export function metadataFilterSummary(fields: AttributeSummary[], filters: ViewFilter[]): string {
  const active = metadataFilters(filters);
  if (fields.length === 0) {
    return "No metadata";
  }
  if (active.length === 0) {
    return `${fields.length} metadata fields`;
  }
  const labels = active.map((filter) => {
    const key = fieldLabel(filter.field.replace(/^attr\./, ""));
    if (filter.operator === "gte") {
      return `${key} ≥ ${filter.value}`;
    }
    if (filter.operator === "lte") {
      return `${key} ≤ ${filter.value}`;
    }
    if (Array.isArray(filter.value)) {
      return `${key}: ${filter.value.join(", ")}`;
    }
    return `${key}: ${String(filter.value)}`;
  });
  return labels.join(" · ");
}

function MetadataFieldControl({
  field,
  filters,
  onChange
}: {
  field: AttributeSummary;
  filters: ViewFilter[];
  onChange: (filters: ViewFilter[]) => void;
}) {
  const attrField = `attr.${field.key}`;
  const selected = selectedValues(filters, attrField);
  const options = (field.values ?? []).map((value) => [value, field.counts?.[value] ?? 0] as [string, number]);
  const label = fieldLabel(field.key);

  return (
    <div className="space-y-2 rounded-xl border border-slate-800 bg-slate-950/70 p-3">
      <div className="flex items-baseline justify-between gap-3">
        <p className="text-[11px] uppercase tracking-[0.14em] text-slate-500">{label}</p>
        <p className="text-[11px] text-slate-500">
          {field.kind === "list" ? "Match all selected" : field.kind === "number" ? "Range" : "Match any selected"}
        </p>
      </div>
      {field.kind === "number" ? (
        <div className="flex gap-2">
          <input
            className="input-surface w-full px-2 py-1 text-xs"
            type="number"
            placeholder={String(field.min ?? "min")}
            value={boundValue(filters, attrField, "gte")}
            onChange={(event) => onChange(setBound(filters, attrField, "gte", event.target.value))}
          />
          <input
            className="input-surface w-full px-2 py-1 text-xs"
            type="number"
            placeholder={String(field.max ?? "max")}
            value={boundValue(filters, attrField, "lte")}
            onChange={(event) => onChange(setBound(filters, attrField, "lte", event.target.value))}
          />
        </div>
      ) : options.length > SEARCH_THRESHOLD ? (
        <SearchableFilterList
          options={options}
          selected={selected}
          allLabel={`All ${label.toLowerCase()}`}
          allHint="Show every value"
          searchPlaceholder={`Search ${label.toLowerCase()}`}
          emptyLabel="No values match that text"
          match="contains"
          onToggle={(value) => onChange(toggleValue(filters, attrField, value, field.kind === "list"))}
          onClear={() => onChange(clearField(filters, attrField))}
        />
      ) : (
        <div className="flex flex-wrap gap-1">
          {options.map(([value, count]) => {
            const isSelected = selected.includes(value);
            return (
              <button
                key={value}
                type="button"
                className={`rounded-full border px-2 py-1 text-xs ${
                  isSelected ? "border-cyan-400/60 bg-cyan-400/10 text-cyan-100" : "border-slate-700 text-slate-300"
                }`}
                onClick={() => onChange(toggleValue(filters, attrField, value, field.kind === "list"))}
              >
                {displayValue(field, value)}
                <span className="ml-1 text-slate-500">{count.toLocaleString()}</span>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}

function metadataFilters(filters: ViewFilter[]): ViewFilter[] {
  return filters.filter((filter) => isMetadataField(filter.field));
}

function isMetadataField(field: string): boolean {
  return field === "attr.camera_id" || field.startsWith("attr.metadata.");
}

function fieldLabel(key: string): string {
  const raw = key.replace(/^metadata\./, "");
  return raw
    .split(".")
    .map((part) => part.replace(/_/g, " "))
    .join(" / ");
}

function displayValue(field: AttributeSummary, value: string): string {
  if (field.kind === "boolean") {
    return value === "true" ? "Yes" : "No";
  }
  return value;
}

function selectedValues(filters: ViewFilter[], field: string): string[] {
  const values: string[] = [];
  for (const filter of filters) {
    if (filter.field !== field) {
      continue;
    }
    if (filter.operator === "in" && Array.isArray(filter.value)) {
      values.push(...filter.value.map(String));
    } else if (filter.operator === "eq") {
      values.push(String(filter.value));
    }
  }
  return values;
}

function boundValue(filters: ViewFilter[], field: string, operator: "gte" | "lte"): string {
  const match = filters.find((filter) => filter.field === field && filter.operator === operator);
  return match == null ? "" : String(match.value);
}

function clearField(filters: ViewFilter[], field: string): ViewFilter[] {
  return filters.filter((filter) => filter.field !== field);
}

function toggleValue(filters: ViewFilter[], field: string, value: string, matchAll: boolean): ViewFilter[] {
  const selected = selectedValues(filters, field);
  const next = selected.includes(value) ? selected.filter((item) => item !== value) : [...selected, value];
  const rest = clearField(filters, field);
  if (next.length === 0) {
    return rest;
  }
  if (matchAll) {
    return [...rest, ...next.map((item) => ({ field, operator: "eq" as const, value: item }))];
  }
  if (next.length === 1) {
    return [...rest, { field, operator: "eq", value: next[0] }];
  }
  return [...rest, { field, operator: "in", value: next }];
}

function setBound(filters: ViewFilter[], field: string, operator: "gte" | "lte", raw: string): ViewFilter[] {
  const rest = filters.filter((filter) => !(filter.field === field && filter.operator === operator));
  if (raw.trim() === "") {
    return rest;
  }
  const value = Number(raw);
  if (Number.isNaN(value)) {
    return rest;
  }
  return [...rest, { field, operator, value }];
}
