from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

DATASET_LOAD_STEPS: list[tuple[str, str]] = [
    ("read", "Reading annotations"),
    ("prepare_images", "Preparing images"),
    ("prepare_annotations", "Preparing annotations"),
    ("measure", "Reading image files"),
    ("write_images", "Adding images to the database"),
    ("write_annotations", "Adding annotations to the database"),
]

VIEW_QUERY_STEPS: list[tuple[str, str]] = [
    ("load", "Loading dataset"),
    ("filter", "Filtering the view"),
    ("rank", "Applying prediction ranking"),
    ("stats", "Computing view stats"),
    ("page", "Building gallery page"),
    ("overlays", "Loading overlays"),
]

_SHARED_TOTALS = {
    "prepare_images": ("measure", "write_images"),
    "prepare_annotations": ("write_annotations",),
}


def notify_progress(
    callback: Callable[..., None] | None,
    progress: float,
    message: str,
    *,
    completed: int | None = None,
    total: int | None = None,
    step: str | None = None,
    steps: list[dict[str, Any]] | None = None,
) -> None:
    if callback is None:
        return
    kwargs: dict[str, Any] = {}
    if completed is not None:
        kwargs["completed"] = completed
    if total is not None:
        kwargs["total"] = total
    if step is not None:
        kwargs["step"] = step
    if steps is not None:
        kwargs["steps"] = steps
    try:
        callback(progress, message, **kwargs)
    except TypeError:
        callback(progress, message)


class LoadProgress:
    def __init__(self, callback: Callable[..., None] | None) -> None:
        self._callback = callback
        self.steps: list[dict[str, Any]] = []
        self._last_emit = 0.0

    def define(self, steps: list[tuple[str, str]]) -> None:
        self.steps = [
            {"id": step_id, "label": label, "state": "pending", "completed": 0, "total": 0}
            for step_id, label in steps
        ]
        self._emit(force=True)

    def reserve(self, step_id: str, total: int) -> None:
        step = self._step(step_id)
        if step["state"] == "pending":
            step["total"] = max(0, int(total))
        self._emit(force=True)

    def start(self, step_id: str) -> None:
        step = self._step(step_id)
        if step["state"] == "done":
            return
        step["state"] = "running"
        self._emit(force=True)

    def update(self, step_id: str, completed: int, total: int | None = None) -> None:
        step = self._step(step_id)
        if total is not None:
            step["total"] = max(0, int(total))
            self._share_totals(step_id, step["total"])
        step["completed"] = max(0, int(completed))
        if step["total"] <= 0:
            step["completed"] = 0
            step["state"] = "done"
        elif step["completed"] >= step["total"]:
            step["completed"] = step["total"]
            step["state"] = "done"
        else:
            step["state"] = "running"
        self._emit(force=step["completed"] == 0 or step["state"] == "done")

    def __call__(
        self,
        progress: float,
        message: str = "",
        completed: int | None = None,
        total: int | None = None,
        step: str | None = None,
        steps: list[dict[str, Any]] | None = None,
    ) -> None:
        del progress, message, steps
        if not step:
            return
        self.update(step, 0 if completed is None else completed, total)

    def _share_totals(self, step_id: str, total: int) -> None:
        for other_id in _SHARED_TOTALS.get(step_id, ()):
            other = self._step(other_id)
            if other["state"] == "pending":
                other["total"] = total

    def _step(self, step_id: str) -> dict[str, Any]:
        for step in self.steps:
            if step["id"] == step_id:
                return step
        step = {"id": step_id, "label": step_id, "state": "pending", "completed": 0, "total": 0}
        self.steps.append(step)
        return step

    def _emit(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_emit < 0.2:
            return
        self._last_emit = now
        running = next((step for step in self.steps if step["state"] == "running"), None)
        if running is None:
            done = [step for step in self.steps if step["state"] == "done"]
            if done:
                label = str(done[-1]["label"])
                completed = int(done[-1]["completed"])
                total = int(done[-1]["total"])
                fraction = 1.0
            else:
                label = "Starting"
                fraction = 0.0
                completed = None
                total = None
        else:
            label = str(running["label"])
            total = int(running["total"])
            completed = int(running["completed"])
            fraction = 0.0 if total <= 0 else min(1.0, completed / total)
        notify_progress(
            self._callback,
            fraction,
            label,
            completed=completed,
            total=total,
            steps=[dict(step) for step in self.steps],
        )
