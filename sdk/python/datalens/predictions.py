from __future__ import annotations

import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def parse_prediction_arg(value: str) -> tuple[str, str]:
    if "=" in value:
        name, path = value.split("=", 1)
        if name and "/" not in name and "\\" not in name:
            return name, path
    return Path(value).stem, value


def default_prediction_session(dataset_id: str, runs: list[dict[str, Any]]) -> dict[str, Any]:
    run_ids = [str(run["id"]) for run in runs]
    return {
        "dataset_id": dataset_id,
        "active_run_id": run_ids[-1] if run_ids else None,
        "visible_run_ids": run_ids,
        "score_threshold": 0.3,
        "iou_threshold": 0.5,
        "ignored_classes": ["ignore", "delete_label"],
        "classes": [],
        "max_side": None,
        "metric": "miss_rate",
        "percentile": None,
        "worst": True,
        "false_alarms": False,
        "compare_run_id": None,
        "score_bin": None,
        "show_ground_truth": True,
        "show_predictions": True,
        "color_by_error": False,
        "show_scores": True,
        "box_outcomes": [],
        "failure_outcomes": ["background", "fn"],
        "max_crops": 2000
    }


def merge_prediction_session(
    dataset_id: str,
    current: dict[str, Any] | None,
    runs: list[dict[str, Any]]
) -> dict[str, Any]:
    if not isinstance(current, dict) or current.get("dataset_id") != dataset_id:
        return default_prediction_session(dataset_id, runs)
    visible = [str(item) for item in current.get("visible_run_ids") or []]
    for run in runs:
        run_id = str(run["id"])
        if run_id not in visible:
            visible.append(run_id)
    merged = dict(current)
    merged["dataset_id"] = dataset_id
    merged["visible_run_ids"] = visible
    if runs:
        merged["active_run_id"] = str(runs[-1]["id"])
    merged["show_predictions"] = True
    return merged


def resolve_api_base(api_base: str | None) -> str:
    if api_base:
        return api_base.rstrip("/")
    from app.core.workspace import read_running_server, resolve_workspace

    running = read_running_server(resolve_workspace().data_root)
    if running is not None:
        return f"http://{running.host}:{running.port}/api/v1"
    if _health_ok("http://127.0.0.1:8000/health"):
        return "http://127.0.0.1:8000/api/v1"
    raise SystemExit(
        "DataLens is not running. Start it, then run: datalens predictions /path/to/detections.json"
    )


def resolve_dataset_id(client: Any, dataset_id: str | None) -> str:
    if dataset_id:
        return dataset_id
    session = client.get_session()
    current = session.get("dataset_id")
    if current:
        return str(current)
    datasets = client.list_datasets()
    if len(datasets) == 1:
        return str(datasets[0]["id"])
    names = ", ".join(str(item.get("name")) for item in datasets) or "none"
    raise SystemExit(f"No dataset is open. Pass --dataset-id. Available datasets: {names}")


def import_prediction_files(client: Any, dataset_id: str, values: list[str]) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for value in values:
        name, raw_path = parse_prediction_arg(value)
        path = str(Path(raw_path).expanduser().resolve())
        if not Path(path).is_file():
            raise SystemExit(f"Prediction file not found: {path}")
        runs.append(client.load_predictions(dataset_id, path, name))
    session = client.get_session()
    view = session.get("view") if session.get("dataset_id") == dataset_id else None
    client.save_session({
        "dataset_id": dataset_id,
        "view": view,
        "predictions": merge_prediction_session(dataset_id, session.get("predictions"), runs)
    })
    return runs


def _health_ok(url: str) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=1.0) as response:
            return 200 <= response.status < 300
    except (urllib.error.URLError, TimeoutError, OSError):
        return False
