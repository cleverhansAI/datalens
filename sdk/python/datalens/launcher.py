from __future__ import annotations

import os
import socket
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

import uvicorn
from app.core.assets import bundled_ui_dir
from app.core.workspace import (
    clear_server_lock,
    read_running_server,
    remember_workspace,
    resolve_workspace,
    write_server_lock,
    write_session,
)
from app.repositories import set_repo
from app.repositories.project_store import ProjectStore

HOST = "127.0.0.1"
DEFAULT_PORT = 8000


def serve(
    *,
    coco_json: str | None = None,
    image_root: str | None = None,
    dataset_name: str | None = None,
    predictions: list[str] | None = None,
    port: int | None = None,
    idle_timeout_minutes: int = 30,
    open_browser: bool = True
) -> None:
    workspace = resolve_workspace()
    running = read_running_server(workspace.data_root)
    prediction_args = [_parse_prediction_arg(value) for value in (predictions or [])]
    if running is not None:
        url = f"http://{running.host}:{running.port}"
        dataset_id = None
        if coco_json:
            dataset_id = _import_on_running_server(
                url,
                coco_json=coco_json,
                image_root=image_root,
                dataset_name=dataset_name
            )
        if dataset_id and prediction_args:
            _load_predictions_on_server(url, dataset_id, prediction_args)
        print(f"DataLens is already running at {url}", flush=True)
        if open_browser:
            _open_browser(url)
        return

    store = ProjectStore(workspace)
    set_repo(store)
    try:
        if coco_json:
            dataset = _import_dataset(coco_json, image_root, dataset_name)
            runs = _load_prediction_files(dataset.id, prediction_args)
            session: dict[str, object] = {"dataset_id": dataset.id, "view": None}
            if runs:
                session["predictions"] = _prediction_session(dataset.id, runs)
            write_session(workspace.data_root, session)
        remember_workspace(workspace)
        selected_port = _choose_port(port)
        write_server_lock(workspace.data_root, os.getpid(), HOST, selected_port)
        _run_until_stopped(
            workspace_data=workspace.data_root,
            port=selected_port,
            idle_timeout_minutes=idle_timeout_minutes,
            open_browser=open_browser
        )
    finally:
        clear_server_lock(workspace.data_root, os.getpid())
        store.close()


def _import_dataset(coco_json: str, image_root: str | None, dataset_name: str | None):
    from app.models.schemas import DatasetCreateRequest, StorageOptions
    from app.services.dataset_service import dataset_service

    source = str(Path(coco_json).expanduser().resolve())
    root = str(Path(image_root).expanduser().resolve()) if image_root else None
    name = dataset_name or Path(source).stem
    started = time.time()
    shown = False

    def progress(amount: float, message: str) -> None:
        nonlocal shown
        shown = True
        _render_progress(amount, message, started)

    try:
        dataset = dataset_service.create(
            DatasetCreateRequest(
                name=name,
                coco_json_path=source,
                storage=StorageOptions(protocol="file", image_root=root)
            ),
            progress_callback=progress
        )
    except ValueError as exc:
        if shown:
            print()
        raise SystemExit(str(exc)) from exc
    if shown:
        print()
    return dataset


def _import_on_running_server(
    url: str,
    *,
    coco_json: str,
    image_root: str | None,
    dataset_name: str | None
) -> str:
    import httpx

    from datalens.client import DataLensClient

    source = str(Path(coco_json).expanduser().resolve())
    root = str(Path(image_root).expanduser().resolve()) if image_root else None
    name = dataset_name or Path(source).stem
    client = DataLensClient(api_base=f"{url}/api/v1")
    task = client.create_dataset_async(name=name, coco_json_path=source, image_root=root)
    dataset = _wait_for_dataset(client, str(task["task_id"]))
    with httpx.Client(timeout=30, trust_env=False) as http:
        response = http.put(
            f"{url}/api/v1/session",
            json={"dataset_id": dataset["id"], "view": None}
        )
        response.raise_for_status()
    return str(dataset["id"])


def _wait_for_dataset(client, task_id: str) -> dict:
    started = time.time()
    while True:
        status = client.get_task(task_id)
        _render_progress(float(status.get("progress") or 0.0), str(status.get("message") or ""), started)
        state = status.get("state")
        if state == "done":
            print()
            result = status.get("result")
            if not isinstance(result, dict):
                raise SystemExit("Dataset import finished without a result.")
            return result
        if state == "failed":
            print()
            raise SystemExit(str(status.get("message") or "Dataset import failed."))
        time.sleep(0.2)


def _render_progress(progress: float, message: str, started: float) -> None:
    bar_width = 32
    bounded = max(0.0, min(progress, 1.0))
    filled = int(bar_width * bounded)
    bar = "#" * filled + "-" * (bar_width - filled)
    elapsed = int(time.time() - started)
    print(
        f"\rLoading dataset [{bar}] {bounded * 100:6.2f}% {message}  {elapsed}s\033[K",
        end="",
        flush=True
    )


def _load_predictions_on_server(url: str, dataset_id: str, predictions: list[tuple[str, str]]) -> None:
    from datalens.client import DataLensClient

    client = DataLensClient(api_base=f"{url}/api/v1")
    runs = [client.load_predictions(dataset_id, path, name) for name, path in predictions]
    _write_prediction_session(url, dataset_id, runs)


def _write_prediction_session(url: str, dataset_id: str, runs: list[dict]) -> None:
    import httpx

    with httpx.Client(timeout=30, trust_env=False) as http:
        response = http.put(
            f"{url}/api/v1/session",
            json={
                "dataset_id": dataset_id,
                "view": None,
                "predictions": _prediction_session(dataset_id, runs)
            }
        )
        response.raise_for_status()


def _load_prediction_files(dataset_id: str, predictions: list[tuple[str, str]]) -> list[dict]:
    from app.models.schemas import PredictionLoadRequest
    from app.services.prediction_service import prediction_service

    runs = []
    for name, path in predictions:
        run = prediction_service.load(dataset_id, PredictionLoadRequest(path=path, name=name))
        runs.append(run.model_dump(mode="json"))
    return runs


def _prediction_session(dataset_id: str, runs: list[dict]) -> dict[str, object]:
    from datalens.predictions import default_prediction_session

    return default_prediction_session(dataset_id, runs)


def _parse_prediction_arg(value: str) -> tuple[str, str]:
    from datalens.predictions import parse_prediction_arg

    return parse_prediction_arg(value)


def _run_until_stopped(
    *,
    workspace_data: Path,
    port: int,
    idle_timeout_minutes: int,
    open_browser: bool
) -> None:
    from app.main import app

    url = f"http://{HOST}:{port}"
    timeout_seconds = max(idle_timeout_minutes, 0) * 60
    app.state.last_activity = time.monotonic()
    config = uvicorn.Config(app, host=HOST, port=port, log_level="info")
    server = uvicorn.Server(config)
    if timeout_seconds > 0:
        threading.Thread(
            target=_watch_idle,
            args=(server, timeout_seconds),
            daemon=True
        ).start()
    ui_dir = bundled_ui_dir()
    print(f"DataLens is running at {url}", flush=True)
    print(f"Project data: {workspace_data}", flush=True)
    if timeout_seconds > 0:
        print(f"Idle timeout: {idle_timeout_minutes} minutes. Press Ctrl+C to stop.", flush=True)
    else:
        print("Idle timeout is disabled. Press Ctrl+C to stop.", flush=True)
    if ui_dir is None:
        print("The web UI is not bundled, so only the API is available.", flush=True)
    elif open_browser:
        threading.Thread(target=_open_when_ready, args=(server, url), daemon=True).start()
    try:
        server.run()
    finally:
        clear_server_lock(workspace_data, os.getpid())


def _watch_idle(server: uvicorn.Server, timeout_seconds: int) -> None:
    from app.main import app

    while not server.should_exit:
        time.sleep(2)
        last_activity = getattr(app.state, "last_activity", time.monotonic())
        if time.monotonic() - last_activity >= timeout_seconds:
            print("DataLens idle timeout reached. Saving and stopping.", flush=True)
            server.should_exit = True
            return


def _open_when_ready(server: uvicorn.Server, url: str) -> None:
    deadline = time.time() + 30
    while time.time() < deadline and not server.should_exit:
        if _is_healthy(f"{url}/health"):
            _open_browser(url)
            return
        time.sleep(0.2)


def _open_browser(url: str) -> None:
    try:
        webbrowser.open(url)
    except webbrowser.Error:
        print(f"Open {url} in a browser.")


def _is_healthy(url: str) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=0.5) as response:
            return 200 <= response.status < 300
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def _choose_port(requested: int | None) -> int:
    if requested is not None:
        if not _port_available(requested):
            raise SystemExit(f"Port {requested} is already in use.")
        return requested
    if _port_available(DEFAULT_PORT):
        return DEFAULT_PORT
    fallback = _free_port()
    print(
        f"Port {DEFAULT_PORT} is in use, starting on {fallback} instead.",
        flush=True
    )
    return fallback


def _port_available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((HOST, port))
        except OSError:
            return False
    return True


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((HOST, 0))
        return int(sock.getsockname()[1])
