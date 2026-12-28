from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import duckdb
from fastapi.testclient import TestClient

from app.core.workspace import (
    clear_server_lock,
    find_project_root,
    pid_alive,
    read_running_server,
    remember_workspace,
    resolve_workspace,
    write_server_lock,
    write_session,
)
from app.main import app
from app.models.schemas import (
    AnnotationRecord,
    DatasetCreateRequest,
    ImageRecord,
    StorageOptions,
    ViewSpec,
)
from app.repositories.project_store import ProjectStore
from app.services.dataset_service import dataset_service


def _project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname = \"demo\"\n", encoding="utf-8")
    return project


def test_workspace_uses_project_directory_and_falls_back_to_home(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    project = _project(tmp_path)
    nested = project / "src" / "pkg"
    nested.mkdir(parents=True)
    workspace = resolve_workspace(nested)
    assert find_project_root(nested) == project
    assert workspace.project_root == project
    assert workspace.data_root == project / ".datalens"
    assert workspace.user_home == tmp_path / "xdg" / "datalens"

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    fallback = resolve_workspace(scratch)
    assert fallback.project_root is None
    assert fallback.data_root == fallback.user_home


def test_recent_projects_and_server_lock(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    workspace = resolve_workspace(_project(tmp_path))
    remember_workspace(workspace)
    remember_workspace(workspace)
    recent = json.loads((workspace.user_home / "recent.json").read_text(encoding="utf-8"))
    assert len(recent["projects"]) == 1
    assert recent["projects"][0]["path"] == str(workspace.project_root)

    write_server_lock(workspace.data_root, os.getpid(), "127.0.0.1", 4321)
    assert read_running_server(workspace.data_root) is not None
    assert pid_alive(os.getpid())
    clear_server_lock(workspace.data_root, os.getpid())
    assert read_running_server(workspace.data_root) is None

    write_server_lock(workspace.data_root, 2_000_000_000, "127.0.0.1", 1)
    assert read_running_server(workspace.data_root) is None


def test_concurrent_session_writes_leave_a_valid_file(tmp_path: Path) -> None:
    barrier = threading.Barrier(8)
    errors: list[BaseException] = []

    def save(index: int) -> None:
        barrier.wait()
        try:
            write_session(tmp_path, {"dataset_id": str(index), "view": {"page": index}, "predictions": None})
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=save, args=(index,)) for index in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    saved = json.loads((tmp_path / "session.json").read_text(encoding="utf-8"))
    assert saved["dataset_id"] in {str(index) for index in range(8)}
    assert [path.name for path in tmp_path.iterdir()] == ["session.json"]


def test_project_store_reopens_saved_dataset_without_loading_every_file(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    project = _project(tmp_path)
    image = project / "images" / "a.jpg"
    image.parent.mkdir()
    image.write_bytes(b"image")
    workspace = resolve_workspace(project)
    store = ProjectStore(workspace)
    dataset = store.create_dataset(
        name="demo",
        source_uri=str(project / "annotations.json"),
        images=[
            ImageRecord(
                id=1,
                file_path=str(image),
                directory_name="images",
                width=10,
                height=10,
                aspect_ratio=1.0
            )
        ],
        annotations=[
            AnnotationRecord(
                id=1,
                image_id=1,
                class_id=1,
                class_name="car",
                bbox_xywh=(0.0, 0.0, 4.0, 4.0),
                area=16.0,
                aspect_ratio=1.0
            )
        ]
    )
    saved = store.create_saved_view(
        dataset_id=dataset.id,
        name="cars",
        description="Cars",
        spec=ViewSpec(filters=[{"field": "class", "operator": "eq", "value": "car"}], page=1, page_size=10)
    )
    store.close()

    reopened = ProjectStore(workspace)
    assert reopened._connections == {}
    listed = reopened.list_datasets()
    assert reopened._connections == {}
    assert listed[0].id == dataset.id
    bundle = reopened.get_dataset_bundle(dataset.id)
    assert bundle.images[0].file_path == str(image.resolve())
    assert reopened.get_saved_view(saved.id).name == "cars"
    db_path = workspace.data_root / "datasets" / dataset.id / "catalog.duckdb"
    reopened.close()
    with duckdb.connect(str(db_path), read_only=True) as connection:
        stored_path = connection.execute("SELECT file_path FROM images").fetchone()[0]
    assert stored_path == "images/a.jpg"


def test_unchanged_coco_file_reuses_the_saved_dataset(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    project = _project(tmp_path)
    image_root = project / "images"
    image_root.mkdir()
    coco_path = project / "annotations.json"
    coco_path.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "a.jpg", "width": 8, "height": 8}],
                "annotations": [],
                "categories": []
            }
        ),
        encoding="utf-8"
    )
    store = ProjectStore(resolve_workspace(project))
    monkeypatch.setattr("app.services.dataset_service.repo", store)
    request = DatasetCreateRequest(
        name="coco",
        coco_json_path=str(coco_path),
        storage=StorageOptions(protocol="file", image_root=str(image_root))
    )
    first = dataset_service.create(request)
    second = dataset_service.create(request)
    assert second.id == first.id
    assert len(store.list_datasets()) == 1

    coco_path.write_text(coco_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    third = dataset_service.create(request)
    assert third.id != first.id
    store.close()


def test_delete_dataset_removes_predictions_embeddings_and_allows_clean_reload(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    project = _project(tmp_path)
    image_root = project / "images"
    image_root.mkdir()
    image = image_root / "a.jpg"
    image.write_bytes(b"image")
    coco_path = project / "annotations.json"
    coco_path.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "a.jpg", "width": 8, "height": 8}],
                "annotations": [],
                "categories": []
            }
        ),
        encoding="utf-8"
    )
    workspace = resolve_workspace(project)
    store = ProjectStore(workspace)
    monkeypatch.setattr("app.services.dataset_service.repo", store)
    request = DatasetCreateRequest(
        name="coco",
        coco_json_path=str(coco_path),
        storage=StorageOptions(protocol="file", image_root=str(image_root))
    )
    dataset = dataset_service.create(request)
    saved = store.create_saved_view(
        dataset_id=dataset.id,
        name="all",
        description="",
        spec=ViewSpec(filters=[], page=1, page_size=10)
    )
    prediction = store.replace_prediction_run(
        dataset_id=dataset.id,
        name="preds",
        source_path=str(project / "preds.json"),
        rows=[(1, 1, 1, "car", 0.0, 0.0, 2.0, 2.0, 0.9)],
        unknown_image_count=0
    )
    inside_dir = store.embedding_dir(dataset.id) / "run-inside"
    inside_dir.mkdir()
    inside_file = inside_dir / "vectors.parquet"
    inside_file.write_bytes(b"inside")
    outside_dir = tmp_path / "external-embeddings" / "run-outside"
    outside_dir.mkdir(parents=True)
    outside_file = outside_dir / "vectors.parquet"
    outside_file.write_bytes(b"outside")
    inside_run = store.create_run_record(
        dataset_id=dataset.id,
        run_type="embedding",
        config={"model_id": "clip"},
        status="done",
        artifact_path=str(inside_file),
        artifact_paths={"parquet": str(inside_file)}
    )
    outside_run = store.create_run_record(
        dataset_id=dataset.id,
        run_type="embedding",
        config={"model_id": "clip"},
        status="done",
        artifact_path=str(outside_file),
        artifact_paths={"parquet": str(outside_file)}
    )
    write_session(workspace.data_root, {"dataset_id": dataset.id, "view": None, "predictions": None})
    dataset_dir = workspace.data_root / "datasets" / dataset.id

    dataset_service.delete(dataset.id)

    assert store.list_datasets() == []
    assert not dataset_dir.exists()
    assert not inside_file.exists()
    assert not outside_file.exists()
    assert coco_path.is_file()
    catalog = json.loads((workspace.data_root / "catalog.json").read_text(encoding="utf-8"))
    assert catalog["datasets"] == []
    assert saved.id not in catalog["saved_views"]
    assert inside_run.id not in catalog["runs"]
    assert outside_run.id not in catalog["runs"]
    assert prediction.id
    session = json.loads((workspace.data_root / "session.json").read_text(encoding="utf-8"))
    assert session["dataset_id"] is None

    reloaded = dataset_service.create(request)
    assert reloaded.id != dataset.id
    assert len(store.list_datasets()) == 1
    store.close()


def test_delete_dataset_api_returns_404_for_missing_dataset(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    store = ProjectStore(resolve_workspace(_project(tmp_path)))
    from app import repositories

    previous = repositories._repo
    repositories.set_repo(store)
    try:
        client = TestClient(app)
        missing = client.delete("/api/v1/datasets/missing-id")
        assert missing.status_code == 404
    finally:
        repositories.set_repo(previous)
        store.close()


def test_session_round_trip(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    store = ProjectStore(resolve_workspace(_project(tmp_path)))
    from app import repositories

    previous = repositories._repo
    repositories.set_repo(store)
    try:
        client = TestClient(app)
        empty = client.get("/api/v1/session")
        assert empty.status_code == 200
        assert empty.json()["dataset_id"] is None
        saved = client.put(
            "/api/v1/session",
            json={
                "dataset_id": "dataset-1",
                "view": {"filters": [], "group_by": "class", "page": 1, "page_size": 20}
            }
        )
        assert saved.status_code == 200
        loaded = client.get("/api/v1/session")
        assert loaded.json()["dataset_id"] == "dataset-1"
        assert loaded.json()["view"]["group_by"] == "class"
    finally:
        repositories.set_repo(previous)
        store.close()
