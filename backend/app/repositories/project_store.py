from __future__ import annotations

import json
import shutil
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from app.core.workspace import (
    Workspace,
    file_fingerprint,
    fingerprints_match,
    load_stored_path,
    read_session,
    store_user_path,
    write_session,
)
from app.models.schemas import (
    AnnotationRecord,
    Dataset,
    ImageRecord,
    PredictionRun,
    RunRecord,
    SavedView,
    ViewSpec,
)
from app.repositories.duckdb_repo import DuckDBRepository


class ProjectStore:
    def __init__(self, workspace: Workspace) -> None:
        self.workspace = workspace
        self.data_root = workspace.data_root
        self.data_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connections: dict[str, DuckDBRepository] = {}
        self._public_bundles: dict[str, tuple[int, object]] = {}
        self._catalog = self._read_catalog()

    def close(self) -> None:
        with self._lock:
            for repository in self._connections.values():
                repository.close()
            self._connections.clear()
            self._public_bundles.clear()

    def embedding_dir(self, dataset_id: str) -> Path:
        path = self._dataset_dir(dataset_id) / "embeddings"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def create_dataset(
        self,
        name: str,
        source_uri: str,
        images: list[ImageRecord],
        annotations: list[AnnotationRecord],
        progress_callback=None,
        dataset_id: str | None = None
    ) -> Dataset:
        dataset_id = dataset_id or str(uuid4())
        stored_source = store_user_path(source_uri, self.workspace.project_root)
        stored_images = [
            image.model_copy(
                update={"file_path": store_user_path(image.file_path, self.workspace.project_root)}
            )
            for image in images
        ]
        dataset = self._open(dataset_id).create_dataset(
            name=name,
            source_uri=stored_source,
            images=stored_images,
            annotations=annotations,
            progress_callback=progress_callback,
            dataset_id=dataset_id
        )
        self._public_bundles.pop(dataset_id, None)
        entry = self._entry_from_dataset(dataset, image_root="", fingerprint=None)
        with self._lock:
            self._catalog["datasets"] = [
                item for item in self._catalog["datasets"] if item["id"] != dataset.id
            ]
            self._catalog["datasets"].append(entry)
            self._write_catalog()
            self._write_meta(entry)
        return dataset

    def delete_dataset(self, dataset_id: str) -> None:
        self._require_dataset(dataset_id)
        dataset_dir = self._dataset_dir(dataset_id)
        runs: list[RunRecord] = []
        with self._lock:
            repository = self._connections.pop(dataset_id, None)
        if repository is None:
            db_path = dataset_dir / "catalog.duckdb"
            if db_path.is_file():
                repository = DuckDBRepository(str(db_path))
        if repository is not None:
            try:
                runs = repository.list_runs(dataset_id)
            finally:
                repository.close()
        for run in runs:
            self._remove_run_files(run, dataset_dir)
        if dataset_dir.exists():
            shutil.rmtree(dataset_dir)
        with self._lock:
            self._public_bundles.pop(dataset_id, None)
            self._catalog["datasets"] = [
                entry for entry in self._catalog["datasets"] if str(entry.get("id")) != dataset_id
            ]
            self._catalog["saved_views"] = {
                view_id: owner
                for view_id, owner in self._catalog["saved_views"].items()
                if owner != dataset_id
            }
            self._catalog["runs"] = {
                run_id: owner
                for run_id, owner in self._catalog["runs"].items()
                if owner != dataset_id
            }
            self._write_catalog()
        session = read_session(self.data_root)
        if session.get("dataset_id") == dataset_id:
            write_session(
                self.data_root,
                {"dataset_id": None, "view": None, "predictions": None},
            )

    def list_datasets(self) -> list[Dataset]:
        with self._lock:
            entries = sorted(
                self._catalog["datasets"],
                key=lambda item: str(item.get("created_at", "")),
                reverse=True
            )
        return [self._dataset_from_entry(entry) for entry in entries]

    def find_by_source(self, source: str, image_root: str | None) -> Dataset | None:
        current = file_fingerprint(source, image_root, self.workspace.project_root)
        if current is None:
            return None
        with self._lock:
            matches = [
                entry
                for entry in self._catalog["datasets"]
                if isinstance(entry.get("fingerprint"), dict)
                and fingerprints_match(entry["fingerprint"], current, self.workspace.project_root)
            ]
        if not matches:
            return None
        matches.sort(key=lambda entry: str(entry.get("created_at", "")), reverse=True)
        return self._dataset_from_entry(matches[0])

    def write_fingerprint(self, dataset_id: str, source: str, image_root: str | None) -> None:
        fingerprint = file_fingerprint(source, image_root, self.workspace.project_root)
        if fingerprint is None:
            return
        with self._lock:
            for entry in self._catalog["datasets"]:
                if entry["id"] != dataset_id:
                    continue
                entry["fingerprint"] = fingerprint
                entry["image_root"] = fingerprint["image_root"]
                self._write_catalog()
                self._write_meta(entry)
                return

    def get_dataset_bundle(self, dataset_id: str):
        repository = self._open(dataset_id)
        epoch = repository.bundle_epoch(dataset_id)
        cached = self._public_bundles.get(dataset_id)
        if cached is not None and cached[0] == epoch:
            return cached[1]
        bundle = repository.get_dataset_bundle(dataset_id)
        images = [self._public_image(image) for image in bundle.images]
        public_bundle = type(bundle)(dataset=bundle.dataset, images=images, annotations=bundle.annotations)
        self._public_bundles[dataset_id] = (repository.bundle_epoch(dataset_id), public_bundle)
        return public_bundle

    def bundle_epoch(self, dataset_id: str) -> int:
        return self._open(dataset_id).bundle_epoch(dataset_id)

    def list_view_image_ids(self, dataset_id: str, spec: ViewSpec) -> list[int]:
        self._require_dataset(dataset_id)
        return self._open(dataset_id).list_view_image_ids(dataset_id, spec)

    def set_tag(
        self,
        dataset_id: str,
        *,
        image_id: int,
        annotation_id: int | None,
        tag: str,
        action: str
    ) -> None:
        self._require_dataset(dataset_id)
        self._open(dataset_id).set_tag(
            dataset_id,
            image_id=image_id,
            annotation_id=annotation_id,
            tag=tag,
            action=action
        )
        self._public_bundles.pop(dataset_id, None)

    def delete_tag(self, dataset_id: str, tag: str) -> None:
        self._require_dataset(dataset_id)
        self._open(dataset_id).delete_tag(dataset_id, tag)
        self._public_bundles.pop(dataset_id, None)

    def update_image_appearance(
        self,
        dataset_id: str,
        rows: list[tuple[int, float | None, float | None, str | None, float | None]]
    ) -> None:
        self._require_dataset(dataset_id)
        self._open(dataset_id).update_image_appearance(dataset_id, rows)
        self._public_bundles.pop(dataset_id, None)

    def list_image_targets(self, dataset_id: str, spec: ViewSpec) -> list[tuple[int, str]]:
        self._require_dataset(dataset_id)
        rows = self._open(dataset_id).list_image_targets(dataset_id, spec)
        return [(image_id, self._public_path(path)) for image_id, path in rows]

    def image_file_paths(self, dataset_id: str) -> dict[int, str]:
        self._require_dataset(dataset_id)
        paths = self._open(dataset_id).image_file_paths(dataset_id)
        return {image_id: self._public_path(path) for image_id, path in paths.items()}

    def create_saved_view(self, *, dataset_id: str, name: str, description: str, spec: ViewSpec) -> SavedView:
        saved_view = self._open(dataset_id).create_saved_view(
            dataset_id=dataset_id,
            name=name,
            description=description,
            spec=spec
        )
        with self._lock:
            self._catalog["saved_views"][saved_view.id] = dataset_id
            self._write_catalog()
        return saved_view

    def list_saved_views(self, dataset_id: str) -> list[SavedView]:
        return self._open(dataset_id).list_saved_views(dataset_id)

    def get_saved_view(self, saved_view_id: str) -> SavedView:
        dataset_id = self._dataset_for_saved_view(saved_view_id)
        return self._open(dataset_id).get_saved_view(saved_view_id)

    def update_saved_view(
        self,
        saved_view_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        spec: ViewSpec | None = None
    ) -> SavedView:
        dataset_id = self._dataset_for_saved_view(saved_view_id)
        return self._open(dataset_id).update_saved_view(
            saved_view_id,
            name=name,
            description=description,
            spec=spec
        )

    def delete_saved_view(self, saved_view_id: str) -> None:
        dataset_id = self._dataset_for_saved_view(saved_view_id)
        self._open(dataset_id).delete_saved_view(saved_view_id)
        with self._lock:
            self._catalog["saved_views"].pop(saved_view_id, None)
            self._write_catalog()

    def create_run_record(self, *, dataset_id: str, run_type: str, config: dict, **kwargs) -> RunRecord:
        run = self._open(dataset_id).create_run_record(
            dataset_id=dataset_id,
            run_type=run_type,
            config=config,
            **kwargs
        )
        with self._lock:
            self._catalog["runs"][run.id] = dataset_id
            self._write_catalog()
        return run

    def get_run_record(self, run_id: str) -> RunRecord:
        dataset_id = self._dataset_for_run(run_id)
        return self._open(dataset_id).get_run_record(run_id)

    def update_run_record(self, run_id: str, **kwargs) -> RunRecord:
        dataset_id = self._dataset_for_run(run_id)
        return self._open(dataset_id).update_run_record(run_id, **kwargs)

    def list_runs(self, dataset_id: str, run_type: str | None = None) -> list[RunRecord]:
        return self._open(dataset_id).list_runs(dataset_id, run_type=run_type)

    def delete_run_record(self, run_id: str) -> None:
        dataset_id = self._dataset_for_run(run_id)
        self._open(dataset_id).delete_run_record(run_id)
        with self._lock:
            self._catalog["runs"].pop(run_id, None)
            self._write_catalog()

    def latest_run(self, dataset_id: str, run_type: str | None = None) -> RunRecord | None:
        return self._open(dataset_id).latest_run(dataset_id, run_type=run_type)

    def replace_prediction_run(
        self,
        *,
        dataset_id: str,
        name: str,
        source_path: str,
        rows: list[tuple[int, int, int, str, float, float, float, float, float]],
        unknown_image_count: int,
        progress: Callable[[int, int], None] | None = None
    ) -> PredictionRun:
        self._require_dataset(dataset_id)
        stored_source = store_user_path(source_path, self.workspace.project_root)
        run = self._open(dataset_id).replace_prediction_run(
            dataset_id=dataset_id,
            name=name,
            source_path=stored_source,
            rows=rows,
            unknown_image_count=unknown_image_count,
            progress=progress
        )
        return run.model_copy(update={"source_path": self._public_path(run.source_path)})

    def list_prediction_runs(self, dataset_id: str) -> list[PredictionRun]:
        self._require_dataset(dataset_id)
        return [
            run.model_copy(update={"source_path": self._public_path(run.source_path)})
            for run in self._open(dataset_id).list_prediction_runs(dataset_id)
        ]

    def get_prediction_run(self, dataset_id: str, run_id: str) -> PredictionRun:
        self._require_dataset(dataset_id)
        run = self._open(dataset_id).get_prediction_run(dataset_id, run_id)
        return run.model_copy(update={"source_path": self._public_path(run.source_path)})

    def delete_prediction_run(self, dataset_id: str, run_id: str) -> None:
        self._require_dataset(dataset_id)
        self._open(dataset_id).delete_prediction_run(dataset_id, run_id)

    def list_prediction_rows(
        self,
        dataset_id: str,
        run_id: str
    ) -> list[tuple[int, int, int, str, float, float, float, float, float]]:
        self._require_dataset(dataset_id)
        return self._open(dataset_id).list_prediction_rows(dataset_id, run_id)

    def list_prediction_rows_for_images(
        self,
        dataset_id: str,
        run_id: str,
        image_ids: list[int]
    ) -> list[tuple[int, int, int, str, float, float, float, float, float]]:
        self._require_dataset(dataset_id)
        return self._open(dataset_id).list_prediction_rows_for_images(dataset_id, run_id, image_ids)

    def _open(self, dataset_id: str) -> DuckDBRepository:
        with self._lock:
            existing = self._connections.get(dataset_id)
            if existing is not None:
                return existing
            path = self._dataset_dir(dataset_id) / "catalog.duckdb"
            path.parent.mkdir(parents=True, exist_ok=True)
            repository = DuckDBRepository(str(path))
            self._connections[dataset_id] = repository
            return repository

    def _dataset_dir(self, dataset_id: str) -> Path:
        return self.data_root / "datasets" / dataset_id

    def _remove_run_files(self, run: RunRecord, dataset_dir: Path) -> None:
        paths: list[Path] = []
        if run.artifact_path:
            paths.append(Path(run.artifact_path))
        for value in run.artifact_paths.values():
            if isinstance(value, str) and value:
                paths.append(Path(value))
        dataset_root = dataset_dir.resolve()
        for path in paths:
            try:
                resolved = path.resolve()
            except OSError:
                continue
            if resolved == dataset_root or dataset_root in resolved.parents:
                continue
            parent = resolved.parent if resolved.is_file() or not resolved.exists() else resolved
            if parent.name == run.id:
                shutil.rmtree(parent, ignore_errors=True)
            elif resolved.is_file():
                resolved.unlink(missing_ok=True)

    def _dataset_for_saved_view(self, saved_view_id: str) -> str:
        dataset_id = self._catalog["saved_views"].get(saved_view_id)
        if not isinstance(dataset_id, str):
            raise KeyError(f"Saved view not found: {saved_view_id}")
        return dataset_id

    def _dataset_for_run(self, run_id: str) -> str:
        dataset_id = self._catalog["runs"].get(run_id)
        if not isinstance(dataset_id, str):
            raise KeyError(f"Run not found: {run_id}")
        return dataset_id

    def _entry_from_dataset(
        self,
        dataset: Dataset,
        *,
        image_root: str,
        fingerprint: dict[str, object] | None
    ) -> dict[str, object]:
        return {
            "id": dataset.id,
            "name": dataset.name,
            "source_uri": dataset.source_uri,
            "created_at": dataset.created_at.isoformat(),
            "image_count": dataset.image_count,
            "annotation_count": dataset.annotation_count,
            "image_root": image_root,
            "fingerprint": fingerprint
        }

    def _dataset_from_entry(self, entry: dict[str, object]) -> Dataset:
        created_at = datetime.fromisoformat(str(entry["created_at"]))
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=UTC)
        return Dataset(
            id=str(entry["id"]),
            name=str(entry["name"]),
            source_uri=str(entry["source_uri"]),
            created_at=created_at,
            image_count=int(entry.get("image_count", 0)),
            annotation_count=int(entry.get("annotation_count", 0))
        )

    def _require_dataset(self, dataset_id: str) -> None:
        if not any(str(entry.get("id")) == dataset_id for entry in self._catalog["datasets"]):
            raise KeyError(f"Dataset not found: {dataset_id}")

    def _public_path(self, path: str) -> str:
        if "://" in path:
            return path
        return load_stored_path(path, self.workspace.project_root)

    def _public_image(self, image: ImageRecord) -> ImageRecord:
        return image.model_copy(update={"file_path": self._public_path(image.file_path)})

    def _read_catalog(self) -> dict[str, object]:
        path = self.data_root / "catalog.json"
        catalog: dict[str, object] = {"datasets": [], "saved_views": {}, "runs": {}}
        if not path.is_file():
            return catalog
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return catalog
        if not isinstance(payload, dict):
            return catalog
        datasets = payload.get("datasets")
        saved_views = payload.get("saved_views")
        runs = payload.get("runs")
        if isinstance(datasets, list):
            catalog["datasets"] = [item for item in datasets if isinstance(item, dict)]
        if isinstance(saved_views, dict):
            catalog["saved_views"] = {str(key): str(value) for key, value in saved_views.items()}
        if isinstance(runs, dict):
            catalog["runs"] = {str(key): str(value) for key, value in runs.items()}
        return catalog

    def _write_catalog(self) -> None:
        path = self.data_root / "catalog.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self._catalog, indent=2), encoding="utf-8")
        temporary.replace(path)

    def _write_meta(self, entry: dict[str, object]) -> None:
        path = self._dataset_dir(str(entry["id"])) / "meta.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(entry, indent=2), encoding="utf-8")
        temporary.replace(path)
