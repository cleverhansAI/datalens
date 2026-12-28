from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import uuid4

import duckdb
import pyarrow as pa

from app.models.schemas import (
    AnnotationRecord,
    Dataset,
    FilterClause,
    ImageRecord,
    PredictionRun,
    RunRecord,
    SavedView,
    ViewSpec,
)
from app.services.load_progress import notify_progress


@dataclass
class DatasetBundle:
    dataset: Dataset
    images: list[ImageRecord] = field(default_factory=list)
    annotations: list[AnnotationRecord] = field(default_factory=list)


_IMAGE_INSERT_COLUMNS: tuple[tuple[str, pa.DataType], ...] = (
    ("dataset_id", pa.string()),
    ("id", pa.int64()),
    ("file_path", pa.string()),
    ("directory_name", pa.string()),
    ("width", pa.int32()),
    ("height", pa.int32()),
    ("aspect_ratio", pa.float64()),
    ("avg_hue", pa.float64()),
    ("phash", pa.string()),
    ("blur", pa.float64()),
    ("brightness", pa.float64()),
)
_ANNOTATION_INSERT_COLUMNS: tuple[tuple[str, pa.DataType], ...] = (
    ("dataset_id", pa.string()),
    ("id", pa.int64()),
    ("image_id", pa.int64()),
    ("class_id", pa.int32()),
    ("class_name", pa.string()),
    ("bbox_x", pa.float64()),
    ("bbox_y", pa.float64()),
    ("bbox_w", pa.float64()),
    ("bbox_h", pa.float64()),
    ("area", pa.float64()),
    ("aspect_ratio", pa.float64()),
    ("polygon_json", pa.string()),
)
_IMAGE_TAG_INSERT_COLUMNS: tuple[tuple[str, pa.DataType], ...] = (
    ("dataset_id", pa.string()),
    ("image_id", pa.int64()),
    ("tag", pa.string()),
)
_ANNOTATION_TAG_INSERT_COLUMNS: tuple[tuple[str, pa.DataType], ...] = (
    ("dataset_id", pa.string()),
    ("annotation_id", pa.int64()),
    ("tag", pa.string()),
)
_ATTRIBUTE_INSERT_COLUMNS: tuple[tuple[str, pa.DataType], ...] = (
    ("dataset_id", pa.string()),
    ("image_id", pa.int64()),
    ("key", pa.string()),
    ("value_text", pa.string()),
    ("value_num", pa.float64()),
)


def _prediction_row(row) -> tuple[int, int, int, str, float, float, float, float, float]:
    return (
        int(row[0]),
        int(row[1]),
        int(row[2]),
        str(row[3]),
        float(row[4]),
        float(row[5]),
        float(row[6]),
        float(row[7]),
        float(row[8]),
    )


class DuckDBRepository:
    _insert_batch_size = 10000

    def __init__(self, db_url: str) -> None:
        self._lock = threading.RLock()
        self._prediction_insert_batch = 25_000
        self._conn = duckdb.connect(self._resolve_path(db_url))
        self._bundles: dict[str, DatasetBundle] = {}
        self._bundle_epoch: dict[str, int] = {}
        self._create_tables()

    def close(self) -> None:
        with self._lock:
            self._bundles.clear()
            if self._conn is None:
                return
            self._conn.execute("CHECKPOINT")
            self._conn.close()
            self._conn = None

    def _resolve_path(self, db_url: str) -> str:
        if db_url.startswith("sqlite:///"):
            # Reuse config key while storing in DuckDB file.
            db_path = db_url.replace("sqlite:///", "")
        else:
            db_path = db_url
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        return db_path

    def _create_tables(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS datasets (
                    id VARCHAR PRIMARY KEY,
                    name VARCHAR NOT NULL,
                    source_uri VARCHAR NOT NULL,
                    created_at TIMESTAMP NOT NULL,
                    image_count INTEGER NOT NULL,
                    annotation_count INTEGER NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS images (
                    dataset_id VARCHAR NOT NULL,
                    id BIGINT NOT NULL,
                    file_path VARCHAR NOT NULL,
                    directory_name VARCHAR NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    aspect_ratio DOUBLE NOT NULL,
                    avg_hue DOUBLE,
                    phash VARCHAR
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS annotations (
                    dataset_id VARCHAR NOT NULL,
                    id BIGINT NOT NULL,
                    image_id BIGINT NOT NULL,
                    class_id INTEGER NOT NULL,
                    class_name VARCHAR NOT NULL,
                    bbox_x DOUBLE NOT NULL,
                    bbox_y DOUBLE NOT NULL,
                    bbox_w DOUBLE NOT NULL,
                    bbox_h DOUBLE NOT NULL,
                    area DOUBLE NOT NULL,
                    aspect_ratio DOUBLE NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS saved_views (
                    id VARCHAR PRIMARY KEY,
                    dataset_id VARCHAR NOT NULL,
                    name VARCHAR NOT NULL,
                    description VARCHAR NOT NULL,
                    spec_json VARCHAR NOT NULL,
                    created_at TIMESTAMP NOT NULL,
                    updated_at TIMESTAMP NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    id VARCHAR PRIMARY KEY,
                    dataset_id VARCHAR NOT NULL,
                    saved_view_id VARCHAR,
                    run_type VARCHAR NOT NULL,
                    status VARCHAR NOT NULL,
                    config_json VARCHAR NOT NULL,
                    view_spec_json VARCHAR,
                    artifact_path VARCHAR,
                    artifact_paths_json VARCHAR NOT NULL,
                    error_message VARCHAR,
                    created_at TIMESTAMP NOT NULL,
                    updated_at TIMESTAMP NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_runs (
                    id VARCHAR PRIMARY KEY,
                    dataset_id VARCHAR NOT NULL,
                    name VARCHAR NOT NULL,
                    source_path VARCHAR NOT NULL,
                    created_at TIMESTAMP NOT NULL,
                    detection_count INTEGER NOT NULL,
                    unknown_image_count INTEGER NOT NULL,
                    score_min DOUBLE NOT NULL,
                    score_max DOUBLE NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    dataset_id VARCHAR NOT NULL,
                    run_id VARCHAR NOT NULL,
                    id BIGINT NOT NULL,
                    image_id BIGINT NOT NULL,
                    class_id INTEGER NOT NULL,
                    class_name VARCHAR NOT NULL,
                    bbox_x DOUBLE NOT NULL,
                    bbox_y DOUBLE NOT NULL,
                    bbox_w DOUBLE NOT NULL,
                    bbox_h DOUBLE NOT NULL,
                    score DOUBLE NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS predictions_by_image
                ON predictions (dataset_id, run_id, image_id)
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS images_by_dataset ON images (dataset_id, id)"
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS annotations_by_dataset_image
                ON annotations (dataset_id, image_id)
                """
            )
            self._conn.execute("ALTER TABLE images ADD COLUMN IF NOT EXISTS blur DOUBLE")
            self._conn.execute("ALTER TABLE images ADD COLUMN IF NOT EXISTS brightness DOUBLE")
            self._conn.execute(
                "ALTER TABLE annotations ADD COLUMN IF NOT EXISTS polygon_json VARCHAR"
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS image_tags (
                    dataset_id VARCHAR NOT NULL,
                    image_id BIGINT NOT NULL,
                    tag VARCHAR NOT NULL,
                    PRIMARY KEY (dataset_id, image_id, tag)
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS annotation_tags (
                    dataset_id VARCHAR NOT NULL,
                    annotation_id BIGINT NOT NULL,
                    tag VARCHAR NOT NULL,
                    PRIMARY KEY (dataset_id, annotation_id, tag)
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS image_attributes (
                    dataset_id VARCHAR NOT NULL,
                    image_id BIGINT NOT NULL,
                    key VARCHAR NOT NULL,
                    value_text VARCHAR,
                    value_num DOUBLE
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS image_attribute_kinds (
                    dataset_id VARCHAR NOT NULL,
                    key VARCHAR NOT NULL,
                    kind VARCHAR NOT NULL,
                    PRIMARY KEY (dataset_id, key)
                );
                """
            )
            self._migrate_image_attributes()
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS image_tags_by_dataset ON image_tags (dataset_id, image_id)"
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS annotation_tags_by_dataset
                ON annotation_tags (dataset_id, annotation_id)
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS image_attributes_by_dataset
                ON image_attributes (dataset_id, image_id)
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS image_attributes_by_key
                ON image_attributes (dataset_id, key)
                """
            )

    def _migrate_image_attributes(self) -> None:
        row = self._conn.execute(
            """
            SELECT sql FROM duckdb_tables()
            WHERE table_name = 'image_attributes'
            """
        ).fetchone()
        table_sql = str(row[0]) if row and row[0] else ""
        if "PRIMARY KEY" not in table_sql.upper():
            return
        self._conn.execute(
            """
            CREATE TABLE image_attributes_migrated (
                dataset_id VARCHAR NOT NULL,
                image_id BIGINT NOT NULL,
                key VARCHAR NOT NULL,
                value_text VARCHAR,
                value_num DOUBLE
            )
            """
        )
        self._conn.execute(
            """
            INSERT INTO image_attributes_migrated
            SELECT dataset_id, image_id, key, value_text, value_num
            FROM image_attributes
            """
        )
        self._conn.execute("DROP TABLE image_attributes")
        self._conn.execute("ALTER TABLE image_attributes_migrated RENAME TO image_attributes")

    def create_dataset(
        self,
        name: str,
        source_uri: str,
        images: list[ImageRecord],
        annotations: list[AnnotationRecord],
        progress_callback: Callable[[float, str], None] | None = None,
        dataset_id: str | None = None,
    ) -> Dataset:
        dataset_id = dataset_id or str(uuid4())
        created_at = datetime.now(tz=UTC).replace(tzinfo=None)
        dataset = Dataset(
            id=dataset_id,
            name=name,
            source_uri=source_uri,
            created_at=datetime.now(tz=UTC),
            image_count=len(images),
            annotation_count=len(annotations),
        )
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                self._conn.execute(
                    """
                    INSERT INTO datasets (id, name, source_uri, created_at, image_count, annotation_count)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [dataset_id, name, source_uri, created_at, len(images), len(annotations)],
                )
                if images:
                    self._insert_records_in_batches(
                        table_name="images",
                        columns=_IMAGE_INSERT_COLUMNS,
                        records=images,
                        row_builder=lambda img: [
                            dataset_id,
                            img.id,
                            img.file_path,
                            img.directory_name,
                            img.width,
                            img.height,
                            img.aspect_ratio,
                            img.avg_hue,
                            img.phash,
                            img.blur,
                            img.brightness,
                        ],
                        progress_callback=progress_callback,
                        step="write_images",
                        progress_message="Adding images to the database",
                    )
                if annotations:
                    self._insert_records_in_batches(
                        table_name="annotations",
                        columns=_ANNOTATION_INSERT_COLUMNS,
                        records=annotations,
                        row_builder=lambda ann: [
                            dataset_id,
                            ann.id,
                            ann.image_id,
                            ann.class_id,
                            ann.class_name,
                            ann.bbox_xywh[0],
                            ann.bbox_xywh[1],
                            ann.bbox_xywh[2],
                            ann.bbox_xywh[3],
                            ann.area,
                            ann.aspect_ratio,
                            json.dumps(ann.polygon) if ann.polygon else None,
                        ],
                        progress_callback=progress_callback,
                        step="write_annotations",
                        progress_message="Adding annotations to the database",
                    )
                self._store_record_extras(dataset_id, images, annotations)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        if progress_callback:
            progress_callback(1.0, "Dataset ingestion complete")
        self.invalidate_bundle(dataset_id)
        return dataset

    def _insert_records_in_batches(
        self,
        *,
        table_name: str,
        columns: tuple[tuple[str, pa.DataType], ...],
        records: list[ImageRecord] | list[AnnotationRecord],
        row_builder: Callable[[ImageRecord | AnnotationRecord], list],
        progress_callback: Callable[..., None] | None,
        step: str,
        progress_message: str,
    ) -> None:
        total = len(records)
        if total == 0:
            return
        notify_progress(
            progress_callback,
            0.0,
            f"{progress_message} 0 of {total}",
            completed=0,
            total=total,
            step=step,
        )
        for start in range(0, total, self._insert_batch_size):
            batch = records[start : start + self._insert_batch_size]
            self._insert_arrow_rows(
                table_name, columns, [row_builder(record) for record in batch]
            )
            completed = start + len(batch)
            notify_progress(
                progress_callback,
                completed / total,
                f"{progress_message} {completed} of {total}",
                completed=completed,
                total=total,
                step=step,
            )

    def _insert_arrow_rows(
        self,
        table_name: str,
        columns: tuple[tuple[str, pa.DataType], ...],
        rows: list[list] | list[tuple],
    ) -> None:
        if not rows:
            return
        arrays = {
            name: pa.array([row[index] for row in rows], type=dtype)
            for index, (name, dtype) in enumerate(columns)
        }
        view_name = "insert_batch"
        self._conn.register(view_name, pa.table(arrays))
        column_sql = ", ".join(name for name, _dtype in columns)
        try:
            self._conn.execute(
                f"INSERT INTO {table_name} ({column_sql}) SELECT {column_sql} FROM {view_name}"
            )
        finally:
            self._conn.unregister(view_name)

    def _store_record_extras(
        self, dataset_id: str, images: list[ImageRecord], annotations: list[AnnotationRecord]
    ) -> None:
        image_tags = [(dataset_id, image.id, tag) for image in images for tag in image.tags if tag]
        annotation_tags = [
            (dataset_id, annotation.id, tag)
            for annotation in annotations
            for tag in annotation.tags
            if tag
        ]
        attributes = []
        kinds: dict[str, str] = {}
        for image in images:
            for key, value in image.attributes.items():
                if isinstance(value, list):
                    kinds[key] = "list"
                    for item in value:
                        row = _attribute_row(dataset_id, image.id, key, item)
                        if row is not None:
                            attributes.append(row)
                    continue
                kinds.setdefault(key, "scalar")
                row = _attribute_row(dataset_id, image.id, key, value)
                if row is not None:
                    attributes.append(row)
        if image_tags:
            self._insert_arrow_rows("image_tags", _IMAGE_TAG_INSERT_COLUMNS, image_tags)
        if annotation_tags:
            self._insert_arrow_rows(
                "annotation_tags", _ANNOTATION_TAG_INSERT_COLUMNS, annotation_tags
            )
        if attributes:
            for start in range(0, len(attributes), self._insert_batch_size):
                self._insert_arrow_rows(
                    "image_attributes",
                    _ATTRIBUTE_INSERT_COLUMNS,
                    attributes[start : start + self._insert_batch_size],
                )
        if kinds:
            self._conn.executemany(
                """
                INSERT INTO image_attribute_kinds (dataset_id, key, kind)
                VALUES (?, ?, ?)
                """,
                [(dataset_id, key, kind) for key, kind in kinds.items()],
            )

    def set_tag(
        self, dataset_id: str, *, image_id: int, annotation_id: int | None, tag: str, action: str
    ) -> None:
        cleaned = tag.strip()
        if not cleaned:
            raise ValueError("Tag is empty")
        with self._lock:
            self._require_dataset(dataset_id)
            if annotation_id is None:
                if action == "remove":
                    self._conn.execute(
                        "DELETE FROM image_tags WHERE dataset_id = ? AND image_id = ? AND tag = ?",
                        [dataset_id, image_id, cleaned],
                    )
                else:
                    self._conn.execute(
                        """
                        INSERT INTO image_tags (dataset_id, image_id, tag)
                        VALUES (?, ?, ?)
                        ON CONFLICT DO NOTHING
                        """,
                        [dataset_id, image_id, cleaned],
                    )
            elif action == "remove":
                self._conn.execute(
                    "DELETE FROM annotation_tags WHERE dataset_id = ? AND annotation_id = ? AND tag = ?",
                    [dataset_id, annotation_id, cleaned],
                )
            else:
                self._conn.execute(
                    """
                    INSERT INTO annotation_tags (dataset_id, annotation_id, tag)
                    VALUES (?, ?, ?)
                    ON CONFLICT DO NOTHING
                    """,
                    [dataset_id, annotation_id, cleaned],
                )
        self.invalidate_bundle(dataset_id)

    def delete_tag(self, dataset_id: str, tag: str) -> None:
        cleaned = tag.strip()
        if not cleaned:
            raise ValueError("Tag is empty")
        with self._lock:
            self._require_dataset(dataset_id)
            self._conn.execute(
                "DELETE FROM image_tags WHERE dataset_id = ? AND tag = ?", [dataset_id, cleaned]
            )
            self._conn.execute(
                "DELETE FROM annotation_tags WHERE dataset_id = ? AND tag = ?",
                [dataset_id, cleaned],
            )
        self.invalidate_bundle(dataset_id)

    def update_image_appearance(
        self,
        dataset_id: str,
        rows: list[tuple[int, float | None, float | None, str | None, float | None]],
    ) -> None:
        with self._lock:
            self._require_dataset(dataset_id)
            self._conn.executemany(
                """
                UPDATE images
                SET avg_hue = COALESCE(?, avg_hue),
                    phash = COALESCE(?, phash),
                    blur = COALESCE(?, blur),
                    brightness = COALESCE(?, brightness)
                WHERE dataset_id = ? AND id = ?
                """,
                [
                    (avg_hue, phash, blur, brightness, dataset_id, image_id)
                    for image_id, avg_hue, phash, blur, brightness in rows
                ],
            )
        self.invalidate_bundle(dataset_id)

    def list_datasets(self) -> list[Dataset]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, name, source_uri, created_at, image_count, annotation_count
                FROM datasets
                ORDER BY created_at DESC
                """
            ).fetchall()
        return [
            Dataset(
                id=row[0],
                name=row[1],
                source_uri=row[2],
                created_at=row[3].replace(tzinfo=UTC),
                image_count=row[4],
                annotation_count=row[5],
            )
            for row in rows
        ]

    def create_saved_view(
        self, *, dataset_id: str, name: str, description: str, spec: ViewSpec
    ) -> SavedView:
        saved_view_id = str(uuid4())
        now = datetime.now(tz=UTC).replace(tzinfo=None)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO saved_views (id, dataset_id, name, description, spec_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    saved_view_id,
                    dataset_id,
                    name,
                    description,
                    self._dump_json(spec.model_dump(mode="json")),
                    now,
                    now,
                ],
            )
        return SavedView(
            id=saved_view_id,
            dataset_id=dataset_id,
            name=name,
            description=description,
            spec=spec,
            created_at=now.replace(tzinfo=UTC),
            updated_at=now.replace(tzinfo=UTC),
        )

    def list_saved_views(self, dataset_id: str) -> list[SavedView]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, dataset_id, name, description, spec_json, created_at, updated_at
                FROM saved_views
                WHERE dataset_id = ?
                ORDER BY updated_at DESC, created_at DESC
                """,
                [dataset_id],
            ).fetchall()
        return [self._saved_view_from_row(row) for row in rows]

    def get_saved_view(self, saved_view_id: str) -> SavedView:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT id, dataset_id, name, description, spec_json, created_at, updated_at
                FROM saved_views
                WHERE id = ?
                """,
                [saved_view_id],
            ).fetchone()
        if row is None:
            raise KeyError(f"Saved view not found: {saved_view_id}")
        return self._saved_view_from_row(row)

    def update_saved_view(
        self,
        saved_view_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        spec: ViewSpec | None = None,
    ) -> SavedView:
        current = self.get_saved_view(saved_view_id)
        updated_name = name if name is not None else current.name
        updated_description = description if description is not None else current.description
        updated_spec = spec if spec is not None else current.spec
        updated_at = datetime.now(tz=UTC).replace(tzinfo=None)
        with self._lock:
            self._conn.execute(
                """
                UPDATE saved_views
                SET name = ?, description = ?, spec_json = ?, updated_at = ?
                WHERE id = ?
                """,
                [
                    updated_name,
                    updated_description,
                    self._dump_json(updated_spec.model_dump(mode="json")),
                    updated_at,
                    saved_view_id,
                ],
            )
        return SavedView(
            id=current.id,
            dataset_id=current.dataset_id,
            name=updated_name,
            description=updated_description,
            spec=updated_spec,
            created_at=current.created_at,
            updated_at=updated_at.replace(tzinfo=UTC),
        )

    def delete_saved_view(self, saved_view_id: str) -> None:
        self.get_saved_view(saved_view_id)
        with self._lock:
            self._conn.execute("DELETE FROM saved_views WHERE id = ?", [saved_view_id])

    def delete_run_record(self, run_id: str) -> None:
        self.get_run_record(run_id)
        with self._lock:
            self._conn.execute("DELETE FROM runs WHERE id = ?", [run_id])

    def create_run_record(
        self,
        *,
        dataset_id: str,
        run_type: str,
        config: dict,
        saved_view_id: str | None = None,
        view_spec: ViewSpec | None = None,
        status: str = "queued",
        artifact_path: str | None = None,
        artifact_paths: dict[str, str] | None = None,
        error_message: str | None = None,
    ) -> RunRecord:
        run_id = str(uuid4())
        now = datetime.now(tz=UTC).replace(tzinfo=None)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO runs (
                    id, dataset_id, saved_view_id, run_type, status, config_json, view_spec_json,
                    artifact_path, artifact_paths_json, error_message, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    run_id,
                    dataset_id,
                    saved_view_id,
                    run_type,
                    status,
                    self._dump_json(config),
                    self._dump_json(view_spec.model_dump(mode="json"))
                    if view_spec is not None
                    else None,
                    artifact_path,
                    self._dump_json(artifact_paths or {}),
                    error_message,
                    now,
                    now,
                ],
            )
        return RunRecord(
            id=run_id,
            dataset_id=dataset_id,
            saved_view_id=saved_view_id,
            run_type=run_type,
            status=status,
            config=config,
            view_spec=view_spec,
            artifact_path=artifact_path,
            artifact_paths=artifact_paths or {},
            error_message=error_message,
            created_at=now.replace(tzinfo=UTC),
            updated_at=now.replace(tzinfo=UTC),
        )

    def get_run_record(self, run_id: str) -> RunRecord:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT id, dataset_id, saved_view_id, run_type, status, config_json, view_spec_json,
                       artifact_path, artifact_paths_json, error_message, created_at, updated_at
                FROM runs
                WHERE id = ?
                """,
                [run_id],
            ).fetchone()
        if row is None:
            raise KeyError(f"Run not found: {run_id}")
        return self._run_record_from_row(row)

    def update_run_record(
        self,
        run_id: str,
        *,
        status: str | None = None,
        config: dict | None = None,
        saved_view_id: str | None = None,
        view_spec: ViewSpec | None = None,
        artifact_path: str | None = None,
        artifact_paths: dict[str, str] | None = None,
        error_message: str | None = None,
    ) -> RunRecord:
        current = self.get_run_record(run_id)
        updated_at = datetime.now(tz=UTC).replace(tzinfo=None)
        next_record = RunRecord(
            id=current.id,
            dataset_id=current.dataset_id,
            saved_view_id=saved_view_id if saved_view_id is not None else current.saved_view_id,
            run_type=current.run_type,
            status=status if status is not None else current.status,
            config=config if config is not None else current.config,
            view_spec=view_spec if view_spec is not None else current.view_spec,
            artifact_path=artifact_path if artifact_path is not None else current.artifact_path,
            artifact_paths=artifact_paths if artifact_paths is not None else current.artifact_paths,
            error_message=error_message if error_message is not None else current.error_message,
            created_at=current.created_at,
            updated_at=updated_at.replace(tzinfo=UTC),
        )
        with self._lock:
            self._conn.execute(
                """
                UPDATE runs
                SET saved_view_id = ?, status = ?, config_json = ?, view_spec_json = ?, artifact_path = ?,
                    artifact_paths_json = ?, error_message = ?, updated_at = ?
                WHERE id = ?
                """,
                [
                    next_record.saved_view_id,
                    next_record.status,
                    self._dump_json(next_record.config),
                    self._dump_json(next_record.view_spec.model_dump(mode="json"))
                    if next_record.view_spec is not None
                    else None,
                    next_record.artifact_path,
                    self._dump_json(next_record.artifact_paths),
                    next_record.error_message,
                    updated_at,
                    run_id,
                ],
            )
        return next_record

    def list_runs(self, dataset_id: str, run_type: str | None = None) -> list[RunRecord]:
        query = """
            SELECT id, dataset_id, saved_view_id, run_type, status, config_json, view_spec_json,
                   artifact_path, artifact_paths_json, error_message, created_at, updated_at
            FROM runs
            WHERE dataset_id = ?
        """
        params: list[str] = [dataset_id]
        if run_type is not None:
            query += " AND run_type = ?"
            params.append(run_type)
        query += " ORDER BY created_at DESC"
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [self._run_record_from_row(row) for row in rows]

    def latest_run(self, dataset_id: str, run_type: str | None = None) -> RunRecord | None:
        runs = self.list_runs(dataset_id, run_type=run_type)
        if not runs:
            return None
        return runs[0]

    def list_image_targets(self, dataset_id: str, spec: ViewSpec) -> list[tuple[int, str]]:
        with self._lock:
            self._require_dataset(dataset_id)
            where_sql, params = _image_target_where(spec)
            order_sql = _image_target_order(spec)
            rows = self._conn.execute(
                f"""
                SELECT images.id, images.file_path
                FROM images
                WHERE images.dataset_id = ?
                {where_sql}
                {order_sql}
                """,
                [dataset_id, *params],
            ).fetchall()
        return [(int(row[0]), str(row[1])) for row in rows]

    def replace_prediction_run(
        self,
        *,
        dataset_id: str,
        name: str,
        source_path: str,
        rows: list[tuple[int, int, int, str, float, float, float, float, float]],
        unknown_image_count: int,
        progress: Callable[[int, int], None] | None = None,
    ) -> PredictionRun:
        scores = [row[8] for row in rows]
        score_min = min(scores) if scores else 0.0
        score_max = max(scores) if scores else 0.0
        created_at = datetime.now(tz=UTC).replace(tzinfo=None)
        with self._lock:
            self._require_dataset(dataset_id)
            existing = self._conn.execute(
                """
                SELECT id FROM prediction_runs
                WHERE dataset_id = ? AND name = ?
                """,
                [dataset_id, name],
            ).fetchone()
            run_id = str(existing[0]) if existing is not None else str(uuid4())
            self._conn.execute(
                "DELETE FROM predictions WHERE dataset_id = ? AND run_id = ?", [dataset_id, run_id]
            )
            self._conn.execute("DELETE FROM prediction_runs WHERE id = ?", [run_id])
            self._conn.execute(
                """
                INSERT INTO prediction_runs (
                    id, dataset_id, name, source_path, created_at, detection_count,
                    unknown_image_count, score_min, score_max
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    run_id,
                    dataset_id,
                    name,
                    source_path,
                    created_at,
                    len(rows),
                    unknown_image_count,
                    score_min,
                    score_max,
                ],
            )
            self._insert_prediction_rows(dataset_id, run_id, rows, progress)
        return PredictionRun(
            id=run_id,
            dataset_id=dataset_id,
            name=name,
            source_path=source_path,
            created_at=created_at.replace(tzinfo=UTC),
            detection_count=len(rows),
            unknown_image_count=unknown_image_count,
            score_min=score_min,
            score_max=score_max,
        )

    def _insert_prediction_rows(
        self,
        dataset_id: str,
        run_id: str,
        rows: list[tuple[int, int, int, str, float, float, float, float, float]],
        progress: Callable[[int, int], None] | None,
    ) -> None:
        total = len(rows)
        if progress is not None:
            progress(0, total)
        batch_size = max(1, self._prediction_insert_batch)
        for start in range(0, total, batch_size):
            chunk = rows[start : start + batch_size]
            self._append_prediction_chunk(dataset_id, run_id, chunk)
            if progress is not None:
                progress(start + len(chunk), total)

    def _append_prediction_chunk(
        self,
        dataset_id: str,
        run_id: str,
        rows: list[tuple[int, int, int, str, float, float, float, float, float]],
    ) -> None:
        import pyarrow as pa

        count = len(rows)
        table = pa.table(
            {
                "dataset_id": pa.array([dataset_id] * count),
                "run_id": pa.array([run_id] * count),
                "id": pa.array([row[0] for row in rows], type=pa.int64()),
                "image_id": pa.array([row[1] for row in rows], type=pa.int64()),
                "class_id": pa.array([row[2] for row in rows], type=pa.int32()),
                "class_name": pa.array([row[3] for row in rows]),
                "bbox_x": pa.array([row[4] for row in rows], type=pa.float64()),
                "bbox_y": pa.array([row[5] for row in rows], type=pa.float64()),
                "bbox_w": pa.array([row[6] for row in rows], type=pa.float64()),
                "bbox_h": pa.array([row[7] for row in rows], type=pa.float64()),
                "score": pa.array([row[8] for row in rows], type=pa.float64()),
            }
        )
        self._conn.register("prediction_batch", table)
        try:
            self._conn.execute(
                """
                INSERT INTO predictions (
                    dataset_id, run_id, id, image_id, class_id, class_name,
                    bbox_x, bbox_y, bbox_w, bbox_h, score
                )
                SELECT dataset_id, run_id, id, image_id, class_id, class_name,
                       bbox_x, bbox_y, bbox_w, bbox_h, score
                FROM prediction_batch
                """
            )
        finally:
            self._conn.unregister("prediction_batch")

    def list_prediction_runs(self, dataset_id: str) -> list[PredictionRun]:
        with self._lock:
            self._require_dataset(dataset_id)
            rows = self._conn.execute(
                """
                SELECT id, dataset_id, name, source_path, created_at, detection_count,
                       unknown_image_count, score_min, score_max
                FROM prediction_runs
                WHERE dataset_id = ?
                ORDER BY created_at
                """,
                [dataset_id],
            ).fetchall()
        return [self._prediction_run_from_row(row) for row in rows]

    def get_prediction_run(self, dataset_id: str, run_id: str) -> PredictionRun:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT id, dataset_id, name, source_path, created_at, detection_count,
                       unknown_image_count, score_min, score_max
                FROM prediction_runs
                WHERE dataset_id = ? AND id = ?
                """,
                [dataset_id, run_id],
            ).fetchone()
        if row is None:
            raise KeyError(f"Prediction run not found: {run_id}")
        return self._prediction_run_from_row(row)

    def delete_prediction_run(self, dataset_id: str, run_id: str) -> None:
        with self._lock:
            self.get_prediction_run(dataset_id, run_id)
            self._conn.execute(
                "DELETE FROM predictions WHERE dataset_id = ? AND run_id = ?", [dataset_id, run_id]
            )
            self._conn.execute(
                "DELETE FROM prediction_runs WHERE dataset_id = ? AND id = ?", [dataset_id, run_id]
            )

    def list_prediction_rows(
        self, dataset_id: str, run_id: str
    ) -> list[tuple[int, int, int, str, float, float, float, float, float]]:
        with self._lock:
            self.get_prediction_run(dataset_id, run_id)
            rows = self._conn.execute(
                """
                SELECT id, image_id, class_id, class_name, bbox_x, bbox_y, bbox_w, bbox_h, score
                FROM predictions
                WHERE dataset_id = ? AND run_id = ?
                ORDER BY id
                """,
                [dataset_id, run_id],
            ).fetchall()
        return [_prediction_row(row) for row in rows]

    def list_prediction_rows_for_images(
        self,
        dataset_id: str,
        run_id: str,
        image_ids: list[int]
    ) -> list[tuple[int, int, int, str, float, float, float, float, float]]:
        if not image_ids:
            return []
        placeholders = ", ".join("?" for _ in image_ids)
        with self._lock:
            self.get_prediction_run(dataset_id, run_id)
            rows = self._conn.execute(
                f"""
                SELECT id, image_id, class_id, class_name, bbox_x, bbox_y, bbox_w, bbox_h, score
                FROM predictions
                WHERE dataset_id = ? AND run_id = ? AND image_id IN ({placeholders})
                ORDER BY id
                """,
                [dataset_id, run_id, *image_ids],
            ).fetchall()
        return [_prediction_row(row) for row in rows]

    def image_file_paths(self, dataset_id: str) -> dict[int, str]:
        with self._lock:
            self._require_dataset(dataset_id)
            rows = self._conn.execute(
                """
                SELECT id, file_path
                FROM images
                WHERE dataset_id = ?
                """,
                [dataset_id],
            ).fetchall()
        return {int(row[0]): str(row[1]) for row in rows}

    def _prediction_run_from_row(self, row) -> PredictionRun:
        created_at = row[4]
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=UTC)
        return PredictionRun(
            id=str(row[0]),
            dataset_id=str(row[1]),
            name=str(row[2]),
            source_path=str(row[3]),
            created_at=created_at,
            detection_count=int(row[5]),
            unknown_image_count=int(row[6]),
            score_min=float(row[7]),
            score_max=float(row[8]),
        )

    def _require_dataset(self, dataset_id: str) -> None:
        row = self._conn.execute("SELECT 1 FROM datasets WHERE id = ?", [dataset_id]).fetchone()
        if row is None:
            raise KeyError(f"Dataset not found: {dataset_id}")

    def bundle_epoch(self, dataset_id: str) -> int:
        with self._lock:
            return self._bundle_epoch.get(dataset_id, 0)

    def invalidate_bundle(self, dataset_id: str) -> None:
        with self._lock:
            self._bundles.pop(dataset_id, None)
            self._bundle_epoch[dataset_id] = self._bundle_epoch.get(dataset_id, 0) + 1

    def get_dataset_bundle(self, dataset_id: str) -> DatasetBundle:
        with self._lock:
            cached = self._bundles.get(dataset_id)
            if cached is not None:
                return cached
            epoch = self._bundle_epoch.get(dataset_id, 0)
            dataset_row = self._conn.execute(
                """
                SELECT id, name, source_uri, created_at, image_count, annotation_count
                FROM datasets
                WHERE id = ?
                """,
                [dataset_id],
            ).fetchone()
            if dataset_row is None:
                raise KeyError(f"Dataset not found: {dataset_id}")

            image_rows = self._conn.execute(
                """
                SELECT id, file_path, directory_name, width, height, aspect_ratio, avg_hue, phash, blur, brightness
                FROM images
                WHERE dataset_id = ?
                ORDER BY id
                """,
                [dataset_id],
            ).fetchall()
            ann_rows = self._conn.execute(
                """
                SELECT id, image_id, class_id, class_name, bbox_x, bbox_y, bbox_w, bbox_h, area, aspect_ratio, polygon_json
                FROM annotations
                WHERE dataset_id = ?
                ORDER BY id
                """,
                [dataset_id],
            ).fetchall()
            image_tag_rows = self._conn.execute(
                "SELECT image_id, tag FROM image_tags WHERE dataset_id = ? ORDER BY tag",
                [dataset_id],
            ).fetchall()
            annotation_tag_rows = self._conn.execute(
                "SELECT annotation_id, tag FROM annotation_tags WHERE dataset_id = ? ORDER BY tag",
                [dataset_id],
            ).fetchall()
            attribute_rows = self._conn.execute(
                """
                SELECT image_id, key, value_text, value_num
                FROM image_attributes
                WHERE dataset_id = ?
                ORDER BY key
                """,
                [dataset_id],
            ).fetchall()
            kind_rows = self._conn.execute(
                """
                SELECT key, kind
                FROM image_attribute_kinds
                WHERE dataset_id = ?
                """,
                [dataset_id],
            ).fetchall()

        dataset = Dataset(
            id=dataset_row[0],
            name=dataset_row[1],
            source_uri=dataset_row[2],
            created_at=dataset_row[3].replace(tzinfo=UTC),
            image_count=dataset_row[4],
            annotation_count=dataset_row[5],
        )
        tags_by_image: dict[int, list[str]] = {}
        for image_id, tag in image_tag_rows:
            tags_by_image.setdefault(int(image_id), []).append(str(tag))
        tags_by_annotation: dict[int, list[str]] = {}
        for annotation_id, tag in annotation_tag_rows:
            tags_by_annotation.setdefault(int(annotation_id), []).append(str(tag))
        kinds = {str(key): str(kind) for key, kind in kind_rows}
        grouped_attributes: dict[tuple[int, str], list[object]] = {}
        for image_id, key, value_text, value_num in attribute_rows:
            value = float(value_num) if value_num is not None else value_text
            grouped_attributes.setdefault((int(image_id), str(key)), []).append(value)
        attributes_by_image: dict[int, dict[str, object]] = {}
        for (image_id, key), values in grouped_attributes.items():
            if kinds.get(key) == "list" or len(values) > 1:
                attributes_by_image.setdefault(image_id, {})[key] = values
            else:
                attributes_by_image.setdefault(image_id, {})[key] = values[0]
        images = [
            ImageRecord(
                id=row[0],
                file_path=row[1],
                directory_name=row[2],
                width=row[3],
                height=row[4],
                aspect_ratio=row[5],
                avg_hue=row[6],
                phash=row[7],
                blur=row[8],
                brightness=row[9],
                tags=tags_by_image.get(int(row[0]), []),
                attributes=attributes_by_image.get(int(row[0]), {}),
            )
            for row in image_rows
        ]
        annotations = [
            AnnotationRecord(
                id=row[0],
                image_id=row[1],
                class_id=row[2],
                class_name=row[3],
                bbox_xywh=(row[4], row[5], row[6], row[7]),
                area=row[8],
                aspect_ratio=row[9],
                tags=tags_by_annotation.get(int(row[0]), []),
                polygon=json.loads(row[10]) if row[10] else None,
            )
            for row in ann_rows
        ]
        bundle = DatasetBundle(dataset=dataset, images=images, annotations=annotations)
        with self._lock:
            cached = self._bundles.get(dataset_id)
            if cached is not None:
                return cached
            if self._bundle_epoch.get(dataset_id, 0) == epoch:
                self._bundles[dataset_id] = bundle
        return bundle

    def list_view_image_ids(self, dataset_id: str, spec: ViewSpec) -> list[int]:
        with self._lock:
            self._require_dataset(dataset_id)
            where_sql, params = _image_target_where(spec)
            order_sql = _image_target_order(spec)
            rows = self._conn.execute(
                f"""
                SELECT images.id
                FROM images
                WHERE images.dataset_id = ?
                {where_sql}
                {order_sql}
                """,
                [dataset_id, *params],
            ).fetchall()
        return [int(row[0]) for row in rows]

    def _saved_view_from_row(self, row: tuple) -> SavedView:
        spec_data = self._load_json(row[4], {})
        return SavedView(
            id=row[0],
            dataset_id=row[1],
            name=row[2],
            description=row[3],
            spec=ViewSpec.model_validate(spec_data),
            created_at=row[5].replace(tzinfo=UTC),
            updated_at=row[6].replace(tzinfo=UTC),
        )

    def _run_record_from_row(self, row: tuple) -> RunRecord:
        view_spec = None
        if row[6]:
            view_spec = ViewSpec.model_validate(self._load_json(row[6], {}))
        return RunRecord(
            id=row[0],
            dataset_id=row[1],
            saved_view_id=row[2],
            run_type=row[3],
            status=row[4],
            config=self._load_json(row[5], {}),
            view_spec=view_spec,
            artifact_path=row[7],
            artifact_paths=self._load_json(row[8], {}),
            error_message=row[9],
            created_at=row[10].replace(tzinfo=UTC),
            updated_at=row[11].replace(tzinfo=UTC),
        )

    def _dump_json(self, payload: dict[str, object]) -> str:
        return json.dumps(payload, separators=(",", ":"))

    def _load_json(self, payload: str | None, default: dict[str, object]) -> dict[str, object]:
        if not payload:
            return default
        return json.loads(payload)


_IMAGE_FILTER_COLUMNS = {
    "directory": "images.directory_name",
    "id": "images.id",
    "blur": "images.blur",
    "brightness": "images.brightness",
    "avg_hue": "images.avg_hue",
}
_ANNOTATION_FILTER_COLUMNS = {
    "class": "annotations.class_name",
    "area": "annotations.area",
    "bbox_width": "annotations.bbox_w",
    "bbox_height": "annotations.bbox_h",
}
_SORT_COLUMNS = {
    "id": "images.id",
    "file_path": "images.file_path",
    "directory_name": "images.directory_name",
    "width": "images.width",
    "height": "images.height",
    "aspect_ratio": "images.aspect_ratio",
}


def _image_target_where(spec: ViewSpec) -> tuple[str, list[object]]:
    params: list[object] = []
    clauses: list[str] = []
    for clause in spec.filters:
        column = _IMAGE_FILTER_COLUMNS.get(clause.field)
        if column is None:
            if clause.field == "tag":
                sql = _tag_exists(clause, params)
                if sql is not None:
                    clauses.append(sql)
            elif clause.field.startswith("attr."):
                sql = _attribute_exists(clause, params)
                if sql is not None:
                    clauses.append(sql)
            continue
        sql = _filter_sql(column, clause, params)
        if sql is not None:
            clauses.append(sql)

    annotation_clauses: list[str] = []
    for clause in spec.filters:
        column = _ANNOTATION_FILTER_COLUMNS.get(clause.field)
        if column is None:
            continue
        sql = _filter_sql(column, clause, params)
        if sql is not None:
            annotation_clauses.append(sql)
    if annotation_clauses:
        joined = " AND ".join(annotation_clauses)
        clauses.append(
            "EXISTS ("
            "SELECT 1 FROM annotations "
            "WHERE annotations.dataset_id = images.dataset_id "
            "AND annotations.image_id = images.id "
            f"AND {joined})"
        )
    if not clauses:
        return "", params
    return "AND " + " AND ".join(clauses), params


def _image_target_order(spec: ViewSpec) -> str:
    column = _SORT_COLUMNS.get(spec.sort_by or "")
    if column is None:
        return "ORDER BY images.id ASC"
    direction = "DESC" if spec.sort_desc else "ASC"
    return f"ORDER BY {column} {direction}, images.id ASC"


def _filter_sql(column: str, clause: FilterClause, params: list[object]) -> str | None:
    if clause.operator == "eq":
        params.append(clause.value)
        return f"{column} = ?"
    if clause.operator == "neq":
        params.append(clause.value)
        return f"{column} <> ?"
    if clause.operator == "gte":
        params.append(clause.value)
        return f"{column} >= ?"
    if clause.operator == "lte":
        params.append(clause.value)
        return f"{column} <= ?"
    if clause.operator == "in":
        values = list(clause.value) if isinstance(clause.value, (list, tuple)) else [clause.value]
        if not values:
            return "1 = 0"
        params.extend(values)
        placeholders = ", ".join("?" for _ in values)
        return f"{column} IN ({placeholders})"
    if clause.operator == "contains":
        params.append(_like_contains(str(clause.value)))
        return f"lower(CAST({column} AS VARCHAR)) LIKE ? ESCAPE '\\'"
    return None


def _tag_exists(clause: FilterClause, params: list[object]) -> str | None:
    values = list(clause.value) if isinstance(clause.value, (list, tuple)) else [clause.value]
    if clause.operator == "eq":
        values = [clause.value]
    elif clause.operator != "in":
        return None
    if not values:
        return "1 = 0"
    text_values = [str(value) for value in values]
    params.extend(text_values)
    params.extend(text_values)
    placeholders = ", ".join("?" for _ in text_values)
    return (
        "("
        "EXISTS (SELECT 1 FROM image_tags WHERE image_tags.dataset_id = images.dataset_id "
        "AND image_tags.image_id = images.id "
        f"AND image_tags.tag IN ({placeholders})) "
        "OR EXISTS (SELECT 1 FROM annotation_tags "
        "JOIN annotations ON annotations.dataset_id = annotation_tags.dataset_id "
        "AND annotations.id = annotation_tags.annotation_id "
        "WHERE annotations.dataset_id = images.dataset_id AND annotations.image_id = images.id "
        f"AND annotation_tags.tag IN ({placeholders}))"
        ")"
    )


_ATTRIBUTE_TEXT = (
    "coalesce("
    "image_attributes.value_text, "
    "CAST(CAST(image_attributes.value_num AS BIGINT) AS VARCHAR), "
    "CAST(image_attributes.value_num AS VARCHAR)"
    ")"
)


def _attribute_exists(clause: FilterClause, params: list[object]) -> str | None:
    key = clause.field.removeprefix("attr.")
    params.append(key)
    if clause.operator in {"eq", "contains"}:
        if clause.operator == "contains":
            params.append(_like_contains(str(clause.value)))
            compare = f"lower({_ATTRIBUTE_TEXT}) LIKE ?"
        else:
            params.append(str(clause.value))
            compare = f"{_ATTRIBUTE_TEXT} = ?"
        return (
            "EXISTS (SELECT 1 FROM image_attributes "
            "WHERE image_attributes.dataset_id = images.dataset_id "
            "AND image_attributes.image_id = images.id "
            f"AND image_attributes.key = ? AND {compare})"
        )
    if clause.operator in {"gte", "lte"}:
        params.append(clause.value)
        operator = ">=" if clause.operator == "gte" else "<="
        return (
            "EXISTS (SELECT 1 FROM image_attributes "
            "WHERE image_attributes.dataset_id = images.dataset_id "
            "AND image_attributes.image_id = images.id "
            f"AND image_attributes.key = ? AND image_attributes.value_num {operator} ?)"
        )
    if clause.operator == "in":
        values = list(clause.value) if isinstance(clause.value, (list, tuple)) else [clause.value]
        if not values:
            return "1 = 0"
        params.extend(str(value) for value in values)
        placeholders = ", ".join("?" for _ in values)
        return (
            "EXISTS (SELECT 1 FROM image_attributes "
            "WHERE image_attributes.dataset_id = images.dataset_id "
            "AND image_attributes.image_id = images.id "
            f"AND image_attributes.key = ? AND {_ATTRIBUTE_TEXT} IN ({placeholders}))"
        )
    return None


def _like_contains(value: str) -> str:
    escaped = value.lower().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _attribute_row(
    dataset_id: str, image_id: int, key: str, value: object
) -> tuple[str, int, str, str | None, float | None] | None:
    if isinstance(value, bool):
        return (dataset_id, image_id, key, "true" if value else "false", None)
    if isinstance(value, (int, float)):
        return (dataset_id, image_id, key, None, float(value))
    if value is not None and str(value) != "":
        return (dataset_id, image_id, key, str(value), None)
    return None
