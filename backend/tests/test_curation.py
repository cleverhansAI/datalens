from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from app.loaders.coco_loader import CocoDatasetLoader
from app.loaders.registry import loader_registry
from app.models.schemas import (
    AnnotationRecord,
    EmbeddingModelSpec,
    EmbeddingRunRequest,
    FilterClause,
    ImageRecord,
    PredictionFilter,
    ViewSpec,
)
from app.repositories import get_repo, set_repo
from app.repositories.duckdb_repo import DuckDBRepository
from app.services.detection_eval import (
    Box,
    ImageEval,
    PredEval,
    images_for_confusion,
    match_predictions,
    select_image_ids,
    slice_stats,
)
from app.services.embedding_service import embedding_service
from app.services.export_service import export_service
from app.services.view_service import ViewService


def _repo(tmp_path: Path) -> tuple[DuckDBRepository, object]:
    previous = get_repo()
    isolated = DuckDBRepository(str(tmp_path / "curation.duckdb"))
    set_repo(isolated)
    return isolated, previous


def _image(image_id: int, directory: str = "cam", **kwargs) -> ImageRecord:
    return ImageRecord(
        id=image_id,
        file_path=f"/tmp/{directory}/{image_id}.jpg",
        directory_name=directory,
        width=100,
        height=80,
        aspect_ratio=1.25,
        **kwargs
    )


def _box(annotation_id: int, image_id: int, name: str = "car", **kwargs) -> AnnotationRecord:
    return AnnotationRecord(
        id=annotation_id,
        image_id=image_id,
        class_id=1,
        class_name=name,
        bbox_xywh=(10, 10, 20, 20),
        area=400,
        aspect_ratio=1,
        **kwargs
    )


def test_similarity_anchor_orders_neighbors(tmp_path: Path) -> None:
    isolated, previous = _repo(tmp_path)
    try:
        dataset = isolated.create_dataset(
            name="similar",
            source_uri="similar.json",
            images=[_image(1), _image(2), _image(3)],
            annotations=[]
        )
        run = embedding_service.run(
            EmbeddingRunRequest(
                dataset_id=dataset.id,
                model=EmbeddingModelSpec(provider="custom", model_id="curation-similar", mode="image", batch_size=2)
            )
        )
        neighbors = embedding_service.neighbors(run.id, 1, limit=2)
        assert neighbors[0]["entity_id"] == 1
        assert len(neighbors) == 2
        service = ViewService()
        view = service.resolve(
            dataset.id,
            ViewSpec(similarity={"run_id": run.id, "entity_id": 1, "limit": 2})
        )
        assert [image.id for image in view.images] == [item["image_id"] for item in neighbors]
    finally:
        isolated.close()
        set_repo(previous)


def test_object_unit_pages_annotations(tmp_path: Path) -> None:
    isolated, previous = _repo(tmp_path)
    try:
        dataset = isolated.create_dataset(
            name="objects",
            source_uri="objects.json",
            images=[_image(1), _image(2)],
            annotations=[_box(10, 1, "car"), _box(11, 1, "person"), _box(12, 2, "car")]
        )
        service = ViewService()
        view = service.query(
            dataset.id,
            ViewSpec(unit="object", filters=[FilterClause(field="class", operator="eq", value="car")], page=1, page_size=1)
        )
        assert view.unit == "object"
        assert view.total_annotations == 2
        assert [annotation.id for annotation in view.annotations] == [10]
        assert [image.id for image in view.images] == [1]
    finally:
        isolated.close()
        set_repo(previous)


def test_tags_round_trip_through_coco(tmp_path: Path) -> None:
    isolated, previous = _repo(tmp_path)
    try:
        dataset = isolated.create_dataset(
            name="tagged",
            source_uri="tagged.json",
            images=[_image(1, tags=["train"]), _image(2, tags=["val"])],
            annotations=[_box(10, 1, tags=["review"]), _box(11, 2)]
        )
        isolated.set_tag(dataset.id, image_id=2, annotation_id=11, tag="wrong-label", action="add")
        service = ViewService()
        view = service.resolve(dataset.id, ViewSpec(filters=[FilterClause(field="tag", operator="in", value=["train", "review"])]))
        assert [image.id for image in view.images] == [1]
        path = export_service.export_view_to_coco(dataset.id, ViewSpec())
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        assert payload["images"][0]["tags"] == ["train"]
        assert payload["annotations"][1]["tags"] == ["wrong-label"]
        reloaded = CocoDatasetLoader().load(path, {"protocol": "file", "options": {}})
        assert reloaded.annotations[1].tags == ["wrong-label"]
        isolated.delete_tag(dataset.id, "wrong-label")
        isolated.delete_tag(dataset.id, "train")
        cleared = isolated.get_dataset_bundle(dataset.id)
        assert cleared.images[0].tags == []
        assert cleared.annotations[1].tags == []
        assert "review" in cleared.annotations[0].tags
    finally:
        isolated.close()
        set_repo(previous)


def test_attribute_filter_keeps_matching_images(tmp_path: Path) -> None:
    isolated, previous = _repo(tmp_path)
    try:
        dataset = isolated.create_dataset(
            name="attrs",
            source_uri="attrs.json",
            images=[
                _image(1, attributes={"site": "harbor", "gain": 1.5}),
                _image(2, attributes={"site": "dock", "gain": 4})
            ],
            annotations=[_box(10, 1), _box(11, 2)]
        )
        service = ViewService()
        view = service.resolve(
            dataset.id,
            ViewSpec(
                filters=[
                    FilterClause(field="attr.site", operator="eq", value="harbor"),
                    FilterClause(field="attr.gain", operator="lte", value=2)
                ]
            )
        )
        assert [image.id for image in view.images] == [1]
        bundle = isolated.get_dataset_bundle(dataset.id)
        assert bundle.images[0].attributes["site"] == "harbor"
        assert bundle.images[0].attributes["gain"] == 1.5
    finally:
        isolated.close()
        set_repo(previous)


def test_metadata_list_filter_and_catalog(tmp_path: Path) -> None:
    isolated, previous = _repo(tmp_path)
    try:
        dataset = isolated.create_dataset(
            name="metadata",
            source_uri="metadata.json",
            images=[
                _image(
                    1,
                    attributes={
                        "camera_id": 3,
                        "metadata.thermal": "true",
                        "metadata.source": "UAV_THERMAL_VAL",
                        "metadata.scene_flags": ["LIGHTING DAY", "WEATHER SUN"],
                    },
                ),
                _image(
                    2,
                    attributes={
                        "camera_id": 2,
                        "metadata.thermal": "false",
                        "metadata.source": "COCO_VAL",
                        "metadata.scene_flags": ["LIGHTING DAY"],
                    },
                ),
            ],
            annotations=[_box(10, 1), _box(11, 2)],
        )
        service = ViewService()
        view = service.resolve(
            dataset.id,
            ViewSpec(
                filters=[
                    FilterClause(field="attr.metadata.thermal", operator="eq", value="true"),
                    FilterClause(field="attr.metadata.scene_flags", operator="eq", value="WEATHER SUN"),
                ]
            ),
        )
        assert [image.id for image in view.images] == [1]
        bundle = isolated.get_dataset_bundle(dataset.id)
        assert bundle.images[0].attributes["metadata.scene_flags"] == ["LIGHTING DAY", "WEATHER SUN"]
        from app.services.stats_service import stats_service

        stats = stats_service.image_stats(dataset.id)
        metadata_keys = [item["key"] for item in stats["metadata"]]
        assert metadata_keys[:3] == ["camera_id", "metadata.thermal", "metadata.source"]
        thermal = next(item for item in stats["metadata"] if item["key"] == "metadata.thermal")
        assert thermal["kind"] == "boolean"
        flags = next(item for item in stats["metadata"] if item["key"] == "metadata.scene_flags")
        assert flags["kind"] == "list"
        assert flags["counts"]["LIGHTING DAY"] == 2
    finally:
        isolated.close()
        set_repo(previous)


def test_mistakenness_and_confusion_select_images() -> None:
    ground_truth = [
        Box(id=1, image_id=1, class_id=1, class_name="car", bbox=(0, 0, 10, 10)),
        Box(id=2, image_id=2, class_id=1, class_name="car", bbox=(0, 0, 10, 10))
    ]
    predictions = [
        Box(id=10, image_id=1, class_id=2, class_name="truck", bbox=(0, 0, 10, 10), score=0.9),
        Box(id=11, image_id=2, class_id=1, class_name="car", bbox=(0, 0, 10, 10), score=0.4)
    ]
    matches = match_predictions(ground_truth, predictions, iou_threshold=0.5, ignored_classes=set())
    active = {
        image_id: slice_stats(
            image,
            image_id=image_id,
            score_threshold=0.3,
            iou_threshold=0.5,
            classes=set(),
            max_side=None
        )
        for image_id, image in matches.items()
    }
    ranked = select_image_ids(
        [1, 2],
        active,
        other=None,
        metric="mistakenness",
        percentile=None,
        worst=True,
        false_alarms=False,
        compare=False,
        class_or_size=False,
        bin_ids=None
    )
    assert ranked == [1, 2]
    assert active[1].mistakenness == 0.9
    confusion = images_for_confusion(
        matches,
        gt_class="car",
        pred_class="truck",
        score_threshold=0.3,
        classes=None,
        size=None
    )
    assert confusion == {1}
    empty = ImageEval(
        preds=[
            PredEval(
                id=3,
                class_id=1,
                class_name="car",
                bbox=(0, 0, 4, 4),
                score=0.2,
                outcome="background",
                iou=0,
                matched_gt_id=None,
                overlap_gt_class=None
            )
        ],
        gts=[]
    )
    assert images_for_confusion(
        {9: empty},
        gt_class="background",
        pred_class="car",
        score_threshold=0.3,
        classes=None,
        size=None
    ) == set()


def test_yolo_and_voc_loaders(tmp_path: Path) -> None:
    image_path = tmp_path / "images" / "frame.jpg"
    image_path.parent.mkdir()
    Image.new("RGB", (100, 50), (20, 40, 60)).save(image_path)
    labels = tmp_path / "labels"
    labels.mkdir()
    (labels / "frame.txt").write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")
    (tmp_path / "classes.txt").write_text("person\n", encoding="utf-8")
    yolo = loader_registry.resolve(str(tmp_path))
    loaded = yolo.load(str(tmp_path), {"image_root": None})
    assert loaded.images[0].width == 100
    assert loaded.annotations[0].class_name == "person"
    assert loaded.annotations[0].bbox_xywh[2] == 20

    xml = tmp_path / "frame.xml"
    xml.write_text(
        """
        <annotation>
          <filename>frame.jpg</filename>
          <size><width>100</width><height>50</height></size>
          <object><name>boat</name><bndbox><xmin>1</xmin><ymin>2</ymin><xmax>11</xmax><ymax>12</ymax></bndbox></object>
        </annotation>
        """,
        encoding="utf-8"
    )
    voc = loader_registry.resolve(str(xml))
    voc_loaded = voc.load(str(xml), {"image_root": str(tmp_path / "images")})
    assert voc_loaded.annotations[0].class_name == "boat"
    assert voc_loaded.annotations[0].bbox_xywh == (1.0, 2.0, 10.0, 10.0)


def test_coco_polygon_and_attribute_cap(tmp_path: Path) -> None:
    image = {"id": 1, "file_name": "a.jpg", "width": 10, "height": 10, "coco_url": "http://skip"}
    image.update({f"extra_{index}": index for index in range(20)})
    image["site"] = "pier"
    payload = {
        "images": [image],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [0, 0, 4, 4],
                "segmentation": [[0, 0, 4, 0, 4, 4]]
            }
        ],
        "categories": [{"id": 1, "name": "car"}]
    }
    path = tmp_path / "poly.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = CocoDatasetLoader().load(str(path), {"protocol": "file", "image_root": str(tmp_path), "options": {}})
    assert "coco_url" not in loaded.images[0].attributes
    assert len(loaded.images[0].attributes) == 16
    assert loaded.annotations[0].polygon == [[0.0, 0.0, 4.0, 0.0, 4.0, 4.0]]


def test_prediction_filter_accepts_chart_fields() -> None:
    prediction_filter = PredictionFilter(
        active_run_id="run",
        metric="mistakenness",
        confusion_gt="car",
        confusion_pred="truck",
        min_side=32
    )
    assert prediction_filter.confusion_gt == "car"
    assert prediction_filter.min_side == 32
