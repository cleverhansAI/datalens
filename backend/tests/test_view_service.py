from datetime import UTC, datetime

from app.models.schemas import (
    AnnotationRecord,
    Dataset,
    FilterClause,
    ImageRecord,
    SavedView,
    ViewSpec,
)
from app.repositories import DatasetBundle
from app.services import view_service as view_service_module
from app.services.view_service import ViewService


def test_image_id_filter_limits_images() -> None:
    service = ViewService()
    images = [
        ImageRecord(id=1, file_path="/a.jpg", directory_name="a", width=10, height=10, aspect_ratio=1.0),
        ImageRecord(id=2, file_path="/b.jpg", directory_name="a", width=10, height=10, aspect_ratio=1.0)
    ]
    filtered = service._filter_images(images, [FilterClause(field="id", operator="in", value=[2])])
    assert [image.id for image in filtered] == [2]


def test_group_by_directory() -> None:
    service = ViewService()
    bundle = DatasetBundle(
        dataset=Dataset(
            id="d1",
            name="demo",
            source_uri="source.json",
            created_at=datetime.now(tz=UTC),
            image_count=2,
            annotation_count=2
        ),
        images=[
            ImageRecord(id=1, file_path="/a/x.jpg", directory_name="a", width=100, height=50, aspect_ratio=2.0),
            ImageRecord(id=2, file_path="/b/y.jpg", directory_name="b", width=100, height=100, aspect_ratio=1.0)
        ],
        annotations=[
            AnnotationRecord(
                id=1,
                image_id=1,
                class_id=1,
                class_name="car",
                bbox_xywh=(0, 0, 10, 10),
                area=100,
                aspect_ratio=1.0
            ),
            AnnotationRecord(
                id=2,
                image_id=2,
                class_id=2,
                class_name="person",
                bbox_xywh=(0, 0, 10, 10),
                area=100,
                aspect_ratio=1.0
            )
        ]
    )
    groups = service._group_counts(bundle.images, bundle.annotations)
    assert [(group.kind, group.key, group.count) for group in groups] == [
        ("directory", "a", 1),
        ("directory", "b", 1),
        ("class", "car", 1),
        ("class", "person", 1),
        ("image_size", "small", 2),
    ]


def test_class_groups_keep_the_five_largest() -> None:
    service = ViewService()
    images = [ImageRecord(id=1, file_path="/a/x.jpg", directory_name="a", width=100, height=100, aspect_ratio=1.0)]
    annotations = [
        AnnotationRecord(
            id=index,
            image_id=1,
            class_id=index,
            class_name=name,
            bbox_xywh=(0, 0, 10, 10),
            area=100,
            aspect_ratio=1.0
        )
        for index, name in enumerate(["bus", "car", "truck", "person", "bike", "van"], start=1)
        for _ in range({"bus": 1, "car": 6, "truck": 5, "person": 4, "bike": 3, "van": 2}[name])
    ]
    classes = [group.key for group in service._group_counts(images, annotations) if group.kind == "class"]
    assert classes == ["car", "truck", "person", "bike", "van"]


def test_no_filters_returns_all_annotations() -> None:
    service = ViewService()
    anns = [
        AnnotationRecord(
            id=1,
            image_id=1,
            class_id=1,
            class_name="car",
            bbox_xywh=(0, 0, 10, 10),
            area=100,
            aspect_ratio=1.0
        )
    ]
    filtered = service._filter_annotations(anns, ViewSpec().filters)
    assert len(filtered) == 1


def test_bbox_dimension_filters() -> None:
    service = ViewService()
    anns = [
        AnnotationRecord(
            id=1,
            image_id=1,
            class_id=1,
            class_name="car",
            bbox_xywh=(0, 0, 24, 12),
            area=288,
            aspect_ratio=2.0
        ),
        AnnotationRecord(
            id=2,
            image_id=1,
            class_id=2,
            class_name="person",
            bbox_xywh=(0, 0, 60, 80),
            area=4800,
            aspect_ratio=0.75
        )
    ]

    filtered = service._filter_annotations(
        anns,
        [
            FilterClause(field="bbox_width", operator="gte", value=30),
            FilterClause(field="bbox_height", operator="lte", value=90)
        ]
    )

    assert [ann.id for ann in filtered] == [2]


def test_query_preserves_full_view_metadata_when_paginated() -> None:
    service = ViewService()
    bundle = DatasetBundle(
        dataset=Dataset(
            id="d1",
            name="demo",
            source_uri="source.json",
            created_at=datetime.now(tz=UTC),
            image_count=3,
            annotation_count=3
        ),
        images=[
            ImageRecord(id=1, file_path="/a/x.jpg", directory_name="a", width=100, height=50, aspect_ratio=2.0),
            ImageRecord(id=2, file_path="/b/y.jpg", directory_name="b", width=100, height=100, aspect_ratio=1.0),
            ImageRecord(id=3, file_path="/b/z.jpg", directory_name="b", width=120, height=80, aspect_ratio=1.5)
        ],
        annotations=[
            AnnotationRecord(
                id=1,
                image_id=1,
                class_id=1,
                class_name="car",
                bbox_xywh=(0, 0, 10, 10),
                area=100,
                aspect_ratio=1.0
            ),
            AnnotationRecord(
                id=2,
                image_id=2,
                class_id=2,
                class_name="person",
                bbox_xywh=(0, 0, 10, 10),
                area=100,
                aspect_ratio=1.0
            ),
            AnnotationRecord(
                id=3,
                image_id=3,
                class_id=1,
                class_name="car",
                bbox_xywh=(0, 0, 8, 12),
                area=96,
                aspect_ratio=0.67
            )
        ]
    )

    service.resolve = lambda dataset_id, spec, **_kwargs: service._build_full_view(bundle, spec)  # type: ignore[method-assign]
    result = service.query("d1", ViewSpec(group_by="class", page=1, page_size=1))

    assert result.total == 3
    assert result.total_annotations == 3
    assert result.class_distribution == {"car": 2, "person": 1}
    assert result.size_buckets_per_class == {
        "car": {"small": 2, "medium": 0, "large": 0},
        "person": {"small": 1, "medium": 0, "large": 0},
    }
    assert [(group.kind, group.key, group.count) for group in result.groups] == [
        ("directory", "a", 1),
        ("directory", "b", 2),
        ("class", "car", 2),
        ("class", "person", 1),
        ("image_size", "small", 3),
    ]
    assert len(result.images) == 1
    assert len(result.annotations) == 1


def test_query_can_resolve_saved_view(monkeypatch) -> None:
    service = ViewService()
    bundle = DatasetBundle(
        dataset=Dataset(
            id="d1",
            name="demo",
            source_uri="source.json",
            created_at=datetime.now(tz=UTC),
            image_count=2,
            annotation_count=2
        ),
        images=[
            ImageRecord(id=1, file_path="/a/x.jpg", directory_name="a", width=100, height=50, aspect_ratio=2.0),
            ImageRecord(id=2, file_path="/b/y.jpg", directory_name="b", width=100, height=100, aspect_ratio=1.0)
        ],
        annotations=[
            AnnotationRecord(
                id=1,
                image_id=1,
                class_id=1,
                class_name="car",
                bbox_xywh=(0, 0, 10, 10),
                area=100,
                aspect_ratio=1.0
            ),
            AnnotationRecord(
                id=2,
                image_id=2,
                class_id=2,
                class_name="person",
                bbox_xywh=(0, 0, 10, 10),
                area=100,
                aspect_ratio=1.0
            )
        ]
    )
    saved_view = SavedView(
        id="saved-1",
        dataset_id="d1",
        name="cars",
        description="only cars",
        spec=ViewSpec(filters=[FilterClause(field="class", operator="eq", value="car")], page=1, page_size=10),
        created_at=datetime.now(tz=UTC),
        updated_at=datetime.now(tz=UTC)
    )

    monkeypatch.setattr(view_service_module.repo, "get_saved_view", lambda saved_view_id: saved_view)
    monkeypatch.setattr(view_service_module.repo, "get_dataset_bundle", lambda dataset_id: bundle)

    result = service.query("d1", saved_view_id="saved-1")

    assert result.total == 1
    assert result.images[0].id == 1
    assert result.annotations[0].class_name == "car"


def test_directory_filter_limits_images_and_annotations() -> None:
    service = ViewService()
    bundle = DatasetBundle(
        dataset=Dataset(
            id="d1",
            name="demo",
            source_uri="source.json",
            created_at=datetime.now(tz=UTC),
            image_count=3,
            annotation_count=3
        ),
        images=[
            ImageRecord(id=1, file_path="/a/x.jpg", directory_name="a", width=100, height=50, aspect_ratio=2.0),
            ImageRecord(id=2, file_path="/b/y.jpg", directory_name="b", width=100, height=100, aspect_ratio=1.0),
            ImageRecord(id=3, file_path="/b/z.jpg", directory_name="b", width=120, height=80, aspect_ratio=1.5)
        ],
        annotations=[
            AnnotationRecord(
                id=1,
                image_id=1,
                class_id=1,
                class_name="car",
                bbox_xywh=(0, 0, 10, 10),
                area=100,
                aspect_ratio=1.0
            ),
            AnnotationRecord(
                id=2,
                image_id=2,
                class_id=2,
                class_name="person",
                bbox_xywh=(0, 0, 10, 10),
                area=100,
                aspect_ratio=1.0
            ),
            AnnotationRecord(
                id=3,
                image_id=3,
                class_id=1,
                class_name="car",
                bbox_xywh=(0, 0, 8, 12),
                area=96,
                aspect_ratio=0.67
            )
        ]
    )

    result = service._build_full_view(
        bundle,
        ViewSpec(filters=[FilterClause(field="directory", operator="eq", value="b")], page=1, page_size=10)
    )

    assert {image.id for image in result.images} == {2, 3}
    assert {annotation.id for annotation in result.annotations} == {2, 3}


def test_size_buckets_per_class_follow_coco_areas_and_the_view() -> None:
    service = ViewService()
    small_edge = 32.0 * 32.0
    medium_edge = 96.0 * 96.0
    bundle = DatasetBundle(
        dataset=Dataset(
            id="d1",
            name="demo",
            source_uri="source.json",
            created_at=datetime.now(tz=UTC),
            image_count=2,
            annotation_count=4
        ),
        images=[
            ImageRecord(id=1, file_path="/a.jpg", directory_name="a", width=1000, height=1000, aspect_ratio=1.0),
            ImageRecord(id=2, file_path="/b.jpg", directory_name="b", width=1000, height=1000, aspect_ratio=1.0)
        ],
        annotations=[
            AnnotationRecord(id=1, image_id=1, class_id=1, class_name="car", bbox_xywh=(0, 0, 10, 10), area=small_edge - 1, aspect_ratio=1.0),
            AnnotationRecord(id=2, image_id=1, class_id=1, class_name="car", bbox_xywh=(0, 0, 40, 40), area=small_edge, aspect_ratio=1.0),
            AnnotationRecord(id=3, image_id=2, class_id=2, class_name="person", bbox_xywh=(0, 0, 90, 90), area=medium_edge - 1, aspect_ratio=1.0),
            AnnotationRecord(id=4, image_id=2, class_id=2, class_name="person", bbox_xywh=(0, 0, 100, 100), area=medium_edge, aspect_ratio=1.0)
        ]
    )

    full = service._build_full_view(bundle, ViewSpec())
    assert full.size_buckets_per_class == {
        "car": {"small": 1, "medium": 1, "large": 0},
        "person": {"small": 0, "medium": 1, "large": 1},
    }

    cars = service._build_full_view(
        bundle,
        ViewSpec(filters=[FilterClause(field="class", operator="eq", value="car")])
    )
    assert list(cars.size_buckets_per_class) == ["car"]
    assert cars.size_buckets_per_class["car"] == {"small": 1, "medium": 1, "large": 0}


def test_objects_per_image_follows_the_view_and_keeps_the_histogram() -> None:
    service = ViewService()
    bundle = DatasetBundle(
        dataset=Dataset(
            id="d1",
            name="demo",
            source_uri="source.json",
            created_at=datetime.now(tz=UTC),
            image_count=4,
            annotation_count=5
        ),
        images=[
            ImageRecord(id=1, file_path="/empty.jpg", directory_name="a", width=100, height=100, aspect_ratio=1.0),
            ImageRecord(id=2, file_path="/one.jpg", directory_name="a", width=100, height=100, aspect_ratio=1.0),
            ImageRecord(id=3, file_path="/crowd.jpg", directory_name="b", width=100, height=100, aspect_ratio=1.0),
            ImageRecord(id=4, file_path="/person.jpg", directory_name="b", width=100, height=100, aspect_ratio=1.0)
        ],
        annotations=[
            AnnotationRecord(id=1, image_id=2, class_id=1, class_name="car", bbox_xywh=(0, 0, 10, 10), area=100, aspect_ratio=1.0),
            AnnotationRecord(id=2, image_id=3, class_id=1, class_name="car", bbox_xywh=(0, 0, 10, 10), area=100, aspect_ratio=1.0),
            AnnotationRecord(id=3, image_id=3, class_id=1, class_name="car", bbox_xywh=(0, 0, 10, 10), area=100, aspect_ratio=1.0),
            AnnotationRecord(id=4, image_id=3, class_id=1, class_name="car", bbox_xywh=(0, 0, 10, 10), area=100, aspect_ratio=1.0),
            AnnotationRecord(id=5, image_id=4, class_id=2, class_name="person", bbox_xywh=(0, 0, 10, 10), area=100, aspect_ratio=1.0)
        ]
    )

    full = service._build_full_view(bundle, ViewSpec())
    assert [(bin.label, bin.image_count) for bin in full.objects_per_image] == [
        ("0", 1),
        ("1", 2),
        ("2", 0),
        ("3", 1)
    ]
    assert full.objects_per_image_median == 1
    assert full.objects_per_image_mean == 1.25

    cars = service._build_full_view(
        bundle,
        ViewSpec(filters=[FilterClause(field="class", operator="eq", value="car")])
    )
    assert [(bin.label, bin.min_count, bin.image_count) for bin in cars.objects_per_image] == [
        ("1", 1, 1),
        ("2", 2, 0),
        ("3", 3, 1)
    ]

    crowded = service._build_full_view(
        bundle,
        ViewSpec(
            filters=[
                FilterClause(field="object_count", operator="gte", value=3),
                FilterClause(field="object_count", operator="lte", value=3)
            ]
        )
    )
    assert [image.id for image in crowded.images] == [3]
    assert crowded.total_annotations == 3
    assert [(bin.label, bin.image_count) for bin in crowded.objects_per_image] == [
        ("0", 1),
        ("1", 2),
        ("2", 0),
        ("3", 1)
    ]


def test_query_object_count_keeps_histogram_and_pages_images(monkeypatch) -> None:
    service = ViewService()
    bundle = DatasetBundle(
        dataset=Dataset(
            id="d1",
            name="demo",
            source_uri="source.json",
            created_at=datetime.now(tz=UTC),
            image_count=2,
            annotation_count=3
        ),
        images=[
            ImageRecord(id=1, file_path="/one.jpg", directory_name="a", width=100, height=100, aspect_ratio=1.0),
            ImageRecord(id=2, file_path="/crowd.jpg", directory_name="a", width=100, height=100, aspect_ratio=1.0)
        ],
        annotations=[
            AnnotationRecord(id=1, image_id=1, class_id=1, class_name="car", bbox_xywh=(0, 0, 10, 10), area=100, aspect_ratio=1.0),
            AnnotationRecord(id=2, image_id=2, class_id=1, class_name="car", bbox_xywh=(0, 0, 10, 10), area=100, aspect_ratio=1.0),
            AnnotationRecord(id=3, image_id=2, class_id=1, class_name="car", bbox_xywh=(0, 0, 10, 10), area=100, aspect_ratio=1.0)
        ]
    )
    monkeypatch.setattr(view_service_module.repo, "get_dataset_bundle", lambda dataset_id: bundle)

    result = service.query(
        "d1",
        ViewSpec(
            filters=[
                FilterClause(field="object_count", operator="gte", value=2),
                FilterClause(field="object_count", operator="lte", value=2)
            ],
            page=1,
            page_size=1
        )
    )

    assert result.total == 1
    assert [image.id for image in result.images] == [2]
    assert [(item.label, item.image_count) for item in result.objects_per_image] == [("1", 1), ("2", 1)]


def test_box_centers_follow_the_view() -> None:
    service = ViewService()
    bundle = DatasetBundle(
        dataset=Dataset(
            id="d1",
            name="demo",
            source_uri="source.json",
            created_at=datetime.now(tz=UTC),
            image_count=1,
            annotation_count=2
        ),
        images=[
            ImageRecord(id=1, file_path="/frame.jpg", directory_name="a", width=100, height=100, aspect_ratio=1.0)
        ],
        annotations=[
            AnnotationRecord(id=1, image_id=1, class_id=1, class_name="car", bbox_xywh=(0, 0, 20, 20), area=400, aspect_ratio=1.0),
            AnnotationRecord(id=2, image_id=1, class_id=2, class_name="person", bbox_xywh=(70, 80, 20, 10), area=200, aspect_ratio=2.0)
        ]
    )

    full = service._build_full_view(bundle, ViewSpec())
    assert full.box_centers.columns == 20
    assert full.box_centers.rows == 12
    assert full.box_centers.counts[1 * 20 + 2] == 1
    assert full.box_centers.counts[10 * 20 + 16] == 1
    assert sum(full.box_centers.counts) == 2

    cars = service._build_full_view(
        bundle,
        ViewSpec(filters=[FilterClause(field="class", operator="eq", value="car")])
    )
    assert cars.box_centers.counts[1 * 20 + 2] == 1
    assert sum(cars.box_centers.counts) == 1


def test_objects_per_image_keeps_the_common_counts_when_a_few_images_are_crowded() -> None:
    service = ViewService()
    images = [
        ImageRecord(
            id=image_id,
            file_path=f"/{image_id}.jpg",
            directory_name="a",
            width=100,
            height=100,
            aspect_ratio=1.0,
        )
        for image_id in range(1, 7)
    ]
    planned = {1: 0, 2: 1, 3: 3, 4: 12, 5: 40, 6: 2208}
    annotations = []
    annotation_id = 1
    for image_id, count in planned.items():
        for _ in range(count):
            annotations.append(
                AnnotationRecord(
                    id=annotation_id,
                    image_id=image_id,
                    class_id=1,
                    class_name="car",
                    bbox_xywh=(0, 0, 10, 10),
                    area=100,
                    aspect_ratio=1.0,
                )
            )
            annotation_id += 1
    bundle = DatasetBundle(
        dataset=Dataset(
            id="d1",
            name="demo",
            source_uri="source.json",
            created_at=datetime.now(tz=UTC),
            image_count=len(images),
            annotation_count=len(annotations),
        ),
        images=images,
        annotations=annotations,
    )

    result = service._build_full_view(bundle, ViewSpec())
    by_min = {item.min_count: item for item in result.objects_per_image}
    assert by_min[0].max_count == 0
    assert by_min[0].image_count == 1
    assert by_min[1].max_count == 1
    assert by_min[1].image_count == 1
    assert by_min[3].image_count == 1
    assert by_min[11].max_count == 20
    assert by_min[11].image_count == 1
    assert by_min[21].image_count == 1
    tail = result.objects_per_image[-1]
    assert tail.min_count == 2001
    assert tail.max_count == 2208
    assert tail.image_count == 1
    assert tail.label == "2k+"
    assert all(item.min_count > 50 or item.max_count < 1000 for item in result.objects_per_image)


def test_query_reuses_cached_membership_for_later_pages(monkeypatch) -> None:
    service = ViewService()
    bundle = DatasetBundle(
        dataset=Dataset(
            id="d1",
            name="demo",
            source_uri="source.json",
            created_at=datetime.now(tz=UTC),
            image_count=3,
            annotation_count=0,
        ),
        images=[
            ImageRecord(id=1, file_path="/a.jpg", directory_name="a", width=10, height=10, aspect_ratio=1.0),
            ImageRecord(id=2, file_path="/b.jpg", directory_name="a", width=10, height=10, aspect_ratio=1.0),
            ImageRecord(id=3, file_path="/c.jpg", directory_name="a", width=10, height=10, aspect_ratio=1.0),
        ],
        annotations=[],
    )
    calls = {"count": 0}

    def fake_bundle(dataset_id: str) -> DatasetBundle:
        calls["count"] += 1
        return bundle

    monkeypatch.setattr(view_service_module.repo, "get_dataset_bundle", fake_bundle)
    first = service.query("d1", ViewSpec(page=1, page_size=1))
    second = service.query("d1", ViewSpec(page=2, page_size=1))
    assert first.images[0].id == 1
    assert second.images[0].id == 2
    assert first.total == 3
    assert calls["count"] == 1
