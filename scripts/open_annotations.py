#!/usr/bin/env python3
from __future__ import annotations

from datalens.launcher import serve

COCO_JSON = "/media/max/8TB Drive/data/ODCT/External_Datasets/SongdoVision/train/coco_annotations_abs.json"
IMAGE_ROOT = ""
DATASET_NAME = "SongdoVision"


def main() -> None:
    serve(
        coco_json=COCO_JSON,
        image_root=IMAGE_ROOT or None,
        dataset_name=DATASET_NAME,
    )


if __name__ == "__main__":
    main()
