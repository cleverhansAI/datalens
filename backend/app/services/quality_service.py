from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from app.models.schemas import ImageRecord
from app.repositories import repo


class QualityService:
    def fill_basic(
        self,
        images: list[ImageRecord],
        on_progress: Callable[[int, int], None] | None = None
    ) -> None:
        total = len(images)
        for index, image in enumerate(images, start=1):
            measured = self._measure(image.file_path, appearance=False)
            if measured is not None:
                image.avg_hue = measured["avg_hue"]
                image.phash = measured["phash"]
            if on_progress is not None:
                on_progress(index, total)

    def score_appearance(self, dataset_id: str) -> dict[str, int]:
        bundle = repo.get_dataset_bundle(dataset_id)
        rows: list[tuple[int, float | None, str | None, float | None, float | None]] = []
        for image in bundle.images:
            measured = self._measure(image.file_path, appearance=True)
            if measured is None:
                continue
            rows.append(
                (
                    image.id,
                    measured["avg_hue"],
                    measured["phash"],
                    measured["blur"],
                    measured["brightness"]
                )
            )
        writer = getattr(repo, "update_image_appearance", None)
        if rows and callable(writer):
            writer(dataset_id, rows)
        return {"updated": len(rows)}

    def _measure(self, path: str, *, appearance: bool) -> dict[str, float | str | None] | None:
        file = Path(path)
        if not file.is_file():
            return None
        try:
            import imagehash
            import numpy as np
            from PIL import Image

            with Image.open(file) as image:
                rgb = image.convert("RGB")
                small = rgb.resize((32, 32))
                hsv = small.convert("HSV")
                hue = sum(pixel[0] for pixel in hsv.getdata()) / (32 * 32)
                digest = str(imagehash.phash(rgb))
                blur = None
                brightness = None
                if appearance:
                    gray = np.asarray(rgb.convert("L").resize((128, 128)), dtype=np.float32)
                    brightness = float(gray.mean())
                    if gray.shape[0] > 2 and gray.shape[1] > 2:
                        lap = (
                            -4 * gray[1:-1, 1:-1]
                            + gray[:-2, 1:-1]
                            + gray[2:, 1:-1]
                            + gray[1:-1, :-2]
                            + gray[1:-1, 2:]
                        )
                        blur = float(lap.var())
                return {"avg_hue": float(hue), "phash": digest, "blur": blur, "brightness": brightness}
        except (OSError, ValueError):
            return None


quality_service = QualityService()
