from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from app.repositories import repo
from app.services.load_progress import notify_progress


class QualityService:
    def score_appearance(
        self,
        dataset_id: str,
        progress_callback: Callable[..., None] | None = None
    ) -> dict[str, int]:
        bundle = repo.get_dataset_bundle(dataset_id)
        total = len(bundle.images)
        rows: list[tuple[int, float | None, str | None, float | None, float | None]] = []
        stride = 1 if total <= 200 else max(1, total // 200)
        notify_progress(
            progress_callback,
            0.0,
            "Scoring images",
            completed=0,
            total=total,
            step="score"
        )
        for index, image in enumerate(bundle.images, start=1):
            measured = self._measure(image.file_path)
            if measured is not None:
                rows.append(
                    (
                        image.id,
                        measured["avg_hue"],
                        measured["phash"],
                        measured["blur"],
                        measured["brightness"]
                    )
                )
            if index == 1 or index == total or index % stride == 0:
                fraction = 0.0 if total <= 0 else index / total
                notify_progress(
                    progress_callback,
                    fraction,
                    f"Scoring images {index} of {total}",
                    completed=index,
                    total=total,
                    step="score"
                )
        writer = getattr(repo, "update_image_appearance", None)
        if rows and callable(writer):
            writer(dataset_id, rows)
        return {"updated": len(rows)}

    def _measure(self, path: str) -> dict[str, float | str | None] | None:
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
                gray = np.asarray(rgb.convert("L").resize((128, 128)), dtype=np.float32)
                brightness = float(gray.mean())
                blur = None
                if gray.shape[0] > 2 and gray.shape[1] > 2:
                    lap = (
                        -4 * gray[1:-1, 1:-1]
                        + gray[:-2, 1:-1]
                        + gray[2:, 1:-1]
                        + gray[1:-1, :-2]
                        + gray[1:-1, 2:]
                    )
                    blur = float(lap.var())
                return {
                    "avg_hue": float(hue),
                    "phash": digest,
                    "blur": blur,
                    "brightness": brightness
                }
        except (OSError, ValueError):
            return None


quality_service = QualityService()
