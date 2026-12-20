from __future__ import annotations

import hashlib
import io
import mimetypes
import tempfile
from pathlib import Path
from urllib.parse import unquote, urlparse

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, Response

router = APIRouter(prefix="/media", tags=["media"])

_THUMB_CACHE = Path(tempfile.gettempdir()) / "datalens-thumbs"
_MAX_THUMB_WIDTH = 1280


def _resolve_local_path(raw_path: str) -> Path:
    decoded = unquote(raw_path)
    if decoded.startswith("file://"):
        parsed = urlparse(decoded)
        if parsed.scheme != "file":
            raise HTTPException(status_code=400, detail="Only local file paths are supported.")
        path = Path(parsed.path)
    elif "://" in decoded:
        raise HTTPException(status_code=400, detail="Only local file paths are supported.")
    else:
        path = Path(decoded)
    return path.expanduser().resolve()


@router.get("/image")
def get_image(
    path: str = Query(..., description="Absolute local image path"),
    crop: str | None = Query(default=None, description="x,y,width,height crop"),
    w: int | None = Query(default=None, description="Optional thumbnail max width"),
):
    local_path = _resolve_local_path(path)
    if not local_path.exists() or not local_path.is_file():
        raise HTTPException(status_code=404, detail=f"Image not found: {local_path}")
    if crop:
        return _cropped(local_path, crop, w)
    if w is not None:
        return _thumbnail(local_path, w)
    media_type, _ = mimetypes.guess_type(str(local_path))
    return FileResponse(
        str(local_path),
        media_type=media_type or "application/octet-stream",
        headers={"Cache-Control": "public, max-age=86400"},
    )


def _thumb_width(width: int | None) -> int | None:
    if width is None:
        return None
    return max(32, min(int(width), _MAX_THUMB_WIDTH))


def _cache_path(path: Path, width: int, crop: str | None) -> Path:
    stamp = f"{path}:{path.stat().st_mtime_ns}:{width}:{crop or ''}"
    digest = hashlib.sha1(stamp.encode("utf-8")).hexdigest()
    return _THUMB_CACHE / f"{digest}.jpg"


def _thumbnail(path: Path, width: int) -> Response:
    target = _thumb_width(width)
    if target is None:
        raise HTTPException(status_code=400, detail="Thumbnail width is required")
    cached = _cache_path(path, target, None)
    if cached.is_file():
        return FileResponse(
            str(cached),
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=86400"},
        )
    from PIL import Image

    with Image.open(path) as image:
        rgb = image.convert("RGB")
        if rgb.width > target:
            height = max(1, round(rgb.height * (target / rgb.width)))
            rgb = rgb.resize((target, height))
        _THUMB_CACHE.mkdir(parents=True, exist_ok=True)
        rgb.save(cached, format="JPEG", quality=82)
    return FileResponse(
        str(cached),
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=86400"},
    )


def _cropped(path: Path, crop: str, width: int | None = None) -> Response:
    try:
        x, y, crop_width, crop_height = (float(value) for value in crop.split(","))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Crop must be x,y,width,height") from exc
    from PIL import Image

    with Image.open(path) as image:
        left = max(0, int(x))
        top = max(0, int(y))
        right = min(image.width, int(x + crop_width))
        bottom = min(image.height, int(y + crop_height))
        if right <= left or bottom <= top:
            raise HTTPException(status_code=400, detail="Crop is empty")
        cropped = image.crop((left, top, right, bottom)).convert("RGB")
        target = _thumb_width(width)
        if target is not None and cropped.width > target:
            height = max(1, round(cropped.height * (target / cropped.width)))
            cropped = cropped.resize((target, height))
        buffer = io.BytesIO()
        cropped.save(buffer, format="JPEG", quality=85)
    return Response(
        buffer.getvalue(),
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=86400"},
    )
