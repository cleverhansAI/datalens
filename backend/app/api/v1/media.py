from __future__ import annotations

import io
import mimetypes
from pathlib import Path
from urllib.parse import unquote, urlparse

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, Response

router = APIRouter(prefix="/media", tags=["media"])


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
    crop: str | None = Query(default=None, description="x,y,width,height crop")
):
    local_path = _resolve_local_path(path)
    if not local_path.exists() or not local_path.is_file():
        raise HTTPException(status_code=404, detail=f"Image not found: {local_path}")
    if crop:
        return _cropped(local_path, crop)
    media_type, _ = mimetypes.guess_type(str(local_path))
    return FileResponse(str(local_path), media_type=media_type or "application/octet-stream")


def _cropped(path: Path, crop: str) -> Response:
    try:
        x, y, width, height = (float(value) for value in crop.split(","))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Crop must be x,y,width,height") from exc
    from PIL import Image

    with Image.open(path) as image:
        left = max(0, int(x))
        top = max(0, int(y))
        right = min(image.width, int(x + width))
        bottom = min(image.height, int(y + height))
        if right <= left or bottom <= top:
            raise HTTPException(status_code=400, detail="Crop is empty")
        cropped = image.crop((left, top, right, bottom)).convert("RGB")
        buffer = io.BytesIO()
        cropped.save(buffer, format="JPEG", quality=85)
    return Response(buffer.getvalue(), media_type="image/jpeg")
