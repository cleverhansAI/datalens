from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app


def test_thumbnail_is_resized_and_cached(tmp_path: Path) -> None:
    source = tmp_path / "sample.jpg"
    Image.new("RGB", (800, 400), color=(12, 80, 160)).save(source, format="JPEG", quality=90)
    client = TestClient(app)
    first = client.get("/api/v1/media/image", params={"path": str(source), "w": 200})
    assert first.status_code == 200
    assert first.headers["content-type"] == "image/jpeg"
    thumb = Image.open(io.BytesIO(first.content))
    assert thumb.size[0] == 200
    assert thumb.size[1] == 100
    second = client.get("/api/v1/media/image", params={"path": str(source), "w": 200})
    assert second.status_code == 200
    assert second.content == first.content


def test_full_image_is_served(tmp_path: Path) -> None:
    source = tmp_path / "full.jpg"
    Image.new("RGB", (64, 32), color=(200, 10, 10)).save(source, format="JPEG")
    client = TestClient(app)
    response = client.get("/api/v1/media/image", params={"path": str(source)})
    assert response.status_code == 200
    assert response.content == source.read_bytes()
