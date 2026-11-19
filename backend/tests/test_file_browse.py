from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app


def test_browse_lists_directories_and_json_files(tmp_path: Path) -> None:
    folder = tmp_path / "predictions"
    folder.mkdir()
    (folder / "run.json").write_text("[]", encoding="utf-8")
    (folder / "notes.txt").write_text("skip", encoding="utf-8")
    (folder / "images").mkdir()
    (folder / ".hidden").mkdir()

    client = TestClient(app)
    response = client.get("/api/v1/files/browse", params={"path": str(folder / "run.json")})
    assert response.status_code == 200
    payload = response.json()
    assert payload["path"] == str(folder)
    assert payload["parent"] == str(tmp_path)
    assert payload["entries"] == [
        {"name": "images", "path": str(folder / "images"), "kind": "dir"},
        {"name": "run.json", "path": str(folder / "run.json"), "kind": "file"}
    ]


def test_browse_missing_directory_returns_404(tmp_path: Path) -> None:
    client = TestClient(app)
    response = client.get("/api/v1/files/browse", params={"path": str(tmp_path / "missing")})
    assert response.status_code == 404


def test_browse_includes_home_and_root_places() -> None:
    client = TestClient(app)
    response = client.get("/api/v1/files/browse", params={"path": str(Path.home())})
    assert response.status_code == 200
    payload = response.json()
    assert payload["home"] == str(Path.home())
    places = {place["path"]: place["name"] for place in payload["places"]}
    assert places[str(Path.home())] == "Home"
    assert places["/"] == "Computer"
