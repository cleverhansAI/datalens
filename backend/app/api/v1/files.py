from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Query

router = APIRouter(prefix="/files", tags=["files"])
_PLACE_CACHE: list[dict[str, str]] | None = None


@router.get("/browse")
def browse_files(path: str | None = Query(default=None)) -> dict[str, object]:
    directory = _directory(path)
    parent = None if directory.parent == directory else str(directory.parent)
    entries: list[dict[str, str]] = []
    try:
        children = list(directory.iterdir())
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=f"Cannot read directory: {directory}") from exc
    for child in children:
        if child.name.startswith("."):
            continue
        try:
            is_dir = child.is_dir()
        except OSError:
            continue
        if is_dir:
            entries.append({"name": child.name, "path": str(child), "kind": "dir"})
        elif child.is_file() and child.suffix.lower() == ".json":
            entries.append({"name": child.name, "path": str(child), "kind": "file"})
    entries.sort(key=lambda entry: (entry["kind"] != "dir", entry["name"].lower()))
    return {
        "path": str(directory),
        "parent": parent,
        "entries": entries,
        "home": str(Path.home()),
        "places": _places()
    }


def _directory(path: str | None) -> Path:
    if path is None or not path.strip():
        return Path.home()
    candidate = Path(path).expanduser()
    try:
        resolved = candidate.resolve()
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Cannot open path: {path}") from exc
    if resolved.is_file():
        resolved = resolved.parent
    if not resolved.is_dir():
        raise HTTPException(status_code=404, detail=f"Directory not found: {resolved}")
    return resolved


def _places() -> list[dict[str, str]]:
    global _PLACE_CACHE
    if _PLACE_CACHE is None:
        _PLACE_CACHE = _load_places()
    return _PLACE_CACHE


def _load_places() -> list[dict[str, str]]:
    places: list[dict[str, str]] = [{"name": "Home", "path": str(Path.home())}]
    seen = {str(Path.home())}
    for root in (Path("/media"), Path("/mnt")):
        for child in _directory_children(root)[:12]:
            nested = _directory_children(child)
            targets = nested[:8] if 0 < len(nested) <= 8 else [child]
            for target in targets:
                path = str(target)
                if path in seen:
                    continue
                seen.add(path)
                places.append({"name": target.name, "path": path})
    if "/" not in seen:
        places.append({"name": "Computer", "path": "/"})
    return _unique_place_names(places)


def _directory_children(path: Path) -> list[Path]:
    if not path.is_dir():
        return []
    children: list[Path] = []
    try:
        entries = list(path.iterdir())
    except OSError:
        return []
    for child in entries:
        if child.name.startswith("."):
            continue
        try:
            if child.is_dir():
                children.append(child)
        except OSError:
            continue
    children.sort(key=lambda child: child.name.lower())
    return children


def _unique_place_names(places: list[dict[str, str]]) -> list[dict[str, str]]:
    counts: dict[str, int] = {}
    for place in places:
        counts[place["name"]] = counts.get(place["name"], 0) + 1
    labeled: list[dict[str, str]] = []
    for place in places:
        name = place["name"]
        if counts[name] > 1 and place["path"] != "/":
            parent = Path(place["path"]).parent.name
            name = f"{parent} / {name}" if parent else name
        labeled.append({"name": name, "path": place["path"]})
    return labeled
