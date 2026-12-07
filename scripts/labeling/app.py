"""FastAPI app for human structure labeling.

Run::

    uv run python -m scripts.labeling.app --port 8765

Then open http://127.0.0.1:8765/.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .store import CropNotFoundError, InvalidGeometryError, LabelStore

if TYPE_CHECKING:
    from collections.abc import Sequence

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_PATH = STATIC_DIR / "index.html"

app = FastAPI(title="Earthmark labeling")
_DEFAULT_STORE = LabelStore()
app.state.store = _DEFAULT_STORE

app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR), check_dir=False),
    name="static",
)


def get_store() -> LabelStore:
    store = getattr(app.state, "store", None)
    return store if isinstance(store, LabelStore) else _DEFAULT_STORE


class SaveBody(BaseModel):
    polygons: list[list[list[float]]] = Field(default_factory=list)
    lines: list[list[list[float]]] = Field(default_factory=list)
    notes: str = ""
    suppress_ai: bool = False
    suppressed_ai: list[int | str] = Field(default_factory=list)
    reviewed: bool = False


def _not_found(crop: str) -> HTTPException:
    return HTTPException(status_code=404, detail=f"unknown crop: {crop}")


def _task(crop: str) -> dict[str, Any]:
    try:
        return get_store().task(crop)
    except CropNotFoundError as exc:
        raise _not_found(crop) from exc


@app.get("/")
def index() -> FileResponse:
    if not INDEX_PATH.is_file():
        raise HTTPException(status_code=404, detail="index.html is not installed")
    return FileResponse(INDEX_PATH, media_type="text/html")


@app.get("/api/tasks")
def tasks(*, include_unverified: bool = False) -> list[dict[str, Any]]:
    rows = get_store().tasks()
    if include_unverified:
        return rows
    return [
        row
        for row in rows
        if isinstance(row.get("audit"), dict)
        and row["audit"].get("status") in {"verified", "existing_labels"}
    ]


@app.get("/api/tasks/{crop}")
def task(crop: str) -> dict[str, Any]:
    return _task(crop)


@app.get("/api/labels/{crop}")
def labels(crop: str) -> dict[str, Any]:
    try:
        return get_store().labels(crop)
    except CropNotFoundError as exc:
        raise _not_found(crop) from exc


@app.post("/api/labels/{crop}")
def save(crop: str, body: SaveBody) -> dict[str, Any]:
    try:
        return get_store().save(crop, body.model_dump())
    except CropNotFoundError as exc:
        raise _not_found(crop) from exc
    except InvalidGeometryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/images/{crop}.png")
def image(crop: str) -> FileResponse:
    try:
        path = get_store().image_path(crop)
    except CropNotFoundError as exc:
        raise _not_found(crop) from exc
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})


@app.get("/lidar/{crop}.png")
def lidar(crop: str) -> FileResponse:
    try:
        path = get_store().image_path(crop, lidar=True)
    except CropNotFoundError as exc:
        raise _not_found(crop) from exc
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})


@app.post("/api/reset-labels")
def reset_labels() -> dict[str, Any]:
    return get_store().reset_labels()


@app.get("/api/export.geojson")
def export_geojson() -> JSONResponse:
    store = get_store()
    result = store.export()
    if not result.get("exported"):
        raise HTTPException(status_code=404, detail="no human labels to export")
    return JSONResponse(
        store.geojson(),
        media_type="application/geo+json",
        headers={"Content-Disposition": 'attachment; filename="earthmark-labels.geojson"'},
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Earthmark labeling harness")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
