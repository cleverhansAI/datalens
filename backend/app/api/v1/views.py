from typing import Any

from fastapi import APIRouter, HTTPException

from app.models.schemas import (
    PredictionFilter,
    SavedViewCreateRequest,
    SavedViewUpdateRequest,
    ViewQueryRequest,
    ViewSpec,
)
from app.services.task_service import task_service
from app.services.view_service import QueryCancelled, view_service

router = APIRouter(prefix="/views", tags=["views"])


def _parse_query_request(
    request: dict[str, Any],
) -> tuple[ViewSpec | None, str | None, PredictionFilter | None]:
    if "filters" in request or "group_by" in request or "page" in request or "page_size" in request:
        spec = ViewSpec.model_validate(request)
        return spec, None, None
    parsed = ViewQueryRequest.model_validate(request)
    return parsed.spec, parsed.saved_view_id, parsed.prediction_filter


@router.post("/{dataset_id}/query")
def query_view(dataset_id: str, request: dict[str, Any]):
    spec, saved_view_id, prediction_filter = _parse_query_request(request)
    try:
        return view_service.query(
            dataset_id,
            spec,
            saved_view_id=saved_view_id,
            prediction_filter=prediction_filter
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except QueryCancelled as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/{dataset_id}/query/async")
def query_view_async(dataset_id: str, request: dict[str, Any]):
    spec, saved_view_id, prediction_filter = _parse_query_request(request)
    generation = view_service.bump_generation(dataset_id)

    def job(progress_callback):
        try:
            return view_service.query(
                dataset_id,
                spec,
                saved_view_id=saved_view_id,
                prediction_filter=prediction_filter,
                progress_callback=progress_callback,
                generation=generation,
            ).model_dump(mode="json")
        except QueryCancelled as exc:
            raise RuntimeError(str(exc)) from exc

    return task_service.create_task(job)


@router.get("/{dataset_id}/saved")
def list_saved_views(dataset_id: str):
    try:
        return view_service.list_saved_views(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/{dataset_id}/saved")
def create_saved_view(dataset_id: str, request: SavedViewCreateRequest):
    try:
        return view_service.create_saved_view(dataset_id, request)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/saved/{view_id}")
def get_saved_view(view_id: str):
    try:
        return view_service.get_saved_view(view_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.patch("/saved/{view_id}")
def update_saved_view(view_id: str, request: SavedViewUpdateRequest):
    try:
        return view_service.update_saved_view(view_id, request)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/saved/{view_id}")
def delete_saved_view(view_id: str):
    try:
        view_service.delete_saved_view(view_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": True}
