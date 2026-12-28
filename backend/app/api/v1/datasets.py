from fastapi import APIRouter, HTTPException

from app.models.schemas import DatasetCreateRequest, TagUpdateRequest
from app.repositories import repo
from app.services.dataset_service import dataset_service
from app.services.quality_service import quality_service
from app.services.task_service import task_service

router = APIRouter(prefix="/datasets", tags=["datasets"])


@router.post("")
def create_dataset(request: DatasetCreateRequest):
    try:
        dataset = dataset_service.create(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return dataset


@router.post("/async")
def create_dataset_async(request: DatasetCreateRequest):
    try:
        task = task_service.create_task(
            lambda progress_callback: dataset_service.create(
                request,
                progress_callback=progress_callback
            ).model_dump(mode="json")
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return task


@router.get("")
def list_datasets():
    return dataset_service.list()


@router.delete("/{dataset_id}")
def delete_dataset(dataset_id: str):
    try:
        dataset_service.delete(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": True}


@router.post("/{dataset_id}/tags")
def update_tag(dataset_id: str, request: TagUpdateRequest):
    try:
        repo.set_tag(
            dataset_id,
            image_id=request.image_id,
            annotation_id=request.annotation_id,
            tag=request.tag,
            action=request.action
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True}


@router.delete("/{dataset_id}/tags")
def delete_tag(dataset_id: str, tag: str):
    try:
        repo.delete_tag(dataset_id, tag)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True}


@router.post("/{dataset_id}/quality")
def score_quality(dataset_id: str):
    try:
        task = task_service.create_task(
            lambda progress_callback: quality_service.score_appearance(
                dataset_id,
                progress_callback=progress_callback
            )
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return task
