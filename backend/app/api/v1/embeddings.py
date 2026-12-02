from fastapi import APIRouter, HTTPException

from app.models.schemas import EmbeddingRenameRequest, EmbeddingRunRequest
from app.services.embedding_service import embedding_service
from app.services.task_service import task_service

router = APIRouter(prefix="/embeddings", tags=["embeddings"])


@router.post("/run")
def run_embeddings(request: EmbeddingRunRequest):
    try:
        return embedding_service.run(request)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/run_async")
def run_embeddings_async(request: EmbeddingRunRequest):
    try:
        task = task_service.create_task(
            lambda progress_callback: embedding_service.run(
                request,
                progress_callback=progress_callback
            ).model_dump(mode="json")
        )
        return task
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{dataset_id}/runs")
def list_embedding_runs(dataset_id: str):
    return embedding_service.list_runs(dataset_id)


@router.patch("/{run_id}")
def rename_embedding_run(run_id: str, request: EmbeddingRenameRequest):
    try:
        return embedding_service.rename(run_id, request.name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/{run_id}")
def delete_embedding_run(run_id: str):
    try:
        embedding_service.delete(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": True}


@router.get("/projection/{run_id}")
def get_embedding_projection(run_id: str, method: str = "pca"):
    try:
        return embedding_service.get_projection(run_id, method=method)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/similar/{run_id}")
def similar_embeddings(run_id: str, entity_id: int, limit: int = 50):
    try:
        return embedding_service.neighbors(run_id, entity_id, limit)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
