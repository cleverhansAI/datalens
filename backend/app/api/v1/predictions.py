from fastapi import APIRouter, HTTPException

from app.models.schemas import PredictionLoadRequest, PredictionSummaryRequest
from app.services.prediction_service import prediction_service
from app.services.task_service import task_service
from app.services.view_service import QueryCancelled

router = APIRouter(prefix="/datasets", tags=["predictions"])


@router.get("/{dataset_id}/predictions")
def list_prediction_runs(dataset_id: str):
    try:
        return prediction_service.list_runs(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/{dataset_id}/predictions")
def load_prediction_run(dataset_id: str, request: PredictionLoadRequest):
    try:
        return prediction_service.load(dataset_id, request)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{dataset_id}/predictions/async")
def load_prediction_run_async(dataset_id: str, request: PredictionLoadRequest):
    return task_service.create_task(
        lambda progress_callback: prediction_service.load(
            dataset_id, request, progress_callback=progress_callback
        ).model_dump(mode="json")
    )


@router.post("/{dataset_id}/predictions/summary")
def prediction_summary(dataset_id: str, request: PredictionSummaryRequest):
    try:
        return prediction_service.summary(dataset_id, request)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/{dataset_id}/predictions/summary/async")
def prediction_summary_async(dataset_id: str, request: PredictionSummaryRequest):
    def job(progress_callback):
        try:
            return prediction_service.summary(
                dataset_id,
                request,
                progress_callback=progress_callback,
            ).model_dump(mode="json")
        except QueryCancelled as exc:
            raise RuntimeError(str(exc)) from exc

    return task_service.create_task(job)


@router.delete("/{dataset_id}/predictions/{run_id}")
def delete_prediction_run(dataset_id: str, run_id: str):
    try:
        prediction_service.delete_run(dataset_id, run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": True}
