from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Artifact, ConvertJob, Dataset, TrainJob
from app.plugins.registry import list_plugins, plugin_payload
from app.routers.jobs import convert_payload, train_payload
from app.services.storage import SAMPLE_NAME
from app.tasks.catalog import list_tasks
from app.training.registry import adapter_payload, list_adapters

router = APIRouter(prefix="/api", tags=["catalog"])


@router.get("/health")
def health() -> dict:
    return {"status": "ok", "name": "KMLOPS"}


@router.get("/overview")
def overview(db: Session = Depends(get_db)) -> dict:
    datasets = db.scalars(select(Dataset).order_by(Dataset.created_at.desc())).all()
    sample = next((item for item in datasets if item.name == SAMPLE_NAME), None)
    recent_jobs = db.scalars(select(TrainJob).order_by(TrainJob.created_at.desc()).limit(6)).all()
    recent_converts = db.scalars(select(ConvertJob).order_by(ConvertJob.created_at.desc()).limit(6)).all()
    return {
        "datasets": len(datasets),
        "train_jobs": db.scalar(select(func.count()).select_from(TrainJob)) or 0,
        "running_jobs": db.scalar(
            select(func.count()).select_from(TrainJob).where(TrainJob.status.in_(("queued", "running")))
        )
        or 0,
        "artifacts": db.scalar(select(func.count()).select_from(Artifact)) or 0,
        "convert_jobs": db.scalar(select(func.count()).select_from(ConvertJob)) or 0,
        "sample_dataset_id": sample.id if sample else None,
        "recent_jobs": [train_payload(db, job) for job in recent_jobs],
        "recent_converts": [convert_payload(db, job) for job in recent_converts],
    }


@router.get("/tasks")
def tasks() -> list[dict]:
    return list_tasks()


@router.get("/frameworks")
def frameworks() -> list[dict]:
    return [adapter_payload(adapter) for adapter in list_adapters()]


@router.get("/plugins")
def plugins() -> list[dict]:
    return [plugin_payload(plugin) for plugin in list_plugins()]
