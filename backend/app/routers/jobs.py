from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth.deps import require_writer
from app.auth.service import record_audit
from app.config import settings
from app.database import get_db
from app.gates import GateError, resolve_gate
from app.models import Artifact, ConvertJob, Dataset, ModelRelease, ModelSeries, TrainJob, now_iso
from app.services.publish import is_released, load_json, release_block_reason
from app.services.runner import read_log_tail
from app.services.storage import get_version, latest_version
from app.tasks.catalog import modality_of, task_ids

router = APIRouter(prefix="/api", tags=["jobs"])


class GateCheckIn(BaseModel):
    metric: str
    op: str
    threshold: float


class GateIn(BaseModel):
    name: str = "custom"
    description: str = ""
    checks: list[GateCheckIn] = Field(default_factory=list)


class TrainCreate(BaseModel):
    dataset_id: str
    version: int | None = None
    task: str
    framework: str
    config: dict = Field(default_factory=dict)
    gate: GateIn | None = None


class ConvertCreate(BaseModel):
    artifact_id: str
    plugin_id: str
    config: dict = Field(default_factory=dict)


def _ensure_task_matches(dataset: Dataset, task: str) -> None:
    kind = dataset.kind or "image"
    if kind == "text" and dataset.text_kind == "ocr":
        raise HTTPException(status_code=422, detail="图像里的文字不单独训练。请在对应的图像数据集上选择图像任务。")
    try:
        modality = modality_of(task)
    except KeyError as exc:
        raise HTTPException(status_code=422, detail="未知任务类型") from exc
    expected = {"image": "image", "video": "video", "text": "text", "page": "page"}.get(kind, "image")
    if modality != expected:
        raise HTTPException(status_code=422, detail="这个数据集不能训练所选任务")


def train_payload(db: Session, job: TrainJob, *, detail: bool = False) -> dict:
    dataset = db.get(Dataset, job.dataset_id)
    artifact = db.get(Artifact, job.artifact_id) if job.artifact_id else None
    hyperparameters = json.loads(job.config_json or "{}")
    gate = load_json(job.gate_json)
    gate_result = load_json(job.gate_result_json)
    released = bool(artifact and is_released(db, artifact))
    payload = {
        "id": job.id,
        "dataset_id": job.dataset_id,
        "dataset_name": dataset.name if dataset else "",
        "version": job.version,
        "task": job.task,
        "framework": job.framework,
        "config": hyperparameters,
        "hyperparameters": hyperparameters,
        "status": job.status,
        "error": job.error,
        "metrics": json.loads(job.metrics_json or "[]"),
        "artifact_id": job.artifact_id,
        "artifact_size": artifact.size_bytes if artifact else 0,
        "gate": gate or None,
        "gate_status": job.gate_status or ("pending" if gate else ""),
        "gate_result": gate_result or None,
        "exported": released,
        "created_at": job.created_at,
        "started_at": job.started_at,
        "finished_at": job.finished_at,
        "packages": [],
        "releases": [],
    }
    if not detail:
        return payload
    if artifact is not None:
        packages = db.scalars(
            select(ConvertJob).where(ConvertJob.artifact_id == artifact.id).order_by(ConvertJob.created_at.desc())
        ).all()
        payload["packages"] = [
            {
                "id": item.id,
                "plugin_id": item.plugin_id,
                "status": item.status,
                "ready": bool(item.package_path),
                "created_at": item.created_at,
            }
            for item in packages
        ]
    releases = db.scalars(select(ModelRelease).where(ModelRelease.job_id == job.id)).all()
    linked: list[dict] = []
    for item in releases:
        series = db.get(ModelSeries, item.series_id)
        linked.append(
            {
                "series_id": item.series_id,
                "series_name": series.name if series else "",
                "version": item.version,
                "kind": item.kind,
                "active": bool(series and series.active_version == item.version),
            }
        )
    payload["releases"] = linked
    return payload


def artifact_payload(db: Session, artifact: Artifact) -> dict:
    dataset = db.get(Dataset, artifact.dataset_id)
    meta = json.loads(artifact.meta_json or "{}")
    return {
        "id": artifact.id,
        "job_id": artifact.job_id,
        "dataset_id": artifact.dataset_id,
        "dataset_name": dataset.name if dataset else "",
        "version": artifact.version,
        "task": artifact.task,
        "framework": artifact.framework,
        "file_name": artifact.file_name,
        "size_bytes": artifact.size_bytes,
        "created_at": artifact.created_at,
        "classes": meta.get("classes", []),
        "input": meta.get("input", {}),
        "outputs": meta.get("outputs", []),
        "image_size": meta.get("image_size"),
        "meta": meta,
        "released": is_released(db, artifact),
        "released_at": artifact.released_at,
    }


def convert_payload(db: Session, job: ConvertJob) -> dict:
    artifact = db.get(Artifact, job.artifact_id)
    return {
        "id": job.id,
        "artifact_id": job.artifact_id,
        "job_id": artifact.job_id if artifact else "",
        "plugin_id": job.plugin_id,
        "config": json.loads(job.config_json or "{}"),
        "status": job.status,
        "error": job.error,
        "task": artifact.task if artifact else "",
        "framework": artifact.framework if artifact else "",
        "created_at": job.created_at,
        "started_at": job.started_at,
        "finished_at": job.finished_at,
        "ready": bool(job.package_path),
    }


@router.post("/jobs")
def create_job(body: TrainCreate, request: Request, db: Session = Depends(get_db)) -> dict:
    from app.training.registry import get_adapter

    require_writer(request)
    dataset = db.get(Dataset, body.dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="数据集不存在")
    if body.task not in task_ids():
        raise HTTPException(status_code=422, detail="未知任务类型")
    _ensure_task_matches(dataset, body.task)
    try:
        adapter = get_adapter(body.framework)
    except KeyError as exc:
        raise HTTPException(status_code=422, detail="未知训练框架") from exc
    if body.task not in adapter.supported_tasks:
        raise HTTPException(status_code=422, detail="该框架不支持所选任务")
    version = body.version
    if version is None:
        latest = latest_version(db, dataset.id)
        if latest is None:
            raise HTTPException(status_code=422, detail="数据集还没有版本")
        version = latest.version
    elif get_version(db, dataset.id, version) is None:
        raise HTTPException(status_code=404, detail="数据集版本不存在")
    try:
        gate = resolve_gate(db, body.task, body.gate.model_dump() if body.gate else None)
    except GateError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    job = TrainJob(
        dataset_id=dataset.id,
        version=version,
        task=body.task,
        framework=body.framework,
        config_json=json.dumps(body.config, ensure_ascii=False),
        status="queued",
        gate_json=json.dumps(gate, ensure_ascii=False),
        gate_status="pending",
        created_at=now_iso(),
    )
    db.add(job)
    db.flush()
    record_audit(
        db,
        actor_id=request.state.user_id,
        actor_name=request.state.username,
        action="train.start",
        target=job.id,
        detail=f"{body.task} {body.framework}",
    )
    db.commit()
    db.refresh(job)
    return train_payload(db, job)


@router.get("/jobs")
def list_jobs(db: Session = Depends(get_db)) -> list[dict]:
    rows = db.scalars(select(TrainJob).order_by(TrainJob.created_at.desc())).all()
    return [train_payload(db, row) for row in rows]


@router.get("/jobs/{job_id}")
def get_job(job_id: str, db: Session = Depends(get_db)) -> dict:
    job = db.get(TrainJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="训练任务不存在")
    return train_payload(db, job, detail=True)


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str, request: Request, db: Session = Depends(get_db)) -> dict:
    require_writer(request)
    job = db.get(TrainJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="训练任务不存在")
    if job.status in {"succeeded", "failed", "cancelled"}:
        raise HTTPException(status_code=409, detail="任务已经结束")
    job.status = "cancelled"
    job.finished_at = now_iso()
    job.error = "已取消"
    db.commit()
    return train_payload(db, job, detail=True)


@router.get("/jobs/{job_id}/log")
def job_log(job_id: str, db: Session = Depends(get_db)) -> dict:
    job = db.get(TrainJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="训练任务不存在")
    return {"text": read_log_tail(job.log_path)}


@router.get("/artifacts")
def list_artifacts(db: Session = Depends(get_db)) -> list[dict]:
    rows = db.scalars(select(Artifact).order_by(Artifact.created_at.desc())).all()
    return [artifact_payload(db, row) for row in rows]


@router.get("/artifacts/{artifact_id}")
def get_artifact(artifact_id: str, db: Session = Depends(get_db)) -> dict:
    artifact = db.get(Artifact, artifact_id)
    if artifact is None:
        raise HTTPException(status_code=404, detail="产物不存在")
    return artifact_payload(db, artifact)


@router.get("/artifacts/{artifact_id}/download")
def download_artifact(artifact_id: str, db: Session = Depends(get_db)) -> FileResponse:
    artifact = db.get(Artifact, artifact_id)
    if artifact is None:
        raise HTTPException(status_code=404, detail="产物不存在")
    blocked = release_block_reason(db, artifact)
    if blocked:
        raise HTTPException(status_code=409, detail=blocked)
    path = settings.data_dir / artifact.storage_path
    if not path.is_file():
        raise HTTPException(status_code=404, detail="ONNX 文件不存在")
    return FileResponse(path, filename=artifact.file_name, media_type="application/octet-stream")


@router.post("/convert-jobs")
def create_convert(body: ConvertCreate, request: Request, db: Session = Depends(get_db)) -> dict:
    from app.plugins.registry import get_plugin

    require_writer(request)
    artifact = db.get(Artifact, body.artifact_id)
    if artifact is None:
        raise HTTPException(status_code=404, detail="产物不存在")
    try:
        get_plugin(body.plugin_id)
    except KeyError as exc:
        raise HTTPException(status_code=422, detail="未知转换插件") from exc
    blocked = release_block_reason(db, artifact)
    if blocked:
        raise HTTPException(status_code=409, detail=blocked)
    job = ConvertJob(
        artifact_id=artifact.id,
        plugin_id=body.plugin_id,
        config_json=json.dumps(body.config, ensure_ascii=False),
        status="queued",
        created_at=now_iso(),
    )
    db.add(job)
    db.flush()
    record_audit(
        db,
        actor_id=request.state.user_id,
        actor_name=request.state.username,
        action="convert.start",
        target=job.id,
        detail=body.plugin_id,
    )
    db.commit()
    db.refresh(job)
    return convert_payload(db, job)


@router.get("/convert-jobs")
def list_converts(db: Session = Depends(get_db)) -> list[dict]:
    rows = db.scalars(select(ConvertJob).order_by(ConvertJob.created_at.desc())).all()
    return [convert_payload(db, row) for row in rows]


@router.get("/convert-jobs/{job_id}")
def get_convert(job_id: str, db: Session = Depends(get_db)) -> dict:
    job = db.get(ConvertJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="转换任务不存在")
    return convert_payload(db, job)


@router.get("/convert-jobs/{job_id}/log")
def convert_log(job_id: str, db: Session = Depends(get_db)) -> dict:
    job = db.get(ConvertJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="转换任务不存在")
    return {"text": read_log_tail(job.log_path)}


@router.get("/convert-jobs/{job_id}/download")
def download_convert(job_id: str, db: Session = Depends(get_db)) -> FileResponse:
    job = db.get(ConvertJob, job_id)
    if job is None or not job.package_path:
        raise HTTPException(status_code=404, detail="转换包尚未生成")
    path = settings.data_dir / job.package_path
    if not path.is_file():
        raise HTTPException(status_code=404, detail="转换包不存在")
    return FileResponse(path, filename=f"{job.plugin_id}-{job.id[:8]}.zip", media_type="application/zip")
