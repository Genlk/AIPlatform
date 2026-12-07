"""模型注册与回滚。版本指向已导出的 ONNX 或芯片转换包。"""

from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.auth.deps import require_writer
from app.auth.service import record_audit
from app.config import settings
from app.database import get_db
from app.models import Artifact, ConvertJob, ModelRelease, ModelSeries, TrainJob, now_iso
from app.services.publish import release_block_reason

router = APIRouter(prefix="/api", tags=["registry"])


class RegisterBody(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    job_id: str
    kind: str
    convert_job_id: str = ""
    note: str = ""
    description: str = ""


class RollbackBody(BaseModel):
    version: int = Field(ge=1)


def _series_payload(db: Session, series: ModelSeries, *, detail: bool) -> dict:
    releases = db.scalars(
        select(ModelRelease).where(ModelRelease.series_id == series.id).order_by(ModelRelease.version.desc())
    ).all()
    active = next((item for item in releases if item.version == series.active_version), None)
    payload = {
        "id": series.id,
        "name": series.name,
        "task": series.task,
        "description": series.description,
        "active_version": series.active_version,
        "version_count": len(releases),
        "created_at": series.created_at,
        "active": _release_brief(active, active_version=series.active_version) if active else None,
    }
    if detail:
        payload["versions"] = [_release_brief(item, active_version=series.active_version) for item in releases]
    return payload


def _release_brief(item: ModelRelease | None, *, active_version: int | None = None) -> dict | None:
    if item is None:
        return None
    active = item.version == active_version if active_version is not None else False
    return {
        "id": item.id,
        "version": item.version,
        "kind": item.kind,
        "job_id": item.job_id,
        "artifact_id": item.artifact_id,
        "convert_job_id": item.convert_job_id,
        "file_name": item.file_name,
        "size_bytes": item.size_bytes,
        "note": item.note,
        "created_at": item.created_at,
        "active": active,
    }


@router.get("/registry")
def list_registry(db: Session = Depends(get_db)) -> list[dict]:
    rows = db.scalars(select(ModelSeries).order_by(ModelSeries.created_at.desc())).all()
    return [_series_payload(db, row, detail=False) for row in rows]


@router.get("/registry/{series_id}")
def get_series(series_id: str, db: Session = Depends(get_db)) -> dict:
    series = db.get(ModelSeries, series_id)
    if series is None:
        raise HTTPException(status_code=404, detail="模型不存在")
    return _series_payload(db, series, detail=True)


@router.post("/registry")
def register_model(body: RegisterBody, request: Request, db: Session = Depends(get_db)) -> dict:
    require_writer(request)
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=422, detail="模型名称不能为空")
    kind = body.kind.strip()
    if kind not in {"onnx", "package"}:
        raise HTTPException(status_code=422, detail="只能登记 onnx 或 package")
    job = db.get(TrainJob, body.job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="训练任务不存在")
    if job.status != "succeeded" or not job.artifact_id:
        raise HTTPException(status_code=409, detail="训练尚未成功，不能登记")
    artifact = db.get(Artifact, job.artifact_id)
    blocked = release_block_reason(db, artifact)
    if blocked:
        raise HTTPException(status_code=409, detail=blocked)
    assert artifact is not None
    convert_id = body.convert_job_id.strip()
    if kind == "onnx":
        if convert_id:
            raise HTTPException(status_code=422, detail="登记 ONNX 时不要附带转换任务")
        source = settings.data_dir / artifact.storage_path
        file_name = artifact.file_name or "model.onnx"
    else:
        if not convert_id:
            raise HTTPException(status_code=422, detail="登记转换包时需要转换任务")
        convert = db.get(ConvertJob, convert_id)
        if convert is None or convert.artifact_id != artifact.id:
            raise HTTPException(status_code=404, detail="转换任务不存在")
        if convert.status != "succeeded" or not convert.package_path:
            raise HTTPException(status_code=409, detail="转换包尚未生成")
        source = settings.data_dir / convert.package_path
        file_name = f"{convert.plugin_id}-{convert.id[:8]}.zip"
    if not source.is_file():
        raise HTTPException(status_code=404, detail="要登记的文件不存在")

    series = db.scalar(select(ModelSeries).where(ModelSeries.name == name))
    if series is None:
        series = ModelSeries(
            name=name,
            task=job.task,
            description=body.description.strip()[:1000],
            active_version=0,
            created_at=now_iso(),
        )
        db.add(series)
        db.flush()
    elif series.task != job.task:
        raise HTTPException(status_code=409, detail="同名模型的任务类型不一致")

    previous = db.scalars(select(ModelRelease).where(ModelRelease.series_id == series.id)).all()
    for item in previous:
        if item.kind == kind and item.artifact_id == artifact.id and (item.convert_job_id or "") == convert_id:
            raise HTTPException(status_code=409, detail="这个产物已经登记过")
    version = max((item.version for item in previous), default=0) + 1
    relative = _snapshot(source, series.id, version, file_name)
    release = ModelRelease(
        series_id=series.id,
        version=version,
        job_id=job.id,
        artifact_id=artifact.id,
        convert_job_id=convert_id,
        kind=kind,
        file_name=file_name,
        storage_path=relative,
        size_bytes=(settings.data_dir / relative).stat().st_size,
        note=body.note.strip()[:500],
        created_at=now_iso(),
    )
    series.active_version = version
    db.add(release)
    record_audit(
        db,
        actor_id=request.state.user_id,
        actor_name=request.state.username,
        action="model.register",
        target=series.id,
        detail=f"{name} v{version} {kind}",
    )
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail="版本号冲突，请重试") from exc
    db.refresh(series)
    return _series_payload(db, series, detail=True)


@router.post("/registry/{series_id}/rollback")
def rollback(series_id: str, body: RollbackBody, request: Request, db: Session = Depends(get_db)) -> dict:
    require_writer(request)
    series = db.get(ModelSeries, series_id)
    if series is None:
        raise HTTPException(status_code=404, detail="模型不存在")
    release = db.scalar(
        select(ModelRelease).where(ModelRelease.series_id == series.id, ModelRelease.version == body.version)
    )
    if release is None:
        raise HTTPException(status_code=404, detail="版本不存在")
    if body.version == series.active_version:
        raise HTTPException(status_code=409, detail="已经是当前版本")
    if body.version > series.active_version:
        raise HTTPException(status_code=409, detail="只能回退到更早的版本")
    previous = series.active_version
    series.active_version = body.version
    record_audit(
        db,
        actor_id=request.state.user_id,
        actor_name=request.state.username,
        action="model.rollback",
        target=series.id,
        detail=f"v{previous} -> v{body.version}",
    )
    db.commit()
    db.refresh(series)
    return _series_payload(db, series, detail=True)


@router.get("/registry/{series_id}/versions/{version}/download")
def download_release(series_id: str, version: int, db: Session = Depends(get_db)) -> FileResponse:
    series = db.get(ModelSeries, series_id)
    if series is None:
        raise HTTPException(status_code=404, detail="模型不存在")
    release = db.scalar(
        select(ModelRelease).where(ModelRelease.series_id == series.id, ModelRelease.version == version)
    )
    if release is None or not release.storage_path:
        raise HTTPException(status_code=404, detail="版本不存在")
    path = settings.data_dir / release.storage_path
    if not path.is_file():
        raise HTTPException(status_code=404, detail="登记文件不存在")
    media = "application/zip" if release.kind == "package" else "application/octet-stream"
    return FileResponse(path, filename=release.file_name, media_type=media)


def _snapshot(source: Path, series_id: str, version: int, file_name: str) -> str:
    relative = Path("registry") / series_id / f"v{version}" / file_name
    target = settings.data_dir / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return relative.as_posix()
