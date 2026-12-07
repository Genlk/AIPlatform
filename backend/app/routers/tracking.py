"""实验记录、默认可配置门禁、评估和 ONNX 导出。"""

from __future__ import annotations

import json

from typing import Annotated

from fastapi import APIRouter, Body, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth.deps import require_writer
from app.auth.service import record_audit
from app.database import get_db
from app.gates import GateError, apply_gate, parse_gate
from app.models import Artifact, GateProfile, TrainJob, now_iso
from app.routers.jobs import GateCheckIn, train_payload
from app.tasks.catalog import task_ids

router = APIRouter(prefix="/api", tags=["tracking"])


class GateUpdate(BaseModel):
    task: str = ""
    name: str = "demo"
    description: str = ""
    checks: list[GateCheckIn] = Field(default_factory=list)


class EvaluateBody(BaseModel):
    gate: GateUpdate | None = None


def gate_catalog(db: Session) -> dict:
    rows = {row.task: row for row in db.scalars(select(GateProfile)).all()}
    tasks: dict[str, dict] = {}
    for task in task_ids():
        row = rows.get(task)
        if row is None:
            continue
        tasks[task] = {
            "name": row.name,
            "task": task,
            "description": row.description,
            "checks": json.loads(row.checks_json or "[]"),
            "updated_at": row.updated_at,
        }
    return {"tasks": tasks}


@router.get("/gates")
def list_gates(db: Session = Depends(get_db)) -> dict:
    return gate_catalog(db)


@router.put("/gates/default")
def update_default_gate(body: GateUpdate, request: Request, db: Session = Depends(get_db)) -> dict:
    require_writer(request)
    if body.task not in task_ids():
        raise HTTPException(status_code=422, detail="未知任务类型")
    try:
        parsed = parse_gate(body.model_dump(), body.task)
    except GateError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    row = db.scalar(select(GateProfile).where(GateProfile.task == body.task))
    if row is None:
        row = GateProfile(task=body.task)
        db.add(row)
    row.name = parsed["name"]
    row.description = parsed["description"]
    row.checks_json = json.dumps(parsed["checks"], ensure_ascii=False)
    row.updated_at = now_iso()
    record_audit(
        db,
        actor_id=request.state.user_id,
        actor_name=request.state.username,
        action="gate.update",
        target=body.task,
        detail=row.checks_json[:500],
    )
    db.commit()
    return gate_catalog(db)


@router.get("/experiments")
def list_experiments(db: Session = Depends(get_db)) -> list[dict]:
    rows = db.scalars(select(TrainJob).order_by(TrainJob.created_at.desc())).all()
    return [train_payload(db, row) for row in rows]


@router.get("/experiments/{job_id}")
def get_experiment(job_id: str, db: Session = Depends(get_db)) -> dict:
    job = db.get(TrainJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="实验记录不存在")
    return train_payload(db, job, detail=True)


@router.post("/jobs/{job_id}/evaluate")
def evaluate_job(
    job_id: str,
    request: Request,
    body: Annotated[EvaluateBody | None, Body()] = None,
    db: Session = Depends(get_db),
) -> dict:
    require_writer(request)
    job = db.get(TrainJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="训练任务不存在")
    if job.status != "succeeded":
        raise HTTPException(status_code=409, detail="训练尚未成功，不能评估")
    if body is not None and body.gate is not None:
        if body.gate.task and body.gate.task != job.task:
            raise HTTPException(status_code=422, detail="门禁任务类型与这次训练不一致")
        try:
            parsed = parse_gate(body.gate.model_dump(), job.task)
        except GateError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        job.gate_json = json.dumps(parsed, ensure_ascii=False)
    result = apply_gate(job)
    if not result["passed"] and job.artifact_id:
        artifact = db.get(Artifact, job.artifact_id)
        if artifact is not None and artifact.released:
            artifact.released = 0
            artifact.released_at = ""
    record_audit(
        db,
        actor_id=request.state.user_id,
        actor_name=request.state.username,
        action="gate.evaluate",
        target=job.id,
        detail="通过" if result["passed"] else "未通过",
    )
    db.commit()
    db.refresh(job)
    return train_payload(db, job, detail=True)


@router.post("/jobs/{job_id}/export")
def export_job(job_id: str, request: Request, db: Session = Depends(get_db)) -> dict:
    require_writer(request)
    job = db.get(TrainJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="训练任务不存在")
    if job.status != "succeeded" or not job.artifact_id:
        raise HTTPException(status_code=409, detail="训练尚未成功，不能导出")
    if job.gate_status != "passed":
        if job.gate_status in {"", "pending"}:
            raise HTTPException(status_code=409, detail="还没有通过评估门禁，不能导出")
        from app.gates import failure_message

        detail = failure_message(json.loads(job.gate_result_json or "{}"))
        raise HTTPException(status_code=409, detail=detail or "评估门禁未通过，不能导出")
    artifact = db.get(Artifact, job.artifact_id)
    if artifact is None:
        raise HTTPException(status_code=404, detail="产物不存在")
    if not artifact.released:
        artifact.released = 1
        artifact.released_at = now_iso()
        record_audit(
            db,
            actor_id=request.state.user_id,
            actor_name=request.state.username,
            action="model.export",
            target=job.id,
            detail=artifact.id,
        )
        db.commit()
        db.refresh(job)
    return train_payload(db, job, detail=True)
