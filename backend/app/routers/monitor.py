"""轻量监控。直接读训练记录、门禁结果和审计里的登记事件，不另起观测系统。"""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import AuditLog, ModelRelease, ModelSeries, TrainJob

router = APIRouter(prefix="/api", tags=["monitor"])

_EVENT_ACTIONS = (
    "train.start",
    "gate.evaluate",
    "model.export",
    "model.register",
    "model.rollback",
    "convert.start",
)


@router.get("/monitor")
def monitor(db: Session = Depends(get_db)) -> dict:
    training = {
        status: db.scalar(select(func.count()).select_from(TrainJob).where(TrainJob.status == status)) or 0
        for status in ("queued", "running", "succeeded", "failed", "cancelled")
    }
    gates = {
        status: db.scalar(select(func.count()).select_from(TrainJob).where(TrainJob.gate_status == status)) or 0
        for status in ("passed", "failed", "pending")
    }
    events = db.scalars(
        select(AuditLog).where(AuditLog.action.in_(_EVENT_ACTIONS)).order_by(AuditLog.created_at.desc()).limit(40)
    ).all()
    return {
        "training": training,
        "gates": gates,
        "registry": {
            "series": db.scalar(select(func.count()).select_from(ModelSeries)) or 0,
            "releases": db.scalar(select(func.count()).select_from(ModelRelease)) or 0,
        },
        "events": [
            {
                "id": row.id,
                "action": row.action,
                "actor_name": row.actor_name,
                "target": row.target,
                "detail": row.detail,
                "created_at": row.created_at,
            }
            for row in events
        ],
    }
