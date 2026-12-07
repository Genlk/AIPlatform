"""导出、转换和登记之前的发布检查。

训练成功后 ONNX 先留在产物里，但没有通过门禁并执行导出之前，不能下载、转换或登记。
门禁功能出现之前的成功训练没有 gate_json，仍按原来的方式下载。
"""

from __future__ import annotations

import json

from sqlalchemy.orm import Session

from app.gates import failure_message
from app.models import Artifact, TrainJob


def load_json(raw: str | None) -> dict:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def is_legacy_run(job: TrainJob | None) -> bool:
    return bool(job and job.status == "succeeded" and not (job.gate_json or "").strip())


def is_released(db: Session, artifact: Artifact) -> bool:
    if artifact.released:
        return True
    job = db.get(TrainJob, artifact.job_id) if artifact.job_id else None
    return is_legacy_run(job)


def release_block_reason(db: Session, artifact: Artifact | None) -> str | None:
    """返回阻止下载、转换或登记的原因。没有阻碍时返回 None。"""
    if artifact is None:
        return "产物不存在"
    if is_released(db, artifact):
        return None
    job = db.get(TrainJob, artifact.job_id) if artifact.job_id else None
    if job is None or job.status != "succeeded":
        return "训练尚未成功，不能导出或登记。"
    if job.gate_status != "passed":
        if job.gate_status in {"", "pending"}:
            return "还没有通过评估门禁，不能导出。"
        detail = failure_message(load_json(job.gate_result_json))
        return detail or "评估门禁未通过，不能导出。"
    return "评估已通过。请先导出 ONNX，之后才能下载、转换或登记。"
