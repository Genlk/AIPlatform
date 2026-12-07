from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth.deps import require_writer
from app.auth.service import record_audit
from app.config import settings
from app.cvat.service import (
    annotation_status,
    create_annotation_task,
    handle_webhook,
    refresh_task,
    simulate_task,
    sync_task,
    task_payload,
    webhook_authorized,
)
from app.database import get_db
from app.models import AnnotationTask, Dataset
from app.pages.schema import EXAMPLE as PAGE_EXAMPLE
from app.services.modalities import TEXT_EXAMPLE, VIDEO_EXAMPLE
from app.services.storage import get_version, latest_version
from app.labelstudio.service import (
    create_text_annotation_task,
    handle_label_studio_webhook,
    refresh_text_task,
    simulate_text_task,
    sync_text_task,
    webhook_authorized as label_studio_webhook_authorized,
)
from app.text_annotators.registry import get_text_annotator, list_text_annotators

router = APIRouter(prefix="/api", tags=["annotation"])


class AnnotationCreate(BaseModel):
    version: int | None = None
    mode: str = ""


@router.get("/annotation/status")
def status() -> dict:
    return annotation_status()


@router.get("/schemas/video")
def video_schema() -> dict:
    return {
        "description": "视频数据集用一份 JSON 描述文件和视频文件。tracks 是帧级检测或跟踪，segments 是片段级分类。",
        "example": VIDEO_EXAMPLE,
    }


@router.get("/schemas/page")
def page_schema() -> dict:
    return {
        "description": "页面标注在 COCO 的 images、annotations、categories 之外增加 pages 和 expressions。schema 固定为 kmlops.page.v1。",
        "example": PAGE_EXAMPLE,
    }


@router.get("/schemas/text")
def text_schema() -> dict:
    return {
        "description": "纯文本用 JSONL 或 JSON 数组。图像里的文字可以留在图像数据集的 text 字段，也可以单独导入 ocr。",
        "example": TEXT_EXAMPLE,
    }


@router.get("/text-annotators")
def text_annotators() -> list[dict]:
    return [
        {
            "id": item.id,
            "name": item.display_name,
            "description": item.description,
            "implemented": item.implemented,
        }
        for item in list_text_annotators()
    ]


@router.post("/datasets/{dataset_id}/annotation-tasks")
def create_task(
    dataset_id: str,
    body: AnnotationCreate,
    request: Request,
    db: Session = Depends(get_db),
) -> dict:
    require_writer(request)
    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="数据集不存在")
    if dataset.kind == "page":
        raise HTTPException(status_code=422, detail="页面数据集用扩展标注导入，不送到图像或文本标注服务。")
    version_no = body.version
    if version_no is None:
        latest = latest_version(db, dataset.id)
        if latest is None:
            raise HTTPException(status_code=422, detail="数据集还没有版本")
        version_no = latest.version
    record = get_version(db, dataset.id, version_no)
    if record is None:
        raise HTTPException(status_code=404, detail="数据集版本不存在")
    try:
        if dataset.kind == "text":
            task = create_text_annotation_task(
                db,
                dataset,
                record,
                actor_id=request.state.user_id,
                actor_name=request.state.username,
                force_mode=body.mode,
            )
        else:
            task = create_annotation_task(
                db,
                dataset,
                record,
                actor_id=request.state.user_id,
                actor_name=request.state.username,
                force_mode=body.mode,
            )
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except ValueError as exc:
        text = str(exc)
        status_code = 502 if "标注服务" in text or "KMLOPS_CVAT" in text else 422
        raise HTTPException(status_code=status_code, detail=text) from exc
    return task_payload(task)


@router.get("/annotation-tasks")
def list_tasks(dataset_id: str = "", db: Session = Depends(get_db)) -> list[dict]:
    query = select(AnnotationTask).order_by(AnnotationTask.created_at.desc())
    if dataset_id:
        query = query.where(AnnotationTask.dataset_id == dataset_id)
    return [task_payload(row) for row in db.scalars(query).all()]


def _task_or_404(db: Session, task_id: str) -> AnnotationTask:
    task = db.get(AnnotationTask, task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="标注任务不存在")
    return task


@router.post("/annotation-tasks/{task_id}/refresh")
def refresh(task_id: str, request: Request, db: Session = Depends(get_db)) -> dict:
    require_writer(request)
    task = _task_or_404(db, task_id)
    try:
        task = refresh_text_task(db, task) if task.tool == "label_studio" else refresh_task(db, task)
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return task_payload(task)


@router.post("/annotation-tasks/{task_id}/sync")
def sync(task_id: str, request: Request, db: Session = Depends(get_db)) -> dict:
    require_writer(request)
    task = _task_or_404(db, task_id)
    try:
        if task.tool == "label_studio":
            task = sync_text_task(db, task, actor_id=request.state.user_id, actor_name=request.state.username)
        else:
            task = sync_task(db, task, actor_id=request.state.user_id, actor_name=request.state.username)
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return task_payload(task)


@router.post("/annotation-tasks/{task_id}/simulate")
def simulate(task_id: str, request: Request, db: Session = Depends(get_db)) -> dict:
    require_writer(request)
    task = _task_or_404(db, task_id)
    try:
        if task.tool == "label_studio":
            task = simulate_text_task(db, task, actor_id=request.state.user_id, actor_name=request.state.username)
        else:
            task = simulate_task(db, task, actor_id=request.state.user_id, actor_name=request.state.username)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return task_payload(task)


@router.post("/cvat/webhook")
async def webhook(request: Request, db: Session = Depends(get_db)) -> dict:
    raw = await request.body()
    secret = settings.cvat_webhook_secret
    received = request.headers.get("x-signature-256", "")
    if not webhook_authorized(secret, raw, received):
        raise HTTPException(status_code=401, detail="回调签名不匹配")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail="回调正文不是 JSON") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="回调正文不是对象")
    return handle_webhook(db, payload)


@router.post("/label-studio/webhook")
async def label_studio_webhook(request: Request, db: Session = Depends(get_db)) -> dict:
    raw = await request.body()
    received = request.headers.get("x-kmlops-token", "")
    if not label_studio_webhook_authorized(settings.label_studio_webhook_secret, received):
        raise HTTPException(status_code=401, detail="回调密钥不匹配")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail="回调正文不是 JSON") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="回调正文不是对象")
    return handle_label_studio_webhook(db, payload)


class TextHandoff(BaseModel):
    annotator_id: str = "external"
    config: dict = Field(default_factory=dict)


@router.post("/datasets/{dataset_id}/text-annotation")
def text_handoff(dataset_id: str, body: TextHandoff, request: Request, db: Session = Depends(get_db)) -> dict:
    require_writer(request)
    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="数据集不存在")
    if dataset.kind != "text":
        raise HTTPException(status_code=422, detail="只有文本数据集可以交给外部文本标注器")
    try:
        annotator = get_text_annotator(body.annotator_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="没有这个文本标注器") from exc
    if not annotator.implemented:
        latest = latest_version(db, dataset.id)
        if latest is None:
            raise HTTPException(status_code=422, detail="数据集还没有版本")
        record_audit(
            db,
            actor_id=request.state.user_id,
            actor_name=request.state.username,
            action="text.handoff",
            target=dataset.id,
            detail="未接入",
        )
        db.commit()
        raise HTTPException(
            status_code=501,
            detail="外部文本标注器尚未接入。请导入已标注的 JSONL，或在 backend/app/text_annotators/ 实现适配器并登记到 registry.py。",
        )
    latest = latest_version(db, dataset.id)
    if latest is None:
        raise HTTPException(status_code=422, detail="数据集还没有版本")
    try:
        task = create_text_annotation_task(
            db,
            dataset,
            latest,
            actor_id=request.state.user_id,
            actor_name=request.state.username,
            annotator_id=annotator.id,
            force_mode=str(body.config.get("mode") or ""),
        )
    except ValueError as exc:
        text = str(exc)
        status_code = 502 if "标注服务" in text or "KMLOPS_LABEL_STUDIO" in text else 422
        raise HTTPException(status_code=status_code, detail=text) from exc
    return {"annotator_id": annotator.id, "result": task_payload(task)}
