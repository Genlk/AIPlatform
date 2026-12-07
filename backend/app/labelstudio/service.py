"""文本标注任务：创建、回调、拉回并冻结到同一套数据集版本。"""

from __future__ import annotations

import hmac
import json
from typing import Any

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth.service import record_audit
from app.config import settings
from app.labelstudio.client import LabelStudioError
from app.labelstudio.convert import merge_documents
from app.models import AnnotationTask, Dataset, DatasetVersion, now_iso
from app.services.storage import get_version, save_document_version, version_dir
from app.text_annotators.registry import get_text_annotator


def label_studio_reachable() -> bool:
    if settings.label_studio_mode != "live" or not settings.label_studio_url:
        return False
    try:
        response = httpx.get(f"{settings.label_studio_url}/health", timeout=2.0)
    except httpx.HTTPError:
        return False
    return response.status_code < 500


def label_studio_status() -> dict[str, Any]:
    return {
        "mode": settings.label_studio_mode,
        "reachable": label_studio_reachable(),
        "ui_url": settings.label_studio_ui_url,
        "webhook_configured": bool(settings.label_studio_webhook_secret and settings.public_api_url),
    }


def webhook_authorized(secret: str, received: str) -> bool:
    if not secret or not received:
        return False
    return hmac.compare_digest(secret, received.strip())


def create_text_annotation_task(
    db: Session,
    dataset: Dataset,
    version: DatasetVersion,
    *,
    actor_id: str,
    actor_name: str,
    annotator_id: str = "label_studio",
    force_mode: str = "",
) -> AnnotationTask:
    if dataset.kind != "text":
        raise ValueError("只有文本数据集可以交给文本标注器")
    if dataset.text_kind == "ocr":
        raise ValueError("图像里的文字请在图像数据集上用 CVAT 标注，不要送到文本标注器。")
    try:
        annotator = get_text_annotator(annotator_id)
    except KeyError as exc:
        raise ValueError("没有这个文本标注器") from exc
    if not annotator.implemented:
        raise NotImplementedError(
            "外部文本标注器尚未接入。请导入已标注的 JSONL，或使用 label_studio。"
        )
    mode = force_mode or settings.label_studio_mode
    if mode not in {"live", "simulate"}:
        raise ValueError("未知的标注模式")
    task = AnnotationTask(
        dataset_id=dataset.id,
        version=version.version,
        mode=mode,
        tool="label_studio",
        status="created",
        created_by=actor_id,
        created_at=now_iso(),
        updated_at=now_iso(),
    )
    db.add(task)
    db.flush()
    record_audit(
        db,
        actor_id=actor_id,
        actor_name=actor_name,
        action="annotation.create",
        target=task.id,
        detail=f"{dataset.name} v{version.version} label_studio {mode}",
    )
    if mode == "simulate":
        task.status = "annotation"
        task.webhook_note = "演练模式：不会打开文本标注界面，只是把当前文档冻结成新版本，用来检查回写。"
        db.commit()
        db.refresh(task)
        return task
    document = json.loads((version_dir(version) / "annotations.json").read_text(encoding="utf-8"))
    documents = list(document.get("documents") or [])
    config = _live_config(dataset, task)
    try:
        created = annotator.create_task(documents, config)
    except (LabelStudioError, NotImplementedError, OSError, ValueError) as exc:
        task.status = "failed"
        task.error = str(exc)
        db.commit()
        raise ValueError(str(exc)) from exc
    task.external_id = str(created.get("external_id") or "")
    task.cvat_project_id = task.external_id
    task.cvat_url = str(created.get("url") or "")
    task.status = "annotation"
    if created.get("webhook_error"):
        task.webhook_note = "回调没有注册成功。标注完成后用「手动导出并冻结」。"
    elif not config.get("webhook_url"):
        task.webhook_note = "自动回调还没配齐。标注完成后用「手动导出并冻结」。"
    else:
        task.webhook_note = "每篇文档都有标注后会拉回并冻结。回调没到时可以手动导出。"
    db.commit()
    db.refresh(task)
    return task


def refresh_text_task(db: Session, task: AnnotationTask) -> AnnotationTask:
    if task.mode != "live" or not task.external_id:
        return task
    from app.labelstudio.client import HttpLabelStudioClient

    client = HttpLabelStudioClient(
        settings.label_studio_url,
        settings.label_studio_username,
        settings.label_studio_password,
        settings.label_studio_token,
    )
    try:
        project = client.get_project(int(task.external_id))
    except (LabelStudioError, ValueError) as exc:
        raise ValueError(str(exc)) from exc
    finally:
        client.close()
    total = int(project.get("task_number") or 0)
    done = int(project.get("num_tasks_with_annotations") or 0)
    if total and done >= total and task.status not in {"frozen", "failed"}:
        task.status = "completed"
    elif task.status not in {"frozen", "failed"}:
        task.status = "annotation"
    task.updated_at = now_iso()
    db.commit()
    db.refresh(task)
    return task


def sync_text_task(db: Session, task: AnnotationTask, *, actor_id: str, actor_name: str) -> AnnotationTask:
    if task.mode == "simulate":
        return _freeze_copy(db, task, actor_id=actor_id, actor_name=actor_name, note="演练冻结：未连接文本标注服务，沿用当前版本的标注")
    return _freeze_live(db, task, actor_id=actor_id, actor_name=actor_name)


def simulate_text_task(db: Session, task: AnnotationTask, *, actor_id: str, actor_name: str) -> AnnotationTask:
    if task.mode == "live" and label_studio_reachable():
        raise ValueError("文本标注服务已连接。请在标注工具里完成，再手动同步。")
    task.mode = "simulate"
    return _freeze_copy(db, task, actor_id=actor_id, actor_name=actor_name, note="演练冻结：未连接文本标注服务，沿用当前版本的标注")


def handle_label_studio_webhook(db: Session, payload: dict[str, Any]) -> dict[str, Any]:
    action = str(payload.get("action") or "")
    project = payload.get("project")
    project_id = project.get("id") if isinstance(project, dict) else project
    if project_id is None:
        return {"ignored": True, "action": action}
    task = db.scalar(
        select(AnnotationTask).where(
            AnnotationTask.tool == "label_studio",
            AnnotationTask.external_id == str(project_id),
        )
    )
    if task is None:
        return {"ignored": True, "reason": "unknown task"}
    task.updated_at = now_iso()
    if action not in {"ANNOTATION_CREATED", "ANNOTATION_UPDATED", "ANNOTATIONS_CREATED"}:
        if task.status not in {"frozen", "failed"}:
            task.status = "annotation"
        db.commit()
        return {"updated": task.id, "status": task.status}
    if task.status == "frozen" and task.result_version:
        db.commit()
        return {"frozen": True, "version": task.result_version, "idempotent": True}
    try:
        ready = _ready_to_freeze(db, task)
    except ValueError as exc:
        return {"error": str(exc), "id": task.id}
    if not ready:
        if task.status not in {"frozen", "failed"}:
            task.status = "annotation"
        db.commit()
        return {"updated": task.id, "status": task.status}
    try:
        _freeze_live(db, task, actor_id=task.created_by, actor_name="webhook")
    except ValueError as exc:
        return {"error": str(exc), "id": task.id}
    return {"frozen": True, "version": task.result_version, "id": task.id}


def _live_config(dataset: Dataset, task: AnnotationTask) -> dict[str, Any]:
    webhook = ""
    if settings.public_api_url and settings.label_studio_webhook_secret:
        webhook = f"{settings.public_api_url}/api/label-studio/webhook"
    return {
        "title": f"{dataset.name} v{task.version}",
        "webhook_url": webhook,
        "webhook_secret": settings.label_studio_webhook_secret,
    }


def _ready_to_freeze(db: Session, task: AnnotationTask) -> bool:
    source = get_version(db, task.dataset_id, task.version)
    if source is None:
        raise ValueError("数据集版本不存在")
    source_doc = json.loads((version_dir(source) / "annotations.json").read_text(encoding="utf-8"))
    source_ids = {str(item.get("id")) for item in source_doc.get("documents") or []}
    if not source_ids:
        return False
    annotator = get_text_annotator("label_studio")
    try:
        pulled = annotator.pull(task.external_id, {})
    except (LabelStudioError, NotImplementedError, OSError, ValueError) as exc:
        raise ValueError(str(exc)) from exc
    pulled_ids = {str(item.get("id")) for item in pulled}
    return source_ids <= pulled_ids


def _freeze_live(db: Session, task: AnnotationTask, *, actor_id: str, actor_name: str) -> AnnotationTask:
    dataset = db.get(Dataset, task.dataset_id)
    source = get_version(db, task.dataset_id, task.version)
    if dataset is None or source is None:
        raise ValueError("数据集版本不存在")
    annotator = get_text_annotator("label_studio")
    try:
        pulled = annotator.pull(task.external_id, {})
    except (LabelStudioError, NotImplementedError, OSError, ValueError) as exc:
        task.status = "failed"
        task.error = str(exc)
        db.commit()
        raise ValueError(str(exc)) from exc
    source_doc = json.loads((version_dir(source) / "annotations.json").read_text(encoding="utf-8"))
    merged = merge_documents(list(source_doc.get("documents") or []), pulled)
    record = _store_text(db, dataset, source_doc, merged, "由文本标注服务回写并冻结")
    _mark_frozen(db, task, record, actor_id, actor_name, "label_studio")
    return task


def _freeze_copy(db: Session, task: AnnotationTask, *, actor_id: str, actor_name: str, note: str) -> AnnotationTask:
    if task.status == "frozen" and task.result_version:
        return task
    dataset = db.get(Dataset, task.dataset_id)
    source = get_version(db, task.dataset_id, task.version)
    if dataset is None or source is None:
        raise ValueError("数据集版本不存在")
    source_doc = json.loads((version_dir(source) / "annotations.json").read_text(encoding="utf-8"))
    record = _store_text(db, dataset, source_doc, list(source_doc.get("documents") or []), note)
    _mark_frozen(db, task, record, actor_id, actor_name, "simulate")
    return task


def _store_text(db: Session, dataset: Dataset, source_doc: dict[str, Any], documents: list[dict[str, Any]], note: str) -> DatasetVersion:
    labels = sorted({label for item in documents for label in _labels_of(item)})
    labeled = sum(1 for item in documents if item.get("labels") or item.get("spans"))
    document = {"text_kind": source_doc.get("text_kind") or dataset.text_kind or "document", "documents": documents}
    return save_document_version(
        db,
        dataset,
        {},
        document,
        note,
        primary_count=len(documents),
        annotation_count=labeled,
        category_count=len(labels),
        summary={"documents": len(documents), "labeled": labeled, "text_kind": document["text_kind"]},
    )


def _mark_frozen(db: Session, task: AnnotationTask, record: DatasetVersion, actor_id: str, actor_name: str, detail: str) -> None:
    task.status = "frozen"
    task.result_version = record.version
    task.error = ""
    task.updated_at = now_iso()
    record_audit(
        db,
        actor_id=actor_id,
        actor_name=actor_name,
        action="dataset.freeze",
        target=task.dataset_id,
        detail=f"v{record.version} {detail}",
    )
    db.commit()
    db.refresh(task)


def _labels_of(item: dict[str, Any]) -> list[str]:
    labels = [str(label) for label in item.get("labels") or []]
    labels.extend(str(span.get("label")) for span in item.get("spans") or [] if isinstance(span, dict))
    return [label for label in labels if label]
