from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth.service import record_audit
from app.config import settings
from app.cvat.client import (
    COCO_FORMAT,
    DATUMARO_FORMAT,
    KEYPOINTS_FORMAT,
    XML_FORMAT,
    CvatError,
    HttpCvatClient,
    labels_from_categories,
)
from app.cvat.convert import ExportError, load_named_json, load_xml, merge_exports, merge_video, pick_coco, pick_datumaro
from app.models import AnnotationTask, Dataset, DatasetVersion, now_iso
from app.services.storage import (
    ImportFailure,
    get_version,
    media_index,
    read_coco,
    save_coco_version,
    save_document_version,
    version_dir,
)


def webhook_signature(secret: str, body: bytes) -> str:
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return "sha256=" + digest


def webhook_authorized(secret: str, body: bytes, received: str) -> bool:
    if not secret or not received:
        return False
    expected = webhook_signature(secret, body)
    return hmac.compare_digest(expected, received.strip())


def cvat_reachable() -> bool:
    if settings.cvat_mode != "live" or not settings.cvat_url:
        return False
    try:
        response = httpx.get(f"{settings.cvat_url}/api/server/about", timeout=2.0)
    except httpx.HTTPError:
        return False
    return response.status_code < 500


def annotation_status() -> dict[str, Any]:
    from app.labelstudio.service import label_studio_status

    return {
        "mode": settings.cvat_mode,
        "reachable": cvat_reachable(),
        "ui_url": settings.cvat_ui_url,
        "webhook_configured": bool(settings.cvat_webhook_secret and settings.public_api_url),
        "identity_provider": "local",
        "label_studio": label_studio_status(),
    }


def task_payload(task: AnnotationTask) -> dict[str, Any]:
    return {
        "id": task.id,
        "dataset_id": task.dataset_id,
        "version": task.version,
        "status": task.status,
        "mode": task.mode,
        "tool": task.tool or "cvat",
        "external_id": task.external_id,
        "cvat_project_id": task.cvat_project_id,
        "cvat_task_id": task.cvat_task_id,
        "cvat_url": task.cvat_url,
        "error": task.error,
        "webhook_note": task.webhook_note,
        "result_version": task.result_version or None,
        "created_at": task.created_at,
        "updated_at": task.updated_at,
    }


def create_annotation_task(
    db: Session,
    dataset: Dataset,
    version: DatasetVersion,
    *,
    actor_id: str,
    actor_name: str,
    force_mode: str = "",
) -> AnnotationTask:
    if dataset.kind not in {"image", "video"}:
        raise ValueError("文本数据集不送到图像标注服务。请导入 JSONL，或接入外部文本标注器。")
    mode = force_mode or settings.cvat_mode
    if mode not in {"live", "simulate"}:
        raise ValueError("未知的标注模式")
    task = AnnotationTask(
        dataset_id=dataset.id,
        version=version.version,
        mode=mode,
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
        detail=f"{dataset.name} v{version.version} {mode}",
    )
    if mode == "simulate":
        task.status = "annotation"
        task.webhook_note = "演练模式：不会打开绘图界面，只是把当前标注冻结成新版本，用来检查回写。"
    else:
        try:
            _push_to_cvat(task, dataset, version)
        except (CvatError, ImportFailure, OSError) as exc:
            task.status = "failed"
            task.error = str(exc)
            db.commit()
            raise ValueError(str(exc)) from exc
    db.commit()
    db.refresh(task)
    return task


def refresh_task(db: Session, task: AnnotationTask) -> AnnotationTask:
    if task.mode != "live" or not task.cvat_task_id:
        return task
    client = _open_client()
    try:
        remote = client.get_task(int(task.cvat_task_id))
    except CvatError as exc:
        raise ValueError(str(exc)) from exc
    finally:
        client.close()
    status = str(remote.get("status") or "")
    if status == "completed" and task.status not in {"frozen", "failed"}:
        task.status = "completed"
    elif status in {"annotation", "validation"} and task.status not in {"frozen", "failed"}:
        task.status = "annotation"
    task.updated_at = now_iso()
    db.commit()
    db.refresh(task)
    return task


def sync_task(db: Session, task: AnnotationTask, *, actor_id: str, actor_name: str) -> AnnotationTask:
    if task.mode == "simulate":
        return _freeze_copy(db, task, actor_id=actor_id, actor_name=actor_name, note="演练冻结：未连接标注服务，沿用当前版本的标注")
    return _freeze_live(db, task, actor_id=actor_id, actor_name=actor_name, force=True)


def simulate_task(db: Session, task: AnnotationTask, *, actor_id: str, actor_name: str) -> AnnotationTask:
    if task.mode == "live" and cvat_reachable():
        raise ValueError("标注服务已连接。请在标注工具里完成，再手动同步。")
    task.mode = "simulate"
    return _freeze_copy(db, task, actor_id=actor_id, actor_name=actor_name, note="演练冻结：未连接标注服务，沿用当前版本的标注")


def handle_webhook(db: Session, payload: dict[str, Any]) -> dict[str, Any]:
    event = str(payload.get("event") or "")
    task_id, completed = _event_task(payload, event)
    if task_id is None:
        return {"ignored": True, "event": event}
    task = db.scalar(select(AnnotationTask).where(AnnotationTask.cvat_task_id == str(task_id)))
    if task is None:
        return {"ignored": True, "reason": "unknown task"}
    task.updated_at = now_iso()
    if not completed:
        if task.status not in {"frozen", "failed"}:
            task.status = "annotation"
        db.commit()
        return {"updated": task.id, "status": task.status}
    if task.status == "frozen" and task.result_version:
        db.commit()
        return {"frozen": True, "version": task.result_version, "idempotent": True}
    try:
        _freeze_live(db, task, actor_id=task.created_by, actor_name="webhook", force=False)
    except ValueError as exc:
        return {"error": str(exc), "id": task.id}
    return {"frozen": True, "version": task.result_version, "id": task.id}


def _push_to_cvat(task: AnnotationTask, dataset: Dataset, version: DatasetVersion) -> None:
    document = json.loads((version_dir(version) / "annotations.json").read_text(encoding="utf-8"))
    if dataset.kind == "image":
        categories = document.get("categories") or []
        paths = _existing_files(version, [str(image.get("file_name", "")) for image in document.get("images") or []])
    else:
        categories = document.get("categories") or []
        paths = _existing_files(version, [str(video.get("file_name", "")) for video in document.get("videos") or []])
    if not paths:
        raise CvatError("这个版本没有可上传的文件")
    client = _open_client()
    try:
        project_id = client.create_project(f"{dataset.name} v{version.version}", labels_from_categories(categories))
        remote_id = client.create_task(dataset.name, project_id)
        client.upload_media(remote_id, paths)
        task.cvat_project_id = str(project_id)
        task.cvat_task_id = str(remote_id)
        task.cvat_url = f"{settings.cvat_ui_url}/tasks/{remote_id}"
        task.status = "annotation"
        task.webhook_note = _register_webhook(client, project_id)
    finally:
        client.close()


def _register_webhook(client: HttpCvatClient, project_id: int) -> str:
    secret = settings.cvat_webhook_secret
    public = settings.public_api_url
    if not secret:
        return "未配置 KMLOPS_CVAT_WEBHOOK_SECRET，已跳过自动回调。完成后请在平台里手动同步。"
    if not public:
        return "未配置 KMLOPS_PUBLIC_API_URL，标注服务访问不到本平台。完成后请手动同步。"
    try:
        client.create_webhook(project_id, f"{public}/api/cvat/webhook", secret)
    except CvatError as exc:
        return f"自动回调没有登记成功：{exc}。完成后请手动同步。"
    return "已向标注项目登记完成回调。"


def _freeze_copy(db: Session, task: AnnotationTask, *, actor_id: str, actor_name: str, note: str) -> AnnotationTask:
    dataset = db.get(Dataset, task.dataset_id)
    source = get_version(db, task.dataset_id, task.version) if dataset else None
    if dataset is None or source is None:
        raise ValueError("数据集版本不存在")
    try:
        if dataset.kind == "image":
            doc = read_coco(source)
            names = [str(image["file_name"]) for image in doc["images"]]
            record = save_coco_version(db, dataset, doc, note, media_index(source, names))
        else:
            record = _copy_video(db, dataset, source, note)
    except (ImportFailure, OSError, json.JSONDecodeError) as exc:
        task.status = "failed"
        task.error = str(exc)
        task.updated_at = now_iso()
        db.commit()
        raise ValueError(str(exc)) from exc
    _mark_frozen(db, task, record, actor_id, actor_name, note)
    return task


def _freeze_live(db: Session, task: AnnotationTask, *, actor_id: str, actor_name: str, force: bool) -> AnnotationTask:
    if not force and task.status == "frozen" and task.result_version:
        return task
    dataset = db.get(Dataset, task.dataset_id)
    source = get_version(db, task.dataset_id, task.version) if dataset else None
    if dataset is None or source is None or not task.cvat_task_id:
        raise ValueError("标注任务缺少数据集或远端编号")
    client = _open_client()
    try:
        if dataset.kind == "image":
            record = _freeze_image_export(db, client, dataset, source, int(task.cvat_task_id))
        else:
            record = _freeze_video_export(db, client, dataset, source, int(task.cvat_task_id))
    except (CvatError, ExportError, ImportFailure, OSError, json.JSONDecodeError, ValueError) as exc:
        task.status = "failed"
        task.error = str(exc)
        task.updated_at = now_iso()
        db.commit()
        raise ValueError(str(exc)) from exc
    finally:
        client.close()
    _mark_frozen(db, task, record, actor_id, actor_name, "由标注服务回写并冻结")
    return task


def _freeze_image_export(
    db: Session,
    client: HttpCvatClient,
    dataset: Dataset,
    source: DatasetVersion,
    remote_id: int,
) -> DatasetVersion:
    coco_docs = load_named_json(client.export_dataset(remote_id, COCO_FORMAT))
    instances, keypoints = pick_coco(coco_docs)
    datumaro = None
    xml = None
    try:
        keypoint_docs = load_named_json(client.export_dataset(remote_id, KEYPOINTS_FORMAT))
        _instances, extra_keypoints = pick_coco(keypoint_docs)
        keypoints = extra_keypoints or keypoints
    except CvatError:
        pass
    try:
        datumaro = pick_datumaro(load_named_json(client.export_dataset(remote_id, DATUMARO_FORMAT)))
    except CvatError:
        datumaro = None
    has_polyline = False
    if datumaro:
        has_polyline = any(
            isinstance(shape, dict) and shape.get("type") == "polyline"
            for item in datumaro.get("items") or []
            if isinstance(item, dict)
            for shape in item.get("annotations") or []
        )
    if not has_polyline:
        try:
            xml = load_xml(client.export_dataset(remote_id, XML_FORMAT))
        except CvatError:
            xml = None
    merged = merge_exports(coco=instances, keypoints=keypoints, datumaro=datumaro, xml=xml)
    original = read_coco(source)
    sources = media_index(source, [str(image["file_name"]) for image in original["images"]])
    return save_coco_version(db, dataset, merged, "由标注服务回写并冻结", sources)


def _freeze_video_export(
    db: Session,
    client: HttpCvatClient,
    dataset: Dataset,
    source: DatasetVersion,
    remote_id: int,
) -> DatasetVersion:
    source_doc = json.loads((version_dir(source) / "annotations.json").read_text(encoding="utf-8"))
    datumaro = None
    xml = None
    try:
        datumaro = pick_datumaro(load_named_json(client.export_dataset(remote_id, DATUMARO_FORMAT)))
    except CvatError:
        datumaro = None
    try:
        xml = load_xml(client.export_dataset(remote_id, XML_FORMAT))
    except CvatError:
        xml = None
    merged = merge_video(source_doc, datumaro, xml)
    return _store_video(db, dataset, source, merged, "由标注服务回写并冻结")


def _copy_video(db: Session, dataset: Dataset, source: DatasetVersion, note: str) -> DatasetVersion:
    document = json.loads((version_dir(source) / "annotations.json").read_text(encoding="utf-8"))
    return _store_video(db, dataset, source, document, note)


def _store_video(
    db: Session,
    dataset: Dataset,
    source: DatasetVersion,
    document: dict[str, Any],
    note: str,
) -> DatasetVersion:
    files: dict[str, Path] = {}
    for video in document.get("videos") or []:
        base = Path(str(video.get("file_name", ""))).name
        index = media_index(source, [str(video.get("file_name", ""))])
        path = index.get(base)
        if path is None:
            raise ImportFailure([f"找不到视频 {base}"])
        video["file_name"] = f"videos/{path.name}"
        files[f"videos/{path.name}"] = path
    tracks = document.get("tracks") or []
    segments = document.get("segments") or []
    categories = document.get("categories") or []
    return save_document_version(
        db,
        dataset,
        files,
        document,
        note,
        primary_count=len(document.get("videos") or []),
        annotation_count=len(tracks) + len(segments),
        category_count=len(categories),
        summary={"videos": len(document.get("videos") or []), "tracks": len(tracks), "segments": len(segments)},
    )


def _mark_frozen(
    db: Session,
    task: AnnotationTask,
    record: DatasetVersion,
    actor_id: str,
    actor_name: str,
    detail: str,
) -> None:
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


def _existing_files(version: DatasetVersion, names: list[str]) -> list[Path]:
    index = media_index(version, names)
    ordered = []
    seen: set[str] = set()
    for name in names:
        base = Path(name).name
        path = index.get(base)
        if path is not None and base not in seen:
            ordered.append(path)
            seen.add(base)
    return ordered


def _open_client() -> HttpCvatClient:
    if not settings.cvat_url:
        raise CvatError("未配置 KMLOPS_CVAT_URL")
    return HttpCvatClient(settings.cvat_url, settings.cvat_username, settings.cvat_password)


def _event_task(payload: dict[str, Any], event: str) -> tuple[int | None, bool]:
    if event == "update:job":
        job = payload.get("job") if isinstance(payload.get("job"), dict) else {}
        task_id = job.get("task_id")
        state = str(job.get("state") or job.get("status") or "")
        return _as_int(task_id), state == "completed"
    if event == "update:task":
        task = payload.get("task") if isinstance(payload.get("task"), dict) else {}
        return _as_int(task.get("id")), str(task.get("status") or "") == "completed"
    return None, False


def _as_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None
