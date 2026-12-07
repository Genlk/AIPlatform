from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth.deps import require_admin, require_writer
from app.auth.service import record_audit
from app.coco.project import TASK_IDS, project_task
from app.pages.schema import PAGE_TASK_IDS, project_page
from app.config import settings
from app.database import get_db
from app.models import Dataset, DatasetVersion
from app.services.storage import (
    ImportFailure,
    delete_dataset,
    extract_archive,
    get_version,
    import_page_sample,
    import_sample,
    import_text_sample,
    import_upload,
    import_video_sample,
    latest_version,
    read_coco,
    version_dir,
)

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


def _fail(exc: ImportFailure) -> None:
    raise HTTPException(status_code=422, detail=exc.errors) from exc


def _dataset_or_404(db: Session, dataset_id: str) -> Dataset:
    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="数据集不存在")
    return dataset


def _version_or_404(db: Session, dataset_id: str, version: int) -> DatasetVersion:
    record = get_version(db, dataset_id, version)
    if record is None:
        raise HTTPException(status_code=404, detail="数据集版本不存在")
    return record


def dataset_payload(db: Session, dataset: Dataset) -> dict:
    latest = latest_version(db, dataset.id)
    versions = db.scalars(
        select(DatasetVersion).where(DatasetVersion.dataset_id == dataset.id).order_by(DatasetVersion.version)
    ).all()
    return {
        "id": dataset.id,
        "name": dataset.name,
        "description": dataset.description,
        "kind": dataset.kind or "image",
        "text_kind": dataset.text_kind or "",
        "created_at": dataset.created_at,
        "latest_version": latest.version if latest else None,
        "image_count": latest.image_count if latest else 0,
        "annotation_count": latest.annotation_count if latest else 0,
        "category_count": latest.category_count if latest else 0,
        "version_count": len(versions),
    }


@router.get("")
def list_datasets(db: Session = Depends(get_db)) -> list[dict]:
    rows = db.scalars(select(Dataset).order_by(Dataset.created_at.desc())).all()
    return [dataset_payload(db, row) for row in rows]


@router.post("/sample")
def load_sample(request: Request, db: Session = Depends(get_db)) -> dict:
    require_writer(request)
    try:
        dataset = import_sample(db)
    except ImportFailure as exc:
        _fail(exc)
        raise
    record_audit(
        db,
        actor_id=request.state.user_id,
        actor_name=request.state.username,
        action="dataset.import",
        target=dataset.id,
        detail="sample",
    )
    db.commit()
    return dataset_payload(db, dataset)


@router.post("/sample-video")
def load_video_sample(request: Request, db: Session = Depends(get_db)) -> dict:
    require_writer(request)
    try:
        dataset = import_video_sample(db)
    except ImportFailure as exc:
        _fail(exc)
        raise
    record_audit(
        db,
        actor_id=request.state.user_id,
        actor_name=request.state.username,
        action="dataset.import",
        target=dataset.id,
        detail="sample-video",
    )
    db.commit()
    return dataset_payload(db, dataset)


@router.post("/sample-text")
def load_text_sample(request: Request, db: Session = Depends(get_db)) -> dict:
    require_writer(request)
    try:
        dataset = import_text_sample(db)
    except ImportFailure as exc:
        _fail(exc)
        raise
    record_audit(
        db,
        actor_id=request.state.user_id,
        actor_name=request.state.username,
        action="dataset.import",
        target=dataset.id,
        detail="sample-text",
    )
    db.commit()
    return dataset_payload(db, dataset)


@router.post("/sample-page")
def load_page_sample(request: Request, db: Session = Depends(get_db)) -> dict:
    require_writer(request)
    try:
        dataset = import_page_sample(db)
    except ImportFailure as exc:
        _fail(exc)
        raise
    record_audit(
        db,
        actor_id=request.state.user_id,
        actor_name=request.state.username,
        action="dataset.import",
        target=dataset.id,
        detail="sample-page",
    )
    db.commit()
    return dataset_payload(db, dataset)


@router.post("/import")
async def import_dataset(
    request: Request,
    name: str = Form(""),
    description: str = Form(""),
    note: str = Form("手动导入"),
    dataset_id: str = Form(""),
    archive: UploadFile | None = File(None),
    annotation: UploadFile | None = File(None),
    images: list[UploadFile] | None = File(None),
    db: Session = Depends(get_db),
) -> dict:
    require_writer(request)
    work = settings.data_dir / "tmp" / uuid.uuid4().hex
    work.mkdir(parents=True, exist_ok=True)
    try:
        if archive is not None and archive.filename:
            archive_path = work / "upload.zip"
            await _dump(archive, archive_path)
            try:
                extract_archive(archive_path, work / "unpacked")
            except ImportFailure as exc:
                _fail(exc)
            source = work / "unpacked"
        elif annotation is not None and annotation.filename:
            source = work / "plain"
            source.mkdir(parents=True, exist_ok=True)
            await _dump(annotation, source / Path(annotation.filename).name)
            for image in images or []:
                if not image.filename:
                    continue
                await _dump(image, source / "images" / Path(image.filename).name)
        else:
            raise HTTPException(status_code=422, detail=["请上传 ZIP，或同时上传 COCO JSON 与图片"])
        try:
            dataset = import_upload(
                db,
                source,
                name=name,
                description=description,
                note=note or "手动导入",
                dataset_id=dataset_id or None,
            )
        except ImportFailure as exc:
            _fail(exc)
            raise
        record_audit(
            db,
            actor_id=request.state.user_id,
            actor_name=request.state.username,
            action="dataset.import",
            target=dataset.id,
            detail="image",
        )
        db.commit()
        return dataset_payload(db, dataset)
    finally:
        shutil.rmtree(work, ignore_errors=True)


@router.get("/{dataset_id}")
def get_dataset(dataset_id: str, db: Session = Depends(get_db)) -> dict:
    dataset = _dataset_or_404(db, dataset_id)
    payload = dataset_payload(db, dataset)
    versions = db.scalars(
        select(DatasetVersion).where(DatasetVersion.dataset_id == dataset.id).order_by(DatasetVersion.version)
    ).all()
    payload["versions"] = [
        {
            "version": item.version,
            "note": item.note,
            "created_at": item.created_at,
            "image_count": item.image_count,
            "annotation_count": item.annotation_count,
            "category_count": item.category_count,
        }
        for item in versions
    ]
    return payload


@router.delete("/{dataset_id}")
def remove_dataset(dataset_id: str, request: Request, db: Session = Depends(get_db)) -> dict:
    require_admin(request)
    dataset = _dataset_or_404(db, dataset_id)
    try:
        delete_dataset(db, dataset)
    except ImportFailure as exc:
        _fail(exc)
    return {"deleted": dataset_id}


@router.get("/{dataset_id}/versions/{version}")
def get_dataset_version(dataset_id: str, version: int, db: Session = Depends(get_db)) -> dict:
    dataset = _dataset_or_404(db, dataset_id)
    record = _version_or_404(db, dataset_id, version)
    if dataset.kind == "video":
        return _video_version(dataset_id, record)
    if dataset.kind == "text":
        return _text_version(dataset_id, record)
    if dataset.kind == "page":
        return _page_version(dataset_id, record)
    coco = read_coco(record)
    counts: dict[int, int] = {}
    for ann in coco["annotations"]:
        counts[ann["image_id"]] = counts.get(ann["image_id"], 0) + 1
    images = []
    for image in coco["images"]:
        images.append(
            {
                "id": image["id"],
                "file_name": image["file_name"],
                "width": image["width"],
                "height": image["height"],
                "annotation_count": counts.get(image["id"], 0),
                "url": f"/api/datasets/{dataset_id}/versions/{version}/files/{image['file_name']}",
            }
        )
    return {
        "dataset_id": dataset_id,
        "kind": "image",
        "version": record.version,
        "note": record.note,
        "created_at": record.created_at,
        "image_count": record.image_count,
        "annotation_count": record.annotation_count,
        "category_count": record.category_count,
        "categories": coco["categories"],
        "images": images,
        "videos": [],
        "documents": [],
        "tracks": [],
        "segments": [],
    }


@router.get("/{dataset_id}/versions/{version}/images/{image_id}")
def get_image_annotations(dataset_id: str, version: int, image_id: int, db: Session = Depends(get_db)) -> dict:
    record = _version_or_404(db, dataset_id, version)
    coco = read_coco(record)
    image = next((item for item in coco["images"] if item["id"] == image_id), None)
    if image is None:
        raise HTTPException(status_code=404, detail="图片不存在")
    annotations = [ann for ann in coco["annotations"] if ann["image_id"] == image_id]
    return {"image": image, "annotations": annotations, "categories": coco["categories"]}


@router.get("/{dataset_id}/versions/{version}/coco")
def download_coco(dataset_id: str, version: int, db: Session = Depends(get_db)) -> FileResponse:
    record = _version_or_404(db, dataset_id, version)
    path = version_dir(record) / "annotations.json"
    return FileResponse(path, filename=f"coco-v{version}.json", media_type="application/json")


@router.get("/{dataset_id}/versions/{version}/projection")
def project_version(dataset_id: str, version: int, task: str, db: Session = Depends(get_db)) -> dict:
    dataset = _dataset_or_404(db, dataset_id)
    record = _version_or_404(db, dataset_id, version)
    if dataset.kind == "page":
        if task not in PAGE_TASK_IDS:
            raise HTTPException(status_code=422, detail="页面数据集只能投影页面任务")
        return project_page(read_coco(record), task)
    if task in PAGE_TASK_IDS:
        raise HTTPException(status_code=422, detail="页面任务只对页面数据集做投影")
    if task not in TASK_IDS:
        raise HTTPException(status_code=422, detail="未知任务类型")
    if dataset.kind != "image":
        raise HTTPException(status_code=422, detail="这一阶段只对图像数据集做任务投影")
    projected = project_task(read_coco(record), task)
    return projected


@router.get("/{dataset_id}/versions/{version}/files/{file_path:path}")
def get_file(dataset_id: str, version: int, file_path: str, db: Session = Depends(get_db)) -> FileResponse:
    record = _version_or_404(db, dataset_id, version)
    root = version_dir(record).resolve()
    target = (root / file_path).resolve()
    if target != root and root not in target.parents:
        raise HTTPException(status_code=404, detail="文件不存在")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="文件不存在")
    return FileResponse(target)


def _video_version(dataset_id: str, record: DatasetVersion) -> dict:
    document = json.loads((version_dir(record) / "annotations.json").read_text(encoding="utf-8"))
    videos = []
    for video in document.get("videos") or []:
        item = dict(video)
        item["url"] = f"/api/datasets/{dataset_id}/versions/{record.version}/files/{video.get('file_name', '')}"
        videos.append(item)
    return {
        "dataset_id": dataset_id,
        "kind": "video",
        "version": record.version,
        "note": record.note,
        "created_at": record.created_at,
        "image_count": record.image_count,
        "annotation_count": record.annotation_count,
        "category_count": record.category_count,
        "categories": document.get("categories") or [],
        "images": [],
        "videos": videos,
        "tracks": (document.get("tracks") or [])[:200],
        "segments": (document.get("segments") or [])[:200],
        "documents": [],
    }


def _page_version(dataset_id: str, record: DatasetVersion) -> dict:
    document = json.loads((version_dir(record) / "annotations.json").read_text(encoding="utf-8"))
    images = []
    for image in document.get("images") or []:
        images.append(
            {
                "id": image.get("id"),
                "file_name": image.get("file_name"),
                "width": image.get("width"),
                "height": image.get("height"),
                "url": f"/api/datasets/{dataset_id}/versions/{record.version}/files/{image.get('file_name', '')}",
            }
        )
    return {
        "dataset_id": dataset_id,
        "kind": "page",
        "version": record.version,
        "note": record.note,
        "created_at": record.created_at,
        "image_count": record.image_count,
        "annotation_count": record.annotation_count,
        "category_count": record.category_count,
        "categories": document.get("categories") or [],
        "images": images,
        "annotations": (document.get("annotations") or [])[:300],
        "pages": document.get("pages") or [],
        "expressions": document.get("expressions") or [],
        "videos": [],
        "documents": [],
        "tracks": [],
        "segments": [],
    }


def _text_version(dataset_id: str, record: DatasetVersion) -> dict:
    document = json.loads((version_dir(record) / "annotations.json").read_text(encoding="utf-8"))
    documents = document.get("documents") or []
    return {
        "dataset_id": dataset_id,
        "kind": "text",
        "text_kind": document.get("text_kind") or "",
        "version": record.version,
        "note": record.note,
        "created_at": record.created_at,
        "image_count": record.image_count,
        "annotation_count": record.annotation_count,
        "category_count": record.category_count,
        "categories": [],
        "images": [],
        "videos": [],
        "tracks": [],
        "segments": [],
        "documents": documents[:50],
        "document_count": len(documents),
    }


async def _dump(upload: UploadFile, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as handle:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
    await upload.close()
