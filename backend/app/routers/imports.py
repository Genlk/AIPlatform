from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from sqlalchemy.orm import Session

from app.auth.deps import require_writer
from app.auth.service import record_audit
from app.config import settings
from app.database import get_db
from app.routers.datasets import _fail, dataset_payload
from app.pages.io import import_page_folder
from app.services.modalities import import_text_file, import_video_folder
from app.services.storage import ImportFailure, extract_archive

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


@router.post("/import-video")
async def import_video(
    request: Request,
    name: str = Form(""),
    description: str = Form(""),
    note: str = Form("导入视频"),
    dataset_id: str = Form(""),
    archive: UploadFile | None = File(None),
    annotation: UploadFile | None = File(None),
    videos: list[UploadFile] | None = File(None),
    db: Session = Depends(get_db),
) -> dict:
    require_writer(request)
    work = settings.data_dir / "tmp" / uuid.uuid4().hex
    work.mkdir(parents=True, exist_ok=True)
    try:
        source = await _stage(work, archive, annotation, videos, "videos", "请上传 ZIP，或同时上传视频标注 JSON 与视频文件")
        try:
            dataset = import_video_folder(
                db,
                source,
                name=name,
                description=description,
                note=note or "导入视频",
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
            detail="video",
        )
        db.commit()
        return dataset_payload(db, dataset)
    finally:
        shutil.rmtree(work, ignore_errors=True)


@router.post("/import-page")
async def import_page(
    request: Request,
    name: str = Form(""),
    description: str = Form(""),
    note: str = Form("导入页面"),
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
        source = await _stage(work, archive, annotation, images, "images", "请上传 ZIP，或同时上传页面标注 JSON 与图片")
        try:
            dataset = import_page_folder(
                db,
                source,
                name=name,
                description=description,
                note=note or "导入页面",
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
            detail="page",
        )
        db.commit()
        return dataset_payload(db, dataset)
    finally:
        shutil.rmtree(work, ignore_errors=True)


@router.post("/import-text")
async def import_text(
    request: Request,
    name: str = Form(""),
    description: str = Form(""),
    note: str = Form("导入文本"),
    dataset_id: str = Form(""),
    text_kind: str = Form("document"),
    documents: UploadFile | None = File(None),
    db: Session = Depends(get_db),
) -> dict:
    require_writer(request)
    if documents is None or not documents.filename:
        raise HTTPException(status_code=422, detail=["请上传 JSON 或 JSONL 文件"])
    payload = (await documents.read()).decode("utf-8-sig")
    try:
        dataset = import_text_file(
            db,
            payload,
            name=name,
            description=description,
            note=note or "导入文本",
            text_kind=text_kind,
            dataset_id=dataset_id or None,
        )
    except ImportFailure as exc:
        _fail(exc)
        raise
    except UnicodeError as exc:
        raise HTTPException(status_code=422, detail=["文本文件需要使用 UTF-8"]) from exc
    record_audit(
        db,
        actor_id=request.state.user_id,
        actor_name=request.state.username,
        action="dataset.import",
        target=dataset.id,
        detail=text_kind,
    )
    db.commit()
    return dataset_payload(db, dataset)


async def _stage(
    work: Path,
    archive: UploadFile | None,
    annotation: UploadFile | None,
    media: list[UploadFile] | None,
    media_dir: str,
    empty_message: str,
) -> Path:
    if archive is not None and archive.filename:
        archive_path = work / "upload.zip"
        archive_path.write_bytes(await archive.read())
        try:
            extract_archive(archive_path, work / "unpacked")
        except ImportFailure as exc:
            _fail(exc)
        return work / "unpacked"
    if annotation is not None and annotation.filename:
        source = work / "plain"
        source.mkdir(parents=True, exist_ok=True)
        (source / Path(annotation.filename).name).write_bytes(await annotation.read())
        for item in media or []:
            if not item.filename:
                continue
            target = source / media_dir / Path(item.filename).name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(await item.read())
        return source
    raise HTTPException(status_code=422, detail=[empty_message])
