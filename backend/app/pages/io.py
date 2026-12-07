"""把页面标注目录收成一个数据集版本。"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.models import Dataset
from app.pages.schema import SCHEMA_ID, validate_page
from app.services.storage import ImportFailure, _dataset_for, _find_image, save_document_version


def import_page_folder(
    db: Session,
    folder: Path,
    name: str,
    description: str,
    note: str,
    dataset_id: str | None = None,
) -> Dataset:
    document = copy.deepcopy(_read_page(folder))
    errors = validate_page(document)
    if errors:
        raise ImportFailure(errors)
    files: dict[str, Path] = {}
    missing: list[str] = []
    used: set[str] = set()
    for image in document["images"]:
        found = _find_image(folder, str(image["file_name"]))
        if found is None:
            missing.append(str(image["file_name"]))
            continue
        base = found.name
        if base in used:
            base = f"{image['id']}_{base}"
        used.add(base)
        stored = f"images/{base}"
        image["file_name"] = stored
        files[stored] = found
    if missing:
        raise ImportFailure([f"以下图片不在导入目录中：{'、'.join(missing[:8])}"])
    dataset = _dataset_for(db, dataset_id, name, description, kind="page")
    pages = document.get("pages") or []
    expressions = document.get("expressions") or []
    annotations = document.get("annotations") or []
    save_document_version(
        db,
        dataset,
        files,
        document,
        note,
        primary_count=len(document["images"]),
        annotation_count=len(annotations) + len(pages) + len(expressions),
        category_count=len(document.get("categories") or []),
        summary={
            "images": len(document["images"]),
            "annotations": len(annotations),
            "pages": len(pages),
            "expressions": len(expressions),
            "schema": SCHEMA_ID,
        },
    )
    db.refresh(dataset)
    return dataset


def _read_page(folder: Path) -> dict[str, Any]:
    preferred = folder / "annotations.json"
    candidates = [preferred] if preferred.is_file() else []
    candidates.extend(path for path in sorted(folder.rglob("*.json")) if path.is_file() and path not in candidates)
    first_errors: list[str] | None = None
    for path in candidates:
        try:
            document = json.loads(path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError:
            continue
        if not isinstance(document, dict) or document.get("schema") != SCHEMA_ID:
            continue
        errors = validate_page(document)
        if errors:
            first_errors = errors
            continue
        return document
    if first_errors:
        raise ImportFailure(first_errors)
    raise ImportFailure([f"目录中没有可用的 {SCHEMA_ID} 标注"])
