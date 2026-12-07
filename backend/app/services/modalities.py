from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.models import Dataset
from app.services.storage import ImportFailure, _dataset_for, _find_image, save_document_version

VIDEO_EXAMPLE = {
    "videos": [
        {
            "id": 1,
            "file_name": "clip.mp4",
            "fps": 30,
            "frame_count": 90,
            "width": 320,
            "height": 240,
            "duration_sec": 3,
        }
    ],
    "categories": [{"id": 1, "name": "person"}],
    "tracks": [
        {
            "id": 1,
            "video_id": 1,
            "category_id": 1,
            "frames": [{"frame": 0, "bbox": [10, 20, 40, 80]}],
        }
    ],
    "segments": [
        {"id": 1, "video_id": 1, "category_id": 1, "start_sec": 0, "end_sec": 1.5, "label": "walk"},
    ],
}

TEXT_EXAMPLE = {
    "document": {"id": "doc-1", "text": "今天的示例句子。", "labels": ["note"], "spans": [{"start": 0, "end": 2, "label": "time"}]},
    "ocr": {"id": "line-1", "text": "示例文字", "image": "img_01.png", "bbox": [10, 20, 80, 24], "labels": ["text"]},
}


def import_video_folder(
    db: Session,
    folder: Path,
    name: str,
    description: str,
    note: str,
    dataset_id: str | None = None,
) -> Dataset:
    doc = _load_video(folder)
    errors = validate_video(doc)
    if errors:
        raise ImportFailure(errors)
    resolved, missing = _resolve_videos(folder, doc)
    if missing:
        raise ImportFailure([f"以下视频不在导入目录中：{'、'.join(missing[:8])}"])
    dataset = _dataset_for(db, dataset_id, name, description, kind="video")
    files: dict[str, Path] = {}
    for video, source in resolved:
        stored = f"videos/{source.name}"
        video["file_name"] = stored
        files[stored] = source
    frames_root = _frames_root(folder)
    if frames_root is not None:
        for path in sorted(frames_root.rglob("*")):
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                relative = Path("frames") / path.relative_to(frames_root)
                files[relative.as_posix()] = path
    categories = doc.get("categories") or []
    tracks = doc.get("tracks") or []
    segments = doc.get("segments") or []
    save_document_version(
        db,
        dataset,
        files,
        doc,
        note,
        primary_count=len(doc["videos"]),
        annotation_count=len(tracks) + len(segments),
        category_count=len(categories),
        summary={"videos": len(doc["videos"]), "tracks": len(tracks), "segments": len(segments)},
    )
    db.refresh(dataset)
    return dataset


def import_text_file(
    db: Session,
    payload: str,
    name: str,
    description: str,
    note: str,
    text_kind: str,
    dataset_id: str | None = None,
) -> Dataset:
    if text_kind not in {"document", "ocr"}:
        raise ImportFailure(["text_kind 只能是 document 或 ocr"])
    documents, errors = parse_text_payload(payload, text_kind)
    if errors:
        raise ImportFailure(errors)
    dataset = _dataset_for(db, dataset_id, name, description, kind="text", text_kind=text_kind)
    labeled = sum(1 for item in documents if item.get("labels") or item.get("spans") or (text_kind == "ocr" and item.get("bbox")))
    labels = sorted({label for item in documents for label in _labels_of(item)})
    document = {"text_kind": text_kind, "documents": documents}
    save_document_version(
        db,
        dataset,
        {},
        document,
        note,
        primary_count=len(documents),
        annotation_count=labeled,
        category_count=len(labels),
        summary={"documents": len(documents), "labeled": labeled, "text_kind": text_kind},
    )
    db.refresh(dataset)
    return dataset


def validate_video(doc: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(doc, dict):
        return ["视频标注必须是 JSON 对象"]
    videos = doc.get("videos")
    if not isinstance(videos, list) or not videos:
        errors.append("需要非空的 videos 数组")
        videos = []
    video_ids: set[int] = set()
    for index, video in enumerate(videos):
        prefix = f"videos[{index}]"
        if not isinstance(video, dict):
            errors.append(f"{prefix} 必须是对象")
            continue
        video_id = video.get("id")
        if not isinstance(video_id, int) or isinstance(video_id, bool):
            errors.append(f"{prefix}.id 必须是整数")
        elif video_id in video_ids:
            errors.append(f"{prefix}.id 重复")
        else:
            video_ids.add(video_id)
        if not isinstance(video.get("file_name"), str) or not str(video.get("file_name")).strip():
            errors.append(f"{prefix}.file_name 必须是非空字符串")
    categories = doc.get("categories", [])
    if categories is None:
        categories = []
    if not isinstance(categories, list):
        errors.append("categories 必须是数组")
        categories = []
    category_ids = _id_set(categories, "categories", errors)
    tracks = doc.get("tracks", [])
    segments = doc.get("segments", [])
    if tracks is None:
        tracks = []
    if segments is None:
        segments = []
    if not isinstance(tracks, list):
        errors.append("tracks 必须是数组")
        tracks = []
    if not isinstance(segments, list):
        errors.append("segments 必须是数组")
        segments = []
    for index, track in enumerate(tracks):
        prefix = f"tracks[{index}]"
        if not isinstance(track, dict):
            errors.append(f"{prefix} 必须是对象")
            continue
        if track.get("video_id") not in video_ids:
            errors.append(f"{prefix}.video_id 不在 videos 中")
        if category_ids and track.get("category_id") not in category_ids:
            errors.append(f"{prefix}.category_id 不在 categories 中")
        frames = track.get("frames")
        if not isinstance(frames, list) or not frames:
            errors.append(f"{prefix}.frames 必须是非空数组")
            continue
        for frame_index, frame in enumerate(frames):
            if not isinstance(frame, dict) or not isinstance(frame.get("frame"), int) or isinstance(frame.get("frame"), bool):
                errors.append(f"{prefix}.frames[{frame_index}].frame 必须是整数")
                continue
            if "bbox" in frame and not _bbox(frame.get("bbox")):
                errors.append(f"{prefix}.frames[{frame_index}].bbox 必须是长度为 4 的数值数组")
            if "polyline" in frame and not _polyline(frame.get("polyline")):
                errors.append(f"{prefix}.frames[{frame_index}].polyline 必须是至少两个点的扁平坐标")
    for index, segment in enumerate(segments):
        prefix = f"segments[{index}]"
        if not isinstance(segment, dict):
            errors.append(f"{prefix} 必须是对象")
            continue
        if segment.get("video_id") not in video_ids:
            errors.append(f"{prefix}.video_id 不在 videos 中")
        if category_ids and segment.get("category_id") not in category_ids:
            errors.append(f"{prefix}.category_id 不在 categories 中")
        start, end = segment.get("start_sec"), segment.get("end_sec")
        if not _number(start) or not _number(end) or float(end) < float(start):
            errors.append(f"{prefix} 的 start_sec 和 end_sec 必须是数值，且结束不早于开始")
    return errors


def parse_text_payload(payload: str, text_kind: str) -> tuple[list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    documents: list[dict[str, Any]] = []
    stripped = payload.strip()
    if not stripped:
        return [], ["文件是空的"]
    if stripped.startswith("["):
        try:
            rows = json.loads(stripped)
        except json.JSONDecodeError:
            return [], ["JSON 无法解析"]
        if not isinstance(rows, list):
            return [], ["JSON 必须是数组或 JSONL"]
        raw_rows = rows
    else:
        raw_rows = []
        for line_no, line in enumerate(payload.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                raw_rows.append(json.loads(line))
            except json.JSONDecodeError:
                errors.append(f"第 {line_no} 行不是 JSON")
    seen: set[str] = set()
    for index, row in enumerate(raw_rows):
        prefix = f"文档[{index}]"
        if not isinstance(row, dict):
            errors.append(f"{prefix} 必须是对象")
            continue
        if "text" not in row or not isinstance(row.get("text"), str):
            errors.append(f"{prefix}.text 必须是字符串")
            continue
        doc_id = row.get("id", index + 1)
        if not isinstance(doc_id, (str, int)) or isinstance(doc_id, bool):
            errors.append(f"{prefix}.id 必须是字符串或整数")
            continue
        key = str(doc_id)
        if key in seen:
            errors.append(f"{prefix}.id 重复：{key}")
            continue
        seen.add(key)
        item: dict[str, Any] = {"id": doc_id, "text": row["text"]}
        labels = row.get("labels", [])
        if labels is None:
            labels = []
        if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels):
            errors.append(f"{prefix}.labels 必须是字符串数组")
            continue
        item["labels"] = labels
        spans = row.get("spans", [])
        if spans is None:
            spans = []
        if not isinstance(spans, list):
            errors.append(f"{prefix}.spans 必须是数组")
            continue
        clean_spans = []
        for span_index, span in enumerate(spans):
            if not isinstance(span, dict):
                errors.append(f"{prefix}.spans[{span_index}] 必须是对象")
                continue
            start, end = span.get("start"), span.get("end")
            if not isinstance(start, int) or not isinstance(end, int) or isinstance(start, bool) or isinstance(end, bool):
                errors.append(f"{prefix}.spans[{span_index}] 的 start 和 end 必须是整数")
                continue
            if start < 0 or end < start or end > len(item["text"]):
                errors.append(f"{prefix}.spans[{span_index}] 超出文本范围")
                continue
            if not isinstance(span.get("label"), str) or not span.get("label"):
                errors.append(f"{prefix}.spans[{span_index}].label 必须是非空字符串")
                continue
            clean_spans.append({"start": start, "end": end, "label": span["label"]})
        item["spans"] = clean_spans
        if text_kind == "ocr":
            if "image" in row and not isinstance(row.get("image"), str):
                errors.append(f"{prefix}.image 必须是字符串")
                continue
            if "image" in row:
                item["image"] = row["image"]
            if "bbox" in row:
                if not _bbox(row.get("bbox")):
                    errors.append(f"{prefix}.bbox 必须是长度为 4 的数值数组")
                    continue
                item["bbox"] = row["bbox"]
        documents.append(item)
    if not documents and not errors:
        errors.append("没有读到任何文档")
    return documents, errors


def _frames_root(folder: Path) -> Path | None:
    direct = folder / "frames"
    if direct.is_dir():
        return direct
    found = [path for path in folder.rglob("frames") if path.is_dir()]
    return found[0] if found else None


def _load_video(folder: Path) -> dict[str, Any]:
    candidates = sorted(path for path in folder.rglob("*.json") if path.is_file())
    first_errors: list[str] | None = None
    for path in candidates:
        try:
            doc = json.loads(path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError:
            continue
        if not isinstance(doc, dict) or "videos" not in doc:
            continue
        errors = validate_video(doc)
        if errors:
            if first_errors is None:
                first_errors = errors
            continue
        return doc
    if first_errors:
        raise ImportFailure(first_errors)
    raise ImportFailure(["目录中没有包含 videos 的视频标注 JSON"])


def _resolve_videos(folder: Path, doc: dict[str, Any]) -> tuple[list[tuple[dict[str, Any], Path]], list[str]]:
    resolved = []
    missing = []
    for video in doc["videos"]:
        found = _find_image(folder, str(video["file_name"]))
        if found is None:
            missing.append(str(video["file_name"]))
        else:
            resolved.append((video, found))
    return resolved, missing


def _id_set(rows: list[Any], name: str, errors: list[str]) -> set[int]:
    found: set[int] = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("id"), int) or isinstance(row.get("id"), bool):
            errors.append(f"{name}[{index}].id 必须是整数")
            continue
        if not isinstance(row.get("name"), str) or not row.get("name"):
            errors.append(f"{name}[{index}].name 必须是非空字符串")
        found.add(row["id"])
    return found


def _labels_of(item: dict[str, Any]) -> list[str]:
    labels = list(item.get("labels") or [])
    labels.extend(span["label"] for span in item.get("spans") or [])
    return labels


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _bbox(value: Any) -> bool:
    return isinstance(value, list) and len(value) == 4 and all(_number(item) and float(item) >= 0 for item in value[2:]) and all(_number(item) for item in value)


def _polyline(value: Any) -> bool:
    return isinstance(value, list) and len(value) >= 4 and len(value) % 2 == 0 and all(_number(item) for item in value)
