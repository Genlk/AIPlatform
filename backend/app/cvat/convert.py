"""把 CVAT 的官方导出收成平台自己的标注文件。

COCO 1.0 负责框、多边形和掩码。关键点来自 COCO Keypoints。
官方 COCO 不含折线，折线从 Datumaro 1.0 或 CVAT XML 合并进
annotation.polyline。标准字段保持不变，训练器可以不读 polyline。
"""

from __future__ import annotations

import io
import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any


class ExportError(Exception):
    pass


def load_named_json(blob: bytes) -> list[tuple[str, dict[str, Any]]]:
    found: list[tuple[str, dict[str, Any]]] = []
    with zipfile.ZipFile(io.BytesIO(blob)) as handle:
        for info in handle.infolist():
            if info.is_dir() or not info.filename.lower().endswith(".json"):
                continue
            try:
                doc = json.loads(handle.read(info).decode("utf-8-sig"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if isinstance(doc, dict):
                found.append((info.filename, doc))
    return found


def load_xml(blob: bytes) -> bytes | None:
    with zipfile.ZipFile(io.BytesIO(blob)) as handle:
        for info in handle.infolist():
            if info.filename.lower().endswith(".xml"):
                return handle.read(info)
    return None


def pick_coco(documents: list[tuple[str, dict[str, Any]]]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    instances: dict[str, Any] | None = None
    keypoints: dict[str, Any] | None = None
    for _name, doc in documents:
        if not all(key in doc for key in ("images", "annotations", "categories")):
            continue
        annotations = doc.get("annotations") or []
        has_keypoints = any(isinstance(item, dict) and item.get("keypoints") for item in annotations) or any(
            isinstance(item, dict) and item.get("keypoints") for item in doc.get("categories") or []
        )
        has_boxes = any(
            isinstance(item, dict) and (item.get("bbox") or item.get("segmentation")) and not item.get("keypoints")
            for item in annotations
        )
        if has_keypoints and keypoints is None:
            keypoints = doc
        if (has_boxes or not has_keypoints) and instances is None:
            instances = doc
    return instances, keypoints


def pick_datumaro(documents: list[tuple[str, dict[str, Any]]]) -> dict[str, Any] | None:
    for _name, doc in documents:
        if isinstance(doc.get("items"), list):
            return doc
    return None


def merge_exports(
    *,
    coco: dict[str, Any] | None,
    keypoints: dict[str, Any] | None = None,
    datumaro: dict[str, Any] | None = None,
    xml: bytes | None = None,
) -> dict[str, Any]:
    base = _clone(coco) if coco else _empty_coco()
    if not base["images"] and datumaro:
        base = _coco_from_datumaro(datumaro)
    if keypoints:
        _merge_keypoints(base, keypoints)
    polylines = []
    if datumaro:
        polylines.extend(_polylines_from_datumaro(datumaro))
        _merge_text_and_points(base, datumaro)
    if xml:
        polylines.extend(_polylines_from_xml(xml))
    _attach_polylines(base, polylines)
    _renumber(base)
    if not base["images"] or not base["categories"]:
        raise ExportError("导出结果里没有图片或类别，无法冻结")
    return base


def merge_video(source: dict[str, Any], datumaro: dict[str, Any] | None, xml: bytes | None = None) -> dict[str, Any]:
    result = {
        "videos": list(source.get("videos") or []),
        "categories": list(source.get("categories") or []),
        "tracks": list(source.get("tracks") or []),
        "segments": list(source.get("segments") or []),
    }
    parsed: list[dict[str, Any]] = []
    if datumaro is not None:
        parsed = _tracks_from_datumaro(datumaro, result["categories"], result["videos"])
    if not parsed and xml:
        parsed = _tracks_from_xml(xml, result["categories"], result["videos"])
    if datumaro is not None or xml:
        if parsed:
            result["tracks"] = parsed
    return result


def _clone(doc: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(doc))


def _empty_coco() -> dict[str, Any]:
    return {"images": [], "annotations": [], "categories": []}


def _basename(value: str) -> str:
    return Path(str(value).replace("\\", "/")).name.lower()


def _stem(value: str) -> str:
    return Path(_basename(value)).stem


def _find_image(images: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    base = _basename(name)
    stem = _stem(name)
    for image in images:
        current = _basename(str(image.get("file_name", "")))
        if current == base or _stem(current) == stem:
            return image
    return None


def _category_by_name(categories: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    for category in categories:
        if str(category.get("name", "")).lower() == name.lower():
            return category
    return None


def _ensure_category(categories: list[dict[str, Any]], name: str) -> dict[str, Any]:
    found = _category_by_name(categories, name)
    if found is not None:
        return found
    next_id = max((int(item["id"]) for item in categories if isinstance(item.get("id"), int)), default=0) + 1
    category = {"id": next_id, "name": name}
    categories.append(category)
    return category


def _next_ann_id(annotations: list[dict[str, Any]]) -> int:
    return max((int(item["id"]) for item in annotations if isinstance(item.get("id"), int)), default=0) + 1


def _next_image_id(images: list[dict[str, Any]]) -> int:
    return max((int(item["id"]) for item in images if isinstance(item.get("id"), int)), default=0) + 1


def _bbox_from_points(points: list[float]) -> list[float]:
    xs = points[0::2]
    ys = points[1::2]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    return [float(min_x), float(min_y), float(max_x - min_x), float(max_y - min_y)]


def _as_float_list(value: Any) -> list[float] | None:
    if not isinstance(value, list) or len(value) < 4 or len(value) % 2:
        return None
    try:
        return [float(item) for item in value]
    except (TypeError, ValueError):
        return None


def _iou(a: list[float], b: list[float]) -> float:
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = a[2] * a[3] + b[2] * b[3] - inter
    if union <= 0:
        return 0.0
    return inter / union


def _datumaro_labels(doc: dict[str, Any]) -> list[str]:
    labels = doc.get("categories", {}).get("label", {}).get("labels", [])
    names = []
    for item in labels:
        if isinstance(item, dict) and item.get("name"):
            names.append(str(item["name"]))
        elif isinstance(item, str):
            names.append(item)
    return names


def _item_name(item: dict[str, Any]) -> str:
    image = item.get("image") if isinstance(item.get("image"), dict) else {}
    media = item.get("media") if isinstance(item.get("media"), dict) else {}
    for candidate in (image.get("path"), media.get("path"), item.get("id")):
        if candidate:
            return str(candidate)
    return ""


def _item_size(item: dict[str, Any]) -> tuple[float, float] | None:
    image = item.get("image") if isinstance(item.get("image"), dict) else {}
    size = image.get("size")
    if isinstance(size, list) and len(size) == 2:
        try:
            height, width = float(size[0]), float(size[1])
        except (TypeError, ValueError):
            return None
        if width > 0 and height > 0:
            return width, height
    return None


def _coco_from_datumaro(doc: dict[str, Any]) -> dict[str, Any]:
    labels = _datumaro_labels(doc)
    categories = [{"id": index + 1, "name": name} for index, name in enumerate(labels)] or [{"id": 1, "name": "object"}]
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    for item in doc.get("items") or []:
        if not isinstance(item, dict):
            continue
        name = _item_name(item) or f"item_{len(images) + 1}"
        size = _item_size(item) or (1.0, 1.0)
        image = {
            "id": len(images) + 1,
            "file_name": Path(name).name,
            "width": size[0],
            "height": size[1],
        }
        images.append(image)
        for shape in item.get("annotations") or []:
            if not isinstance(shape, dict):
                continue
            label_index = shape.get("label_id", 0)
            if not isinstance(label_index, int) or label_index < 0 or label_index >= len(categories):
                label_index = 0
            annotation: dict[str, Any] = {
                "id": len(annotations) + 1,
                "image_id": image["id"],
                "category_id": categories[label_index]["id"],
                "iscrowd": 0,
            }
            if shape.get("type") == "bbox" and isinstance(shape.get("bbox"), list) and len(shape["bbox"]) == 4:
                annotation["bbox"] = [float(value) for value in shape["bbox"]]
            elif shape.get("type") == "polygon":
                points = _as_float_list(shape.get("points"))
                if points:
                    annotation["segmentation"] = [points]
                    annotation["bbox"] = _bbox_from_points(points)
            elif shape.get("type") == "polyline":
                points = _as_float_list(shape.get("points"))
                if points:
                    annotation["polyline"] = points
                    annotation["bbox"] = _bbox_from_points(points)
            elif shape.get("type") == "points":
                points = _as_float_list(shape.get("points"))
                if points:
                    annotation["keypoints"] = _points_to_keypoints(points, shape.get("visibility"))
                    annotation["num_keypoints"] = sum(1 for flag in annotation["keypoints"][2::3] if flag > 0)
                    annotation["bbox"] = _bbox_from_points(points)
            else:
                continue
            text = _text_attr(shape)
            if text:
                annotation["text"] = text
            annotations.append(annotation)
    return {"images": images, "annotations": annotations, "categories": categories}


def _points_to_keypoints(points: list[float], visibility: Any) -> list[float]:
    flags = visibility if isinstance(visibility, list) else []
    result: list[float] = []
    for index, (x_value, y_value) in enumerate(zip(points[0::2], points[1::2], strict=False)):
        flag = flags[index] if index < len(flags) else 2
        try:
            flag_value = int(flag)
        except (TypeError, ValueError):
            flag_value = 2
        if flag_value not in (0, 1, 2):
            flag_value = 2
        result.extend([float(x_value), float(y_value), flag_value])
    return result


def _text_attr(shape: dict[str, Any]) -> str:
    attributes = shape.get("attributes") if isinstance(shape.get("attributes"), dict) else {}
    for key in ("text", "ocr", "transcription"):
        value = attributes.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _polylines_from_datumaro(doc: dict[str, Any]) -> list[dict[str, Any]]:
    labels = _datumaro_labels(doc)
    rows = []
    for item in doc.get("items") or []:
        if not isinstance(item, dict):
            continue
        name = _item_name(item)
        for shape in item.get("annotations") or []:
            if not isinstance(shape, dict) or shape.get("type") != "polyline":
                continue
            points = _as_float_list(shape.get("points"))
            if not points:
                continue
            label_index = shape.get("label_id", 0)
            label = labels[label_index] if isinstance(label_index, int) and 0 <= label_index < len(labels) else "object"
            rows.append(
                {
                    "file_name": name,
                    "label": label,
                    "points": points,
                    "text": _text_attr(shape),
                    "track_id": _track_id(shape),
                }
            )
    return rows


def _track_id(shape: dict[str, Any]) -> int | None:
    attributes = shape.get("attributes") if isinstance(shape.get("attributes"), dict) else {}
    for key in ("track_id", "track"):
        value = attributes.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, str) and value.isdigit():
            return int(value)
    return None


def _parse_cvat_points(value: str | None) -> list[float] | None:
    if not value:
        return None
    numbers: list[float] = []
    for pair in value.split(";"):
        bits = pair.split(",")
        if len(bits) != 2:
            return None
        try:
            numbers.extend([float(bits[0]), float(bits[1])])
        except ValueError:
            return None
    if len(numbers) < 4:
        return None
    return numbers


def _polylines_from_xml(blob: bytes) -> list[dict[str, Any]]:
    try:
        root = ET.fromstring(blob)
    except ET.ParseError as exc:
        raise ExportError("CVAT XML 无法解析") from exc
    rows = []
    for image in root.iter("image"):
        name = image.get("name") or ""
        for poly in image.findall("polyline"):
            points = _parse_cvat_points(poly.get("points"))
            if not points:
                continue
            rows.append(
                {
                    "file_name": name,
                    "label": poly.get("label") or "object",
                    "points": points,
                    "text": "",
                    "track_id": None,
                }
            )
    return rows


def _attach_polylines(coco: dict[str, Any], polylines: list[dict[str, Any]]) -> None:
    for row in polylines:
        image = _find_image(coco["images"], row["file_name"])
        if image is None:
            size = _bbox_from_points(row["points"])
            image = {
                "id": _next_image_id(coco["images"]),
                "file_name": Path(row["file_name"] or "line.png").name,
                "width": max(size[0] + size[2], 1.0),
                "height": max(size[1] + size[3], 1.0),
            }
            coco["images"].append(image)
        category = _ensure_category(coco["categories"], row["label"] or "object")
        box = _bbox_from_points(row["points"])
        candidates = [
            ann
            for ann in coco["annotations"]
            if ann.get("image_id") == image["id"] and ann.get("category_id") == category["id"] and "polyline" not in ann
        ]
        best = None
        best_score = 0.0
        for ann in candidates:
            bbox = ann.get("bbox")
            if isinstance(bbox, list) and len(bbox) == 4:
                score = _iou([float(value) for value in bbox], box)
                if score > best_score:
                    best = ann
                    best_score = score
        target = best if best is not None and best_score > 0.05 else None
        if target is None:
            target = {
                "id": _next_ann_id(coco["annotations"]),
                "image_id": image["id"],
                "category_id": category["id"],
                "bbox": box,
                "iscrowd": 0,
            }
            coco["annotations"].append(target)
        target["polyline"] = row["points"]
        if "bbox" not in target:
            target["bbox"] = box
        if row.get("text") and "text" not in target:
            target["text"] = row["text"]
        if row.get("track_id") is not None:
            target["track_id"] = row["track_id"]


def _merge_keypoints(base: dict[str, Any], keypoints: dict[str, Any]) -> None:
    names = {
        int(item["id"]): str(item.get("name", ""))
        for item in keypoints.get("categories", [])
        if isinstance(item, dict) and isinstance(item.get("id"), int)
    }
    for category in keypoints.get("categories") or []:
        if not isinstance(category, dict) or not category.get("keypoints"):
            continue
        target = _category_by_name(base["categories"], str(category.get("name", "")))
        if target is not None and "keypoints" not in target:
            target["keypoints"] = list(category["keypoints"])
            if category.get("skeleton"):
                target["skeleton"] = category["skeleton"]
    images = {int(item["id"]): item for item in keypoints.get("images", []) if isinstance(item.get("id"), int)}
    for ann in keypoints.get("annotations") or []:
        if not isinstance(ann, dict) or not ann.get("keypoints"):
            continue
        source_image = images.get(ann.get("image_id"))
        if source_image is None:
            continue
        image = _find_image(base["images"], str(source_image.get("file_name", "")))
        if image is None:
            continue
        label = names.get(ann.get("category_id"), "")
        category = _category_by_name(base["categories"], label) if label else None
        if category is None:
            continue
        box = ann.get("bbox") if isinstance(ann.get("bbox"), list) else None
        match = None
        if box and len(box) == 4:
            best = 0.0
            for candidate in base["annotations"]:
                if candidate.get("image_id") != image["id"] or candidate.get("category_id") != category["id"]:
                    continue
                if candidate.get("keypoints"):
                    continue
                current = candidate.get("bbox")
                if isinstance(current, list) and len(current) == 4:
                    score = _iou([float(value) for value in current], [float(value) for value in box])
                    if score > best:
                        match = candidate
                        best = score
            if best <= 0.05:
                match = None
        if match is None:
            match = {
                "id": _next_ann_id(base["annotations"]),
                "image_id": image["id"],
                "category_id": category["id"],
                "iscrowd": 0,
            }
            if box:
                match["bbox"] = [float(value) for value in box]
            base["annotations"].append(match)
        match["keypoints"] = list(ann["keypoints"])
        if "num_keypoints" in ann:
            match["num_keypoints"] = ann["num_keypoints"]


def _merge_text_and_points(base: dict[str, Any], datumaro: dict[str, Any]) -> None:
    labels = _datumaro_labels(datumaro)
    for item in datumaro.get("items") or []:
        if not isinstance(item, dict):
            continue
        image = _find_image(base["images"], _item_name(item))
        if image is None:
            continue
        for shape in item.get("annotations") or []:
            if not isinstance(shape, dict):
                continue
            text = _text_attr(shape)
            if shape.get("type") == "points" and not any(
                ann.get("image_id") == image["id"] and ann.get("keypoints") for ann in base["annotations"]
            ):
                points = _as_float_list(shape.get("points"))
                if not points:
                    continue
                label_index = shape.get("label_id", 0)
                label = labels[label_index] if isinstance(label_index, int) and 0 <= label_index < len(labels) else "object"
                category = _ensure_category(base["categories"], label)
                base["annotations"].append(
                    {
                        "id": _next_ann_id(base["annotations"]),
                        "image_id": image["id"],
                        "category_id": category["id"],
                        "bbox": _bbox_from_points(points),
                        "keypoints": _points_to_keypoints(points, shape.get("visibility")),
                        "num_keypoints": len(points) // 2,
                        "iscrowd": 0,
                        **({"text": text} if text else {}),
                    }
                )
                continue
            if not text or shape.get("type") == "polyline":
                continue
            label_index = shape.get("label_id", 0)
            label = labels[label_index] if isinstance(label_index, int) and 0 <= label_index < len(labels) else ""
            category = _category_by_name(base["categories"], label) if label else None
            for ann in base["annotations"]:
                if ann.get("image_id") != image["id"]:
                    continue
                if category is not None and ann.get("category_id") != category["id"]:
                    continue
                if "text" not in ann:
                    ann["text"] = text
                    break


def _renumber(coco: dict[str, Any]) -> None:
    for index, image in enumerate(coco["images"], start=1):
        image["id"] = int(image.get("id") or index)
    for index, category in enumerate(coco["categories"], start=1):
        category["id"] = int(category.get("id") or index)
    for index, ann in enumerate(coco["annotations"], start=1):
        if not isinstance(ann.get("id"), int):
            ann["id"] = index


def _frame_index(item: dict[str, Any]) -> int | None:
    attributes = item.get("attr") if isinstance(item.get("attr"), dict) else {}
    for key in ("frame", "frame_index"):
        value = attributes.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    name = str(item.get("id", ""))
    digits = ""
    for char in reversed(name):
        if char.isdigit():
            digits = char + digits
        elif digits:
            break
    if digits:
        return int(digits)
    return None


def _tracks_from_datumaro(
    doc: dict[str, Any],
    categories: list[dict[str, Any]],
    videos: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    labels = _datumaro_labels(doc)
    video_id = videos[0]["id"] if videos and isinstance(videos[0].get("id"), int) else 1
    grouped: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for item in doc.get("items") or []:
        if not isinstance(item, dict):
            continue
        frame = _frame_index(item)
        if frame is None:
            continue
        for shape in item.get("annotations") or []:
            if not isinstance(shape, dict) or shape.get("type") not in {"bbox", "polygon", "polyline"}:
                continue
            track = _track_id(shape)
            if track is None:
                continue
            label_index = shape.get("label_id", 0)
            label = labels[label_index] if isinstance(label_index, int) and 0 <= label_index < len(labels) else "object"
            category = _ensure_category(categories, label)
            if shape.get("type") == "bbox" and isinstance(shape.get("bbox"), list) and len(shape["bbox"]) == 4:
                box = [float(value) for value in shape["bbox"]]
                points = None
            else:
                points = _as_float_list(shape.get("points"))
                if not points:
                    continue
                box = _bbox_from_points(points)
            sample = {"frame": frame, "bbox": box}
            if points and shape.get("type") == "polyline":
                sample["polyline"] = points
            grouped.setdefault((track, int(category["id"])), []).append(sample)
    tracks = []
    for index, ((track, category_id), frames) in enumerate(sorted(grouped.items()), start=1):
        frames.sort(key=lambda item: item["frame"])
        tracks.append(
            {
                "id": index,
                "video_id": video_id,
                "category_id": category_id,
                "track_id": track,
                "frames": frames,
            }
        )
    return tracks


def _tracks_from_xml(blob: bytes, categories: list[dict[str, Any]], videos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    try:
        root = ET.fromstring(blob)
    except ET.ParseError:
        return []
    video_id = videos[0]["id"] if videos and isinstance(videos[0].get("id"), int) else 1
    tracks = []
    for index, track in enumerate(root.findall("track"), start=1):
        label = track.get("label") or "object"
        category = _ensure_category(categories, label)
        raw_id = track.get("id")
        track_id = int(raw_id) if raw_id and raw_id.isdigit() else index
        frames = []
        for box in track.findall("box"):
            try:
                frame = int(box.get("frame") or 0)
                xtl, ytl = float(box.get("xtl") or 0), float(box.get("ytl") or 0)
                xbr, ybr = float(box.get("xbr") or 0), float(box.get("ybr") or 0)
            except ValueError:
                continue
            if box.get("outside") == "1":
                continue
            frames.append({"frame": frame, "bbox": [xtl, ytl, max(xbr - xtl, 0), max(ybr - ytl, 0)]})
        for poly in track.findall("polyline"):
            points = _parse_cvat_points(poly.get("points"))
            if not points or poly.get("outside") == "1":
                continue
            try:
                frame = int(poly.get("frame") or 0)
            except ValueError:
                continue
            frames.append({"frame": frame, "bbox": _bbox_from_points(points), "polyline": points})
        if frames:
            frames.sort(key=lambda item: item["frame"])
            tracks.append(
                {
                    "id": index,
                    "video_id": video_id,
                    "category_id": category["id"],
                    "track_id": track_id,
                    "frames": frames,
                }
            )
    return tracks
