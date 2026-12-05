from __future__ import annotations

import copy
from collections import defaultdict
from typing import Any

TASK_IDS = (
    "detection",
    "segmentation",
    "classification",
    "keypoints",
    "line_detection",
)


def project_task(doc: dict[str, Any], task: str) -> dict[str, Any]:
    """按任务过滤或派生几何。

    更丰富的几何可以派生更简单的几何（掩码、多边形、折线、关键点 → 框）。
    不会从框单独编造掩码或折线。
    """
    if task not in TASK_IDS:
        raise ValueError(f"未知任务类型：{task}")

    images = {image["id"]: image for image in doc.get("images", []) if isinstance(image, dict)}
    kept: list[dict[str, Any]] = []
    derived_bbox = 0
    dropped = 0
    notes: list[str] = []

    if task == "classification":
        grouped: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        for ann in doc.get("annotations", []):
            if isinstance(ann, dict):
                grouped[ann.get("image_id")].append(ann)
        for image_id, anns in grouped.items():
            if image_id not in images:
                dropped += len(anns)
                continue
            best = max(anns, key=lambda item: _area_hint(item))
            copied, derived = _with_optional_bbox(best, images[image_id])
            if derived:
                derived_bbox += 1
            kept.append(copied)
        unlabeled = len(images) - len(grouped)
        if unlabeled:
            notes.append(f"{unlabeled} 张图片没有标注，分类视图中不产生标签。")
        notes.append("每张有标注的图片保留面积最大的一个类别作为分类标签。")
    elif task == "detection":
        for ann in doc.get("annotations", []):
            if not isinstance(ann, dict) or ann.get("image_id") not in images:
                dropped += 1
                continue
            bbox, derived, source = _derive_bbox(ann)
            if bbox is None:
                dropped += 1
                continue
            copied = _base(ann)
            _copy_present_geometry(ann, copied)
            copied["bbox"] = _round_bbox(bbox)
            if derived:
                copied["derived_fields"] = ["bbox"]
                copied["bbox_source"] = source
                derived_bbox += 1
            if "area" not in copied:
                copied["area"] = round(float(bbox[2]) * float(bbox[3]), 2)
            kept.append(copied)
        notes.append("缺少框时，会从多边形、未压缩 RLE、折线或关键点派生框。")
    elif task == "segmentation":
        for ann in doc.get("annotations", []):
            if not isinstance(ann, dict) or ann.get("image_id") not in images:
                dropped += 1
                continue
            if not _has_segmentation(ann):
                dropped += 1
                continue
            copied, derived = _with_optional_bbox(ann, images[ann["image_id"]])
            copied["segmentation"] = copy.deepcopy(ann["segmentation"])
            if derived:
                derived_bbox += 1
            kept.append(copied)
        notes.append("只有矩形框的标注会被丢弃，不会从框编造掩码。")
    elif task == "keypoints":
        for ann in doc.get("annotations", []):
            if not isinstance(ann, dict) or ann.get("image_id") not in images:
                dropped += 1
                continue
            keypoints = ann.get("keypoints")
            if not isinstance(keypoints, list) or not _has_visible_keypoint(keypoints):
                dropped += 1
                continue
            copied, derived = _with_optional_bbox(ann, images[ann["image_id"]])
            copied["keypoints"] = list(keypoints)
            copied["num_keypoints"] = sum(1 for i in range(2, len(keypoints), 3) if keypoints[i] > 0)
            if derived:
                derived_bbox += 1
            kept.append(copied)
        notes.append("仅保留至少一个可见关键点的标注。")
    else:
        for ann in doc.get("annotations", []):
            if not isinstance(ann, dict) or ann.get("image_id") not in images:
                dropped += 1
                continue
            polyline = ann.get("polyline")
            if not isinstance(polyline, list) or len(polyline) < 4:
                dropped += 1
                continue
            copied, derived = _with_optional_bbox(ann, images[ann["image_id"]])
            copied["polyline"] = list(polyline)
            if derived:
                derived_bbox += 1
            kept.append(copied)
        notes.append("折线检测只读取 polyline 字段；没有折线的标注会被丢弃。")

    used_images = {ann["image_id"] for ann in kept}
    coco = {
        "info": {
            **(doc.get("info") if isinstance(doc.get("info"), dict) else {}),
            "task_view": task,
            "description": f"KMLOPS {task} projection",
        },
        "licenses": copy.deepcopy(doc.get("licenses", [])),
        "images": copy.deepcopy(doc.get("images", [])),
        "annotations": kept,
        "categories": copy.deepcopy(doc.get("categories", [])),
    }
    summary = {
        "task": task,
        "images": len(coco["images"]),
        "images_with_labels": len(used_images),
        "annotations_in": len(doc.get("annotations", [])),
        "annotations_out": len(kept),
        "derived_bbox": derived_bbox,
        "dropped": dropped,
        "notes": notes,
    }
    return {"task": task, "summary": summary, "coco": coco}


def _base(ann: dict[str, Any]) -> dict[str, Any]:
    copied: dict[str, Any] = {
        "id": ann.get("id"),
        "image_id": ann.get("image_id"),
        "category_id": ann.get("category_id"),
        "iscrowd": ann.get("iscrowd", 0),
    }
    if "area" in ann:
        copied["area"] = ann["area"]
    return copied


def _copy_present_geometry(ann: dict[str, Any], copied: dict[str, Any]) -> None:
    for key in ("segmentation", "keypoints", "polyline"):
        if key in ann:
            copied[key] = copy.deepcopy(ann[key])
    if "num_keypoints" in ann:
        copied["num_keypoints"] = ann["num_keypoints"]


def _with_optional_bbox(ann: dict[str, Any], image: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    copied = _base(ann)
    _copy_present_geometry(ann, copied)
    bbox, derived, source = _derive_bbox(ann)
    if bbox is not None:
        copied["bbox"] = _round_bbox(bbox)
        if "area" not in copied:
            copied["area"] = round(float(bbox[2]) * float(bbox[3]), 2)
        if derived:
            copied["derived_fields"] = ["bbox"]
            copied["bbox_source"] = source
    else:
        derived = False
    _ = image
    return copied, derived


def _derive_bbox(ann: dict[str, Any]) -> tuple[list[float] | None, bool, str]:
    bbox = ann.get("bbox")
    if _valid_bbox(bbox):
        return [float(v) for v in bbox], False, "bbox"
    points = _segmentation_points(ann.get("segmentation"))
    if len(points) >= 4:
        return _bbox_from_flat(points), True, "segmentation"
    rle_box = _uncompressed_rle_bbox(ann.get("segmentation"))
    if rle_box is not None:
        return rle_box, True, "segmentation"
    polyline = ann.get("polyline")
    if isinstance(polyline, list) and len(polyline) >= 4:
        return _bbox_from_flat(polyline), True, "polyline"
    keypoints = ann.get("keypoints")
    if isinstance(keypoints, list):
        visible: list[float] = []
        for index in range(0, len(keypoints) - 2, 3):
            if keypoints[index + 2] > 0:
                visible.extend([float(keypoints[index]), float(keypoints[index + 1])])
        if len(visible) >= 4:
            return _bbox_from_flat(visible), True, "keypoints"
    return None, False, ""


def _segmentation_points(seg: Any) -> list[float]:
    points: list[float] = []
    if isinstance(seg, list):
        for poly in seg:
            if isinstance(poly, list):
                points.extend(float(v) for v in poly)
    return points


def _uncompressed_rle_bbox(seg: Any) -> list[float] | None:
    if not isinstance(seg, dict) or not isinstance(seg.get("counts"), list) or not isinstance(seg.get("size"), list):
        return None
    height, width = int(seg["size"][0]), int(seg["size"][1])
    if width <= 0 or height <= 0:
        return None
    value = 0
    index = 0
    min_x, min_y, max_x, max_y = width, height, -1, -1
    for count in seg["counts"]:
        run = int(count)
        if value == 1 and run:
            for offset in range(run):
                cursor = index + offset
                x = cursor % width
                y = cursor // width
                if y >= height:
                    break
                min_x = min(min_x, x)
                min_y = min(min_y, y)
                max_x = max(max_x, x)
                max_y = max(max_y, y)
        index += run
        value = 1 - value
    if max_x < 0:
        return None
    return [float(min_x), float(min_y), float(max_x - min_x + 1), float(max_y - min_y + 1)]


def _bbox_from_flat(flat: list[Any]) -> list[float]:
    xs = [float(v) for v in flat[0::2]]
    ys = [float(v) for v in flat[1::2]]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    return [min_x, min_y, max(0.0, max_x - min_x), max(0.0, max_y - min_y)]


def _round_bbox(bbox: list[float]) -> list[float]:
    return [round(float(v), 2) for v in bbox]


def _valid_bbox(value: Any) -> bool:
    return isinstance(value, list) and len(value) == 4


def _has_segmentation(ann: dict[str, Any]) -> bool:
    seg = ann.get("segmentation")
    if isinstance(seg, list) and seg:
        return True
    if isinstance(seg, dict) and seg.get("counts") and seg.get("size"):
        return True
    return False


def _has_visible_keypoint(keypoints: list[Any]) -> bool:
    return any(
        isinstance(keypoints[i], (int, float)) and keypoints[i] > 0 for i in range(2, len(keypoints), 3)
    )


def _area_hint(ann: dict[str, Any]) -> float:
    if isinstance(ann.get("area"), (int, float)):
        return float(ann["area"])
    bbox = ann.get("bbox")
    if isinstance(bbox, list) and len(bbox) == 4:
        return float(bbox[2]) * float(bbox[3])
    return 0.0
