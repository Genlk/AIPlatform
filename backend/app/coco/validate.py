from __future__ import annotations

import math
from typing import Any


class CocoError(ValueError):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("；".join(errors[:12]))


def validate_coco(doc: Any) -> list[str]:
    """返回错误列表。空列表表示可通过。polyline 为可选扩展字段。"""
    errors: list[str] = []
    if not isinstance(doc, dict):
        return ["根节点必须是 JSON 对象"]
    for key in ("images", "annotations", "categories"):
        if not isinstance(doc.get(key), list):
            errors.append(f"缺少数组字段 {key}")
    if errors:
        return errors

    images: list[Any] = doc["images"]
    annotations: list[Any] = doc["annotations"]
    categories: list[Any] = doc["categories"]
    if not images:
        errors.append("images 不能为空")
    if not categories:
        errors.append("categories 不能为空")

    image_ids: set[int] = set()
    for index, image in enumerate(images):
        prefix = f"images[{index}]"
        if not isinstance(image, dict):
            errors.append(f"{prefix} 必须是对象")
            continue
        image_id = image.get("id")
        if not isinstance(image_id, int) or isinstance(image_id, bool):
            errors.append(f"{prefix}.id 必须是整数")
        elif image_id in image_ids:
            errors.append(f"{prefix}.id 重复：{image_id}")
        else:
            image_ids.add(image_id)
        file_name = image.get("file_name")
        if not isinstance(file_name, str) or not file_name.strip():
            errors.append(f"{prefix}.file_name 必须是非空字符串")
        elif ".." in file_name.replace("\\", "/").split("/"):
            errors.append(f"{prefix}.file_name 不允许包含 ..")
        for dim in ("width", "height"):
            value = image.get(dim)
            if not _is_num(value) or float(value) <= 0:
                errors.append(f"{prefix}.{dim} 必须是正数")

    category_ids: set[int] = set()
    for index, category in enumerate(categories):
        prefix = f"categories[{index}]"
        if not isinstance(category, dict):
            errors.append(f"{prefix} 必须是对象")
            continue
        category_id = category.get("id")
        if not isinstance(category_id, int) or isinstance(category_id, bool):
            errors.append(f"{prefix}.id 必须是整数")
        elif category_id in category_ids:
            errors.append(f"{prefix}.id 重复：{category_id}")
        else:
            category_ids.add(category_id)
        name = category.get("name")
        if not isinstance(name, str) or not name.strip():
            errors.append(f"{prefix}.name 必须是非空字符串")
        keypoints = category.get("keypoints")
        if keypoints is not None and (
            not isinstance(keypoints, list) or not all(isinstance(item, str) for item in keypoints)
        ):
            errors.append(f"{prefix}.keypoints 必须是字符串数组")

    ann_ids: set[int] = set()
    for index, ann in enumerate(annotations):
        prefix = f"annotations[{index}]"
        if not isinstance(ann, dict):
            errors.append(f"{prefix} 必须是对象")
            continue
        ann_id = ann.get("id")
        if not isinstance(ann_id, int) or isinstance(ann_id, bool):
            errors.append(f"{prefix}.id 必须是整数")
        elif ann_id in ann_ids:
            errors.append(f"{prefix}.id 重复：{ann_id}")
        else:
            ann_ids.add(ann_id)
        image_id = ann.get("image_id")
        if image_id not in image_ids:
            errors.append(f"{prefix}.image_id 不在 images 中")
        category_id = ann.get("category_id")
        if category_id not in category_ids:
            errors.append(f"{prefix}.category_id 不在 categories 中")
        if "bbox" in ann and not _valid_bbox(ann.get("bbox")):
            errors.append(f"{prefix}.bbox 必须是长度为 4 且宽高非负的数值数组")
        if "segmentation" in ann and not _valid_segmentation(ann.get("segmentation")):
            errors.append(f"{prefix}.segmentation 必须是多边形数组或 RLE 对象")
        if "keypoints" in ann and not _valid_keypoints(ann.get("keypoints")):
            errors.append(f"{prefix}.keypoints 长度必须是 3 的倍数，可见性取 0、1 或 2")
        if "polyline" in ann and not _valid_polyline(ann.get("polyline")):
            errors.append(f"{prefix}.polyline 必须是至少两个点的扁平坐标（偶数个数值）")
        if "area" in ann and not _is_num(ann.get("area")):
            errors.append(f"{prefix}.area 必须是数值")
        if "iscrowd" in ann and ann.get("iscrowd") not in (0, 1):
            errors.append(f"{prefix}.iscrowd 必须是 0 或 1")
    return errors


def assert_coco(doc: Any) -> None:
    errors = validate_coco(doc)
    if errors:
        raise CocoError(errors)


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _valid_bbox(value: Any) -> bool:
    if not isinstance(value, list) or len(value) != 4 or not all(_is_num(item) for item in value):
        return False
    return float(value[2]) >= 0 and float(value[3]) >= 0


def _valid_segmentation(value: Any) -> bool:
    if isinstance(value, list):
        if not value:
            return False
        for poly in value:
            if not isinstance(poly, list) or len(poly) < 6 or len(poly) % 2 != 0:
                return False
            if not all(_is_num(item) for item in poly):
                return False
        return True
    if isinstance(value, dict):
        size = value.get("size")
        counts = value.get("counts")
        if not (isinstance(size, list) and len(size) == 2 and all(_is_num(item) and float(item) > 0 for item in size)):
            return False
        if isinstance(counts, str) and counts:
            return True
        if isinstance(counts, list) and counts and all(isinstance(item, int) and not isinstance(item, bool) and item >= 0 for item in counts):
            return True
    return False


def _valid_keypoints(value: Any) -> bool:
    if not isinstance(value, list) or len(value) == 0 or len(value) % 3 != 0:
        return False
    for index, item in enumerate(value):
        if not _is_num(item):
            return False
        if index % 3 == 2 and int(item) not in (0, 1, 2):
            return False
    return True


def _valid_polyline(value: Any) -> bool:
    if not isinstance(value, list) or len(value) < 4 or len(value) % 2 != 0:
        return False
    return all(_is_num(item) for item in value)
