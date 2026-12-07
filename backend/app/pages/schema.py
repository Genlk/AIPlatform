"""页面标注。

图像、类别和矩形框沿用 COCO 字段。页边、版面角色、文本行和表达式是加在旁边的字段，
不认识这些字段的 COCO 读取器可以忽略它们。页面文件用 schema = kmlops.page.v1 标明，
不要和普通图像数据混在同一个导入入口里。
"""

from __future__ import annotations

import copy
from typing import Any

from app.coco.validate import validate_coco
from app.pages.metrics import (
    compact_latex,
    latex_of,
    try_parse_arithmetic,
    try_parse_formula,
    try_parse_vertical,
    vertical_record,
)

SCHEMA_ID = "kmlops.page.v1"
PAGE_TASK_IDS = (
    "page_preprocess",
    "layout_analysis",
    "script_recognition",
    "expression_recognition",
)
LAYOUT_ROLES = ("question", "answer", "column", "answer_sheet", "figure", "text_block")
LAYOUT_SLOTS = 4
SCRIPT_LINES = 2
SCRIPT_STEPS = 8
EXPR_STEPS = 12
SCRIPTS = ("printed", "handwritten")
LANGS = ("zh", "en", "mixed")
EXPRESSION_KINDS = ("formula", "arithmetic", "vertical")


def validate_page(doc: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(doc, dict):
        return ["页面标注必须是 JSON 对象"]
    if doc.get("schema") != SCHEMA_ID:
        errors.append(f"schema 必须是 {SCHEMA_ID}")
    errors.extend(validate_coco(doc))
    if errors:
        return errors
    images = {int(image["id"]): image for image in doc["images"]}
    annotations = doc.get("annotations") or []
    ann_ids = {int(ann["id"]) for ann in annotations if isinstance(ann, dict) and isinstance(ann.get("id"), int)}
    orders: dict[int, set[int]] = {}
    for index, ann in enumerate(annotations):
        prefix = f"annotations[{index}]"
        if not isinstance(ann, dict):
            continue
        role = ann.get("role")
        script = ann.get("script")
        if role is not None and role not in LAYOUT_ROLES:
            errors.append(f"{prefix}.role 不在 {', '.join(LAYOUT_ROLES)} 中")
        if role in LAYOUT_ROLES:
            if not _bbox(ann.get("bbox")):
                errors.append(f"{prefix} 的版面区域需要 bbox")
            order = ann.get("reading_order")
            if isinstance(order, bool) or not isinstance(order, int) or order < 1:
                errors.append(f"{prefix}.reading_order 必须是从 1 开始的整数")
            elif ann.get("image_id") in images:
                bucket = orders.setdefault(int(ann["image_id"]), set())
                if order in bucket:
                    errors.append(f"{prefix}.reading_order 在同一张图里重复")
                bucket.add(order)
            column = ann.get("column_id")
            if isinstance(column, bool) or not isinstance(column, int) or not 0 <= column <= 7:
                errors.append(f"{prefix}.column_id 必须是 0 到 7 的整数")
        if script is not None:
            if script not in SCRIPTS:
                errors.append(f"{prefix}.script 只能是 printed 或 handwritten")
            text = ann.get("text")
            if not isinstance(text, str) or not text:
                errors.append(f"{prefix}.text 必须是非空字符串")
            if ann.get("lang") not in LANGS:
                errors.append(f"{prefix}.lang 只能是 zh、en 或 mixed")
            if not _bbox(ann.get("bbox")):
                errors.append(f"{prefix} 的文本行需要 bbox")
        parent = ann.get("parent_id")
        if parent is not None:
            if isinstance(parent, bool) or not isinstance(parent, int) or parent not in ann_ids:
                errors.append(f"{prefix}.parent_id 必须指向已有标注")
            elif parent == ann.get("id"):
                errors.append(f"{prefix}.parent_id 不能指向自己")
    pages = doc.get("pages")
    if not isinstance(pages, list):
        errors.append("pages 必须是数组，没有页边目标时用空数组")
        pages = []
    seen_pages: set[int] = set()
    for index, page in enumerate(pages):
        prefix = f"pages[{index}]"
        if not isinstance(page, dict):
            errors.append(f"{prefix} 必须是对象")
            continue
        image_id = page.get("image_id")
        image = images.get(image_id) if isinstance(image_id, int) and not isinstance(image_id, bool) else None
        if image is None:
            errors.append(f"{prefix}.image_id 不在 images 中")
            continue
        if image_id in seen_pages:
            errors.append(f"{prefix}.image_id 重复")
        seen_pages.add(int(image_id))
        if not _quad(page.get("quad"), float(image["width"]), float(image["height"])):
            errors.append(f"{prefix}.quad 必须是落在图像内的 8 个数，顺序为左上、右上、右下、左下")
        shadow = page.get("shadow", [])
        if shadow is None:
            shadow = []
        if not isinstance(shadow, list):
            errors.append(f"{prefix}.shadow 必须是多边形数组")
        else:
            for shadow_index, polygon in enumerate(shadow):
                if not _polygon(polygon, float(image["width"]), float(image["height"])):
                    errors.append(f"{prefix}.shadow[{shadow_index}] 必须是图像内的多边形")
    expressions = doc.get("expressions")
    if not isinstance(expressions, list):
        errors.append("expressions 必须是数组，没有表达式时用空数组")
        expressions = []
    expr_ids: set[int] = set()
    for index, expr in enumerate(expressions):
        errors.extend(_expression_errors(expr, index, images, expr_ids))
    return errors


def project_page(doc: dict[str, Any], task: str) -> dict[str, Any]:
    if task not in PAGE_TASK_IDS:
        raise ValueError(f"未知页面任务：{task}")
    images = [image for image in doc.get("images", []) if isinstance(image, dict)]
    image_ids = {image.get("id") for image in images}
    annotations = [ann for ann in doc.get("annotations", []) if isinstance(ann, dict)]
    pages = [page for page in doc.get("pages", []) if isinstance(page, dict)]
    expressions = [expr for expr in doc.get("expressions", []) if isinstance(expr, dict)]
    kept_annotations: list[dict[str, Any]] = []
    kept_pages: list[dict[str, Any]] = []
    kept_expressions: list[dict[str, Any]] = []
    dropped = 0
    if task == "page_preprocess":
        for page in pages:
            if page.get("image_id") not in image_ids or not isinstance(page.get("quad"), list):
                dropped += 1
                continue
            kept_pages.append(copy.deepcopy(page))
        incoming = len(pages)
        outgoing = len(kept_pages)
        labeled = {page["image_id"] for page in kept_pages}
        notes = [
            "页面预处理只保留页边四边形和阴影多边形。",
            "这些目标不转换成检测框，也不用检测 mAP 评分。",
        ]
    elif task == "layout_analysis":
        for ann in annotations:
            if ann.get("image_id") not in image_ids or ann.get("role") not in LAYOUT_ROLES or not _bbox(ann.get("bbox")):
                dropped += 1
                continue
            kept_annotations.append(_copy_region(ann))
        incoming = len(annotations)
        outgoing = len(kept_annotations)
        labeled = {ann["image_id"] for ann in kept_annotations}
        notes = [
            "切题视图保留角色、阅读顺序、栏号和可选的 parent_id。",
            "评分是角色 F1、顺序一致率、栏号和区域重叠，不是检测 mAP。",
        ]
    elif task == "script_recognition":
        for ann in annotations:
            text = ann.get("text")
            if (
                ann.get("image_id") not in image_ids
                or not isinstance(text, str)
                or not text
                or ann.get("script") not in SCRIPTS
                or not _bbox(ann.get("bbox"))
            ):
                dropped += 1
                continue
            kept_annotations.append(_copy_line(ann))
        incoming = len(annotations)
        outgoing = len(kept_annotations)
        labeled = {ann["image_id"] for ann in kept_annotations}
        notes = [
            "识别视图保留文本、行框、script 和 lang。",
            "门禁使用字符错误率和词错误率，并单独看行框重叠。",
        ]
    else:
        for expr in expressions:
            if expr.get("image_id") not in image_ids or expr.get("kind") not in EXPRESSION_KINDS:
                dropped += 1
                continue
            kept_expressions.append(copy.deepcopy(expr))
        incoming = len(expressions)
        outgoing = len(kept_expressions)
        labeled = {expr["image_id"] for expr in kept_expressions}
        notes = [
            "公式保留符号序列和 LaTeX，口算保留表达式树，竖式保留运算符、操作数和结果。",
            "结构分比较语法树或竖式记录。字符串相同但解析不成结构时不算对，也不根据数值是否算对给分。",
        ]
    coco = {
        "schema": SCHEMA_ID,
        "info": {
            **(doc.get("info") if isinstance(doc.get("info"), dict) else {}),
            "task_view": task,
            "description": f"KMLOPS {task} projection",
        },
        "images": copy.deepcopy(images),
        "annotations": kept_annotations,
        "categories": copy.deepcopy(doc.get("categories", [])),
        "pages": kept_pages,
        "expressions": kept_expressions,
    }
    summary = {
        "task": task,
        "images": len(images),
        "images_with_labels": len(labeled),
        "annotations_in": incoming,
        "annotations_out": outgoing,
        "derived_bbox": 0,
        "dropped": dropped,
        "notes": notes,
    }
    return {"task": task, "summary": summary, "coco": coco}


def _expression_errors(
    expr: Any,
    index: int,
    images: dict[int, dict[str, Any]],
    expr_ids: set[int],
) -> list[str]:
    prefix = f"expressions[{index}]"
    if not isinstance(expr, dict):
        return [f"{prefix} 必须是对象"]
    errors: list[str] = []
    expr_id = expr.get("id")
    if isinstance(expr_id, bool) or not isinstance(expr_id, int):
        errors.append(f"{prefix}.id 必须是整数")
    elif expr_id in expr_ids:
        errors.append(f"{prefix}.id 重复")
    else:
        expr_ids.add(expr_id)
    image_id = expr.get("image_id")
    if image_id not in images:
        errors.append(f"{prefix}.image_id 不在 images 中")
    kind = expr.get("kind")
    if kind not in EXPRESSION_KINDS:
        errors.append(f"{prefix}.kind 只能是 formula、arithmetic 或 vertical")
        return errors
    tokens = expr.get("tokens")
    if not isinstance(tokens, list) or not tokens or not all(isinstance(token, str) and token.strip() and " " not in token for token in tokens):
        errors.append(f"{prefix}.tokens 必须是不含空白的非空符号数组")
        return errors
    if "bbox" in expr and not _bbox(expr.get("bbox")):
        errors.append(f"{prefix}.bbox 不合法")
    if kind == "formula":
        tree = try_parse_formula(tokens)
        if tree is None:
            errors.append(f"{prefix} 的公式符号无法构成语法树")
        else:
            latex = expr.get("latex")
            if not isinstance(latex, str) or not latex.strip():
                errors.append(f"{prefix}.latex 必须是非空字符串")
            elif compact_latex(latex) != compact_latex(latex_of(tree)):
                errors.append(f"{prefix}.latex 与符号树导出的结果不一致")
    elif kind == "arithmetic":
        tree = try_parse_arithmetic(tokens)
        reference = expr.get("expression")
        if tree is None:
            errors.append(f"{prefix} 的口算符号无法构成表达式树")
        elif not isinstance(reference, dict) or reference != tree:
            errors.append(f"{prefix}.expression 必须和符号解析出的树一致")
    else:
        parsed = try_parse_vertical(tokens)
        reference = expr.get("vertical")
        if not isinstance(reference, dict):
            errors.append(f"{prefix}.vertical 必须是对象")
        elif parsed is None or parsed != vertical_record(reference):
            errors.append(f"{prefix}.vertical 必须和 vert 符号结构一致，不能只写一整段算式字符串")
    return errors


def _copy_region(ann: dict[str, Any]) -> dict[str, Any]:
    copied = _base(ann)
    for key in ("role", "reading_order", "column_id", "parent_id"):
        if key in ann:
            copied[key] = ann[key]
    return copied


def _copy_line(ann: dict[str, Any]) -> dict[str, Any]:
    copied = _base(ann)
    for key in ("text", "script", "lang", "reading_order"):
        if key in ann:
            copied[key] = ann[key]
    return copied


def _base(ann: dict[str, Any]) -> dict[str, Any]:
    copied: dict[str, Any] = {
        "id": ann.get("id"),
        "image_id": ann.get("image_id"),
        "category_id": ann.get("category_id"),
        "iscrowd": ann.get("iscrowd", 0),
        "bbox": [float(value) for value in ann["bbox"]],
    }
    if "area" in ann:
        copied["area"] = ann["area"]
    return copied


def _bbox(value: Any) -> bool:
    if not isinstance(value, list) or len(value) != 4:
        return False
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value):
        return False
    return float(value[2]) >= 0 and float(value[3]) >= 0


def _quad(value: Any, width: float, height: float) -> bool:
    if not isinstance(value, list) or len(value) != 8:
        return False
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value):
        return False
    return _inside(value, width, height)


def _polygon(value: Any, width: float, height: float) -> bool:
    if not isinstance(value, list) or len(value) < 6 or len(value) % 2 != 0:
        return False
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value):
        return False
    return _inside(value, width, height)


def _inside(flat: list[Any], width: float, height: float) -> bool:
    for index in range(0, len(flat), 2):
        x = float(flat[index])
        y = float(flat[index + 1])
        if not (0 <= x <= width and 0 <= y <= height):
            return False
    return True


EXAMPLE: dict[str, Any] = {
    "schema": SCHEMA_ID,
    "info": {"description": "最小页面标注示例，几何和文字都是合成的。"},
    "images": [{"id": 1, "file_name": "images/page.png", "width": 32, "height": 32}],
    "categories": [
        {"id": 1, "name": "question"},
        {"id": 2, "name": "printed_line"},
        {"id": 3, "name": "formula"},
    ],
    "annotations": [
        {
            "id": 1,
            "image_id": 1,
            "category_id": 1,
            "bbox": [1, 1, 30, 8],
            "role": "question",
            "reading_order": 1,
            "column_id": 0,
        },
        {
            "id": 2,
            "image_id": 1,
            "category_id": 2,
            "bbox": [1, 12, 20, 8],
            "text": "1+2",
            "script": "printed",
            "lang": "en",
            "reading_order": 1,
        },
    ],
    "pages": [{"image_id": 1, "quad": [2, 2, 30, 3, 29, 30, 3, 28], "shadow": [[20, 24, 31, 24, 31, 31, 20, 31]]}],
    "expressions": [
        {"id": 1, "image_id": 1, "kind": "formula", "tokens": ["1", "+", "2"], "latex": "1+2", "bbox": [1, 22, 16, 8]}
    ],
}
