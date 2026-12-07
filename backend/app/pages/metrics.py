"""识别和结构指标。

这些函数只比较预测和标注是否一致。字符错误率、词错误率、语法树和竖式结构都在这里计算。
不判断口算是否算对，也不把检测 mAP、教师接受率或知识掌握度混进来。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


class ParseError(ValueError):
    """符号序列不符合约定的语法。"""


def levenshtein(left: list[Any], right: list[Any]) -> int:
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for index, item in enumerate(left, start=1):
        current = [index]
        for other_index, other in enumerate(right, start=1):
            cost = 0 if item == other else 1
            current.append(min(current[-1] + 1, previous[other_index] + 1, previous[other_index - 1] + cost))
        previous = current
    return previous[-1]


def error_rate(references: list[list[Any]], hypotheses: list[list[Any]]) -> float:
    if len(references) != len(hypotheses) or not references:
        raise ValueError("参考序列和预测序列要一一对应，并且不能为空")
    distance = 0
    denominator = 0
    for reference, hypothesis in zip(references, hypotheses):
        distance += levenshtein(list(reference), list(hypothesis))
        denominator += max(len(reference), 1)
    return distance / denominator


def tokenize_words(text: str) -> list[str]:
    """英文和数字按连续字母数字成词，中文和其他符号各算一个词元。"""
    tokens: list[str] = []
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            tokens.append("".join(buffer))
            buffer.clear()

    for char in text:
        if char.isspace():
            flush()
            continue
        if char.isascii() and char.isalnum():
            buffer.append(char)
            continue
        flush()
        tokens.append(char)
    flush()
    return tokens


def character_error_rate(references: list[str], hypotheses: list[str]) -> float:
    return error_rate([list(text) for text in references], [list(text) for text in hypotheses])


def word_error_rate(references: list[str], hypotheses: list[str]) -> float:
    return error_rate([tokenize_words(text) for text in references], [tokenize_words(text) for text in hypotheses])


def recognition_scores(references: list[str], hypotheses: list[str]) -> dict[str, float]:
    return {
        "cer": character_error_rate(references, hypotheses),
        "wer": word_error_rate(references, hypotheses),
    }


def _parse(tokens: list[str], *, allow_frac: bool) -> dict[str, Any]:
    if not isinstance(tokens, list) or not tokens:
        raise ParseError("符号序列为空")
    if not all(isinstance(token, str) and token.strip() and token == token.strip() and " " not in token for token in tokens):
        raise ParseError("每个符号都必须是不含空白的字符串")
    pos = 0

    def peek() -> str:
        return tokens[pos] if pos < len(tokens) else ""

    def eat(expected: str | None = None) -> str:
        nonlocal pos
        token = peek()
        if not token:
            raise ParseError("符号序列提前结束")
        if expected is not None and token != expected:
            raise ParseError(f"期望 {expected}，得到 {token}")
        pos += 1
        return token

    def parse_eq() -> dict[str, Any]:
        node = parse_sum()
        while peek() == "=":
            eat("=")
            node = {"op": "=", "args": [node, parse_sum()]}
        return node

    def parse_sum() -> dict[str, Any]:
        node = parse_term()
        while peek() in {"+", "-"}:
            op = eat()
            node = {"op": op, "args": [node, parse_term()]}
        return node

    def parse_term() -> dict[str, Any]:
        node = parse_factor()
        while peek() in {"*", "/", "times"}:
            op = eat()
            node = {"op": "*" if op == "times" else op, "args": [node, parse_factor()]}
        return node

    def parse_factor() -> dict[str, Any]:
        token = peek()
        if token in {"vert", "#"}:
            raise ParseError("公式和口算里不能出现竖式符号")
        if token == "frac":
            if not allow_frac:
                raise ParseError("口算表达式不使用分式")
            eat("frac")
            eat("{")
            numerator = parse_eq()
            eat("}")
            eat("{")
            denominator = parse_eq()
            eat("}")
            return {"op": "frac", "args": [numerator, denominator]}
        if token == "(":
            eat("(")
            node = parse_eq()
            eat(")")
            return node
        if token.isdigit():
            eat()
            return {"num": token}
        raise ParseError(f"无法解析符号 {token or '结束'}")

    tree = parse_eq()
    if pos != len(tokens):
        raise ParseError("还有未使用的符号")
    return tree


def parse_formula(tokens: list[str]) -> dict[str, Any]:
    return _parse(tokens, allow_frac=True)


def parse_arithmetic(tokens: list[str]) -> dict[str, Any]:
    return _parse(tokens, allow_frac=False)


def parse_vertical(tokens: list[str]) -> dict[str, Any]:
    """竖式必须是 vert、运算符、数字组，组与组之间用 # 分开。最后一组是结果。"""
    if not isinstance(tokens, list) or len(tokens) < 5 or tokens[0] != "vert":
        raise ParseError("竖式要以 vert 开头")
    if not all(isinstance(token, str) for token in tokens):
        raise ParseError("竖式符号必须是字符串")
    operator = tokens[1]
    if operator not in {"+", "-", "*", "/"}:
        raise ParseError("竖式运算符不合法")
    groups: list[list[str]] = []
    current: list[str] = []
    for token in tokens[2:]:
        if token == "#":
            if not current:
                raise ParseError("竖式分组不能为空")
            groups.append(current)
            current = []
            continue
        if not token.isdigit():
            raise ParseError("竖式分组里只能是数字")
        current.append(token)
    if not current:
        raise ParseError("竖式缺少结果")
    groups.append(current)
    if len(groups) < 2:
        raise ParseError("竖式至少要有一个操作数和结果")
    return {
        "operator": operator,
        "operands": ["".join(group) for group in groups[:-1]],
        "result": "".join(groups[-1]),
    }


def try_parse_formula(tokens: list[str]) -> dict[str, Any] | None:
    try:
        return parse_formula(tokens)
    except ParseError:
        return None


def try_parse_arithmetic(tokens: list[str]) -> dict[str, Any] | None:
    try:
        return parse_arithmetic(tokens)
    except ParseError:
        return None


def try_parse_vertical(tokens: list[str]) -> dict[str, Any] | None:
    try:
        return parse_vertical(tokens)
    except ParseError:
        return None


def latex_of(tree: dict[str, Any]) -> str:
    """由语法树导出 LaTeX。乘号写作 \\times，分式写作 \\frac。不额外插入括号。"""
    if "num" in tree and "op" not in tree:
        return str(tree["num"])
    op = str(tree.get("op", ""))
    args = tree.get("args")
    if not isinstance(args, list) or not args:
        raise ParseError("语法树缺少参数")
    if op == "frac":
        if len(args) != 2:
            raise ParseError("分式需要分子和分母")
        return f"\\frac{{{latex_of(args[0])}}}{{{latex_of(args[1])}}}"
    symbol = {"*": "\\times", "/": "/", "=": "=", "+": "+", "-": "-"}.get(op)
    if symbol is None:
        raise ParseError(f"无法导出 {op}")
    return symbol.join(latex_of(arg) for arg in args)


def compact_latex(text: str) -> str:
    return "".join(str(text).split())


def formula_tree_equal(reference_tokens: list[str], hypothesis: list[str]) -> bool:
    reference = try_parse_formula(reference_tokens)
    predicted = try_parse_formula(hypothesis)
    return reference is not None and predicted is not None and reference == predicted


def arithmetic_tree_equal(reference: dict[str, Any], hypothesis: list[str]) -> bool:
    predicted = try_parse_arithmetic(hypothesis)
    return predicted is not None and predicted == reference


def vertical_record(reference: dict[str, Any]) -> dict[str, Any]:
    operands = reference.get("operands")
    return {
        "operator": reference.get("operator"),
        "operands": [str(item) for item in operands] if isinstance(operands, list) else [],
        "result": str(reference.get("result", "")),
    }


def vertical_structure_equal(reference: dict[str, Any], hypothesis: list[str]) -> bool:
    predicted = try_parse_vertical(hypothesis)
    return predicted is not None and predicted == vertical_record(reference)


def expression_batch_scores(
    formulas: list[tuple[list[str], list[str]]],
    structures: list[tuple[str, dict[str, Any], list[str]]],
) -> dict[str, float]:
    """formulas 是 (参考符号, 预测符号)。structures 是 (kind, 参考结构, 预测符号)。"""
    scores: dict[str, float] = {}
    if formulas:
        scores["formula_token_error"] = error_rate([list(ref) for ref, _ in formulas], [list(hyp) for _, hyp in formulas])
        flags = [formula_tree_equal(ref, hyp) for ref, hyp in formulas]
        scores["formula_structure"] = sum(1.0 for item in flags if item) / len(flags)
    if structures:
        matched: list[bool] = []
        for kind, reference, hypothesis in structures:
            if kind == "arithmetic":
                matched.append(arithmetic_tree_equal(reference, hypothesis))
            elif kind == "vertical":
                matched.append(vertical_structure_equal(reference, hypothesis))
            else:
                matched.append(False)
        scores["expr_structure"] = sum(1.0 for item in matched if item) / len(matched)
    return scores


def iou_xywh(left: list[float], right: list[float]) -> float:
    ax, ay, aw, ah = [float(value) for value in left]
    bx, by, bw, bh = [float(value) for value in right]
    if min(aw, ah, bw, bh) <= 0:
        return 0.0
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    if union <= 0:
        return 0.0
    return inter / union


def _as_points(flat: list[float]) -> list[tuple[float, float]]:
    return [(float(flat[index]), float(flat[index + 1])) for index in range(0, len(flat) - 1, 2)]


def _raster(polygons: list[list[float]], width: int, height: int) -> np.ndarray:
    canvas = Image.new("L", (max(width, 1), max(height, 1)), 0)
    draw = ImageDraw.Draw(canvas)
    for polygon in polygons:
        if isinstance(polygon, list) and len(polygon) >= 6:
            draw.polygon(_as_points(polygon), fill=1)
    return np.asarray(canvas, dtype=np.uint8) > 0


def polygon_iou(left: list[float], right: list[float], width: int, height: int) -> float:
    mask_left = _raster([left], width, height)
    mask_right = _raster([right], width, height)
    inter = int(np.logical_and(mask_left, mask_right).sum())
    union = int(np.logical_or(mask_left, mask_right).sum())
    if union == 0:
        return 1.0
    return inter / union


def corner_distance(reference: list[float], predicted: list[float], width: float, height: float) -> float:
    if len(reference) != 8 or len(predicted) != 8:
        return 1.0
    total = 0.0
    for index in range(4):
        dx = (float(predicted[index * 2]) - float(reference[index * 2])) / max(float(width), 1.0)
        dy = (float(predicted[index * 2 + 1]) - float(reference[index * 2 + 1])) / max(float(height), 1.0)
        total += math.hypot(dx, dy)
    return total / 4.0


def _resize_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    array = np.asarray(mask)
    if array.ndim == 3:
        array = array[0]
    binary = (array > 0.5).astype(np.uint8) * 255
    image = Image.fromarray(binary, mode="L").resize((max(width, 1), max(height, 1)), Image.NEAREST)
    return np.asarray(image) > 0


def shadow_iou(polygons: list[list[float]] | None, predicted: np.ndarray, width: int, height: int) -> float:
    reference = _raster(list(polygons or []), width, height)
    mask = _resize_mask(predicted, width, height)
    if int(reference.sum()) == 0:
        return 1.0 if int(mask.sum()) == 0 else 0.0
    inter = int(np.logical_and(reference, mask).sum())
    union = int(np.logical_or(reference, mask).sum())
    if union == 0:
        return 0.0
    return inter / union


def geometry_scores(items: list[dict[str, Any]]) -> dict[str, float]:
    if not items:
        raise ValueError("没有页面几何样本")
    corners: list[float] = []
    pages: list[float] = []
    shadows: list[float] = []
    for item in items:
        width = int(item["width"])
        height = int(item["height"])
        corners.append(corner_distance(item["gt_quad"], item["pred_quad"], width, height))
        pages.append(polygon_iou(item["gt_quad"], item["pred_quad"], width, height))
        shadows.append(shadow_iou(item.get("gt_shadow"), item["pred_shadow"], width, height))
    return {
        "corner_error": sum(corners) / len(corners),
        "page_iou": sum(pages) / len(pages),
        "shadow_iou": sum(shadows) / len(shadows),
    }


def _bbox(item: dict[str, Any]) -> list[float]:
    box = item.get("bbox")
    if not isinstance(box, list) or len(box) != 4:
        return [0.0, 0.0, 0.0, 0.0]
    return [float(value) for value in box]


def _order(item: dict[str, Any]) -> float | None:
    value = item.get("order", item.get("reading_order"))
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _column(item: dict[str, Any]) -> int | None:
    if "column" in item:
        value = item.get("column")
    else:
        value = item.get("column_id")
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _greedy_matches(references: list[dict[str, Any]], predictions: list[dict[str, Any]]) -> list[tuple[int, int, float]]:
    pairs: list[tuple[float, int, int]] = []
    for ref_index, reference in enumerate(references):
        for pred_index, prediction in enumerate(predictions):
            pairs.append((iou_xywh(_bbox(reference), _bbox(prediction)), ref_index, pred_index))
    pairs.sort(reverse=True)
    used_ref: set[int] = set()
    used_pred: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for score, ref_index, pred_index in pairs:
        if score <= 0 or ref_index in used_ref or pred_index in used_pred:
            continue
        used_ref.add(ref_index)
        used_pred.add(pred_index)
        matches.append((ref_index, pred_index, score))
    return matches


def layout_scores(groups: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]]) -> dict[str, float]:
    """按贪心 IoU 配对后计算角色 F1、阅读顺序、栏号和区域重叠。不是检测 mAP。"""
    true_positive = 0
    false_positive = 0
    false_negative = 0
    order_hit = 0
    order_total = 0
    column_hit = 0
    column_total = 0
    overlap = 0.0
    region_count = 0
    for references, predictions in groups:
        matches = _greedy_matches(references, predictions)
        matched = {ref_index: (pred_index, score) for ref_index, pred_index, score in matches}
        correct_predictions: set[int] = set()
        for ref_index, reference in enumerate(references):
            region_count += 1
            hit = matched.get(ref_index)
            overlap += 0.0 if hit is None else hit[1]
            role_ok = hit is not None and predictions[hit[0]].get("role") == reference.get("role")
            if role_ok and hit is not None:
                true_positive += 1
                correct_predictions.add(hit[0])
            else:
                false_negative += 1
            column = _column(reference)
            if column is not None:
                column_total += 1
                if hit is not None and _column(predictions[hit[0]]) == column:
                    column_hit += 1
        for pred_index in range(len(predictions)):
            if pred_index not in correct_predictions:
                false_positive += 1
        for left in range(len(references)):
            for right in range(left + 1, len(references)):
                left_order = _order(references[left])
                right_order = _order(references[right])
                if left_order is None or right_order is None or left_order == right_order:
                    continue
                order_total += 1
                if left not in matched or right not in matched:
                    continue
                predicted_left = _order(predictions[matched[left][0]])
                predicted_right = _order(predictions[matched[right][0]])
                if predicted_left is None or predicted_right is None or predicted_left == predicted_right:
                    continue
                if (left_order < right_order) == (predicted_left < predicted_right):
                    order_hit += 1
    f1_denominator = 2 * true_positive + false_positive + false_negative
    return {
        "role_f1": 1.0 if f1_denominator == 0 else (2 * true_positive) / f1_denominator,
        "order_accuracy": 1.0 if order_total == 0 else order_hit / order_total,
        "column_accuracy": 1.0 if column_total == 0 else column_hit / column_total,
        "region_iou": 1.0 if region_count == 0 else overlap / region_count,
    }
