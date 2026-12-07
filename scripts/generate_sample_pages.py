#!/usr/bin/env python3
"""生成合成页面示例。

字形是色块，不是扫描件，也不是真实学生书写。运行后覆盖 sample_data/page_mini。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.pages.metrics import latex_of, parse_arithmetic, parse_formula, parse_vertical
from app.pages.schema import EXPR_STEPS, LAYOUT_SLOTS, SCRIPT_LINES, SCRIPT_STEPS, SCHEMA_ID, validate_page
from app.pages.synthetic import (
    BACKGROUND_COLOR,
    CORNER_COLORS,
    PAGE_COLOR,
    ROLE_COLORS,
    SCRIPT_CHARS,
    SHADOW_COLOR,
    script_color,
    token_color,
)

SIZE = 96
OUT = ROOT / "sample_data" / "page_mini"


def main() -> None:
    _assert_colors()
    if OUT.exists():
        for path in OUT.rglob("*"):
            if path.is_file():
                path.unlink()
    image_dir = OUT / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    images: list[dict] = []
    annotations: list[dict] = []
    pages: list[dict] = []
    expressions: list[dict] = []
    _write_prep(image_dir, images, pages)
    _write_layout(image_dir, images, annotations)
    _write_script(image_dir, images, annotations)
    _write_expressions(image_dir, images, expressions)
    document = {
        "schema": SCHEMA_ID,
        "info": {
            "description": "合成教育页面。页边、色块区域和色块字形都是程序画的，用来核对标注和指标，不是真实学生材料。",
            "glyph": "文字和公式符号是纯色块。手写样本与印刷样本使用同一色块，script 字段区分二者。",
        },
        "images": images,
        "categories": [
            {"id": 1, "name": "question"},
            {"id": 2, "name": "answer"},
            {"id": 3, "name": "column"},
            {"id": 4, "name": "answer_sheet"},
            {"id": 5, "name": "printed_line"},
            {"id": 6, "name": "handwritten_line"},
            {"id": 7, "name": "formula"},
            {"id": 8, "name": "arithmetic"},
            {"id": 9, "name": "vertical"},
        ],
        "annotations": annotations,
        "pages": pages,
        "expressions": expressions,
    }
    errors = validate_page(document)
    if errors:
        raise SystemExit("；".join(errors))
    (OUT / "annotations.json").write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUT} images={len(images)} annotations={len(annotations)} pages={len(pages)} expressions={len(expressions)}")


def _write_prep(image_dir: Path, images: list[dict], pages: list[dict]) -> None:
    for index in range(4):
        image = Image.new("RGB", (SIZE, SIZE), BACKGROUND_COLOR)
        draw = ImageDraw.Draw(image)
        shift = index * 3
        quad = [10 + shift, 12 + index, 86 - index, 14, 82 - index, 84 - index, 12, 80 - index]
        draw.polygon(quad, fill=PAGE_COLOR)
        shadow = [58 + index, 52, 95, 48 + index, 95, 95, 54, 95]
        draw.polygon(shadow, fill=SHADOW_COLOR)
        for point, color in zip(range(4), CORNER_COLORS):
            x, y = quad[point * 2], quad[point * 2 + 1]
            draw.rectangle([x - 2, y - 2, x + 2, y + 2], fill=color)
        name = f"prep_{index}.png"
        image.save(image_dir / name)
        image_id = index + 1
        images.append({"id": image_id, "file_name": f"images/{name}", "width": SIZE, "height": SIZE})
        pages.append({"image_id": image_id, "quad": quad, "shadow": [shadow]})


def _write_layout(image_dir: Path, images: list[dict], annotations: list[dict]) -> None:
    roles = ["question", "answer", "column", "answer_sheet"]
    if len(roles) != LAYOUT_SLOTS:
        raise SystemExit("版面示例槽位数不一致")
    role_category = {"question": 1, "answer": 2, "column": 3, "answer_sheet": 4}
    for index in range(4):
        image = Image.new("RGB", (SIZE, SIZE), (250, 250, 250))
        draw = ImageDraw.Draw(image)
        rotated = roles[index:] + roles[:index]
        ids: dict[str, int] = {}
        image_id = 10 + index
        band = SIZE // LAYOUT_SLOTS
        for band_index, role in enumerate(rotated):
            y0 = band_index * band
            draw.rectangle([0, y0, SIZE - 1, y0 + band - 1], fill=ROLE_COLORS[role])
            column = (band_index + index) % 2
            if column == 0:
                draw.rectangle([0, y0, SIZE // 2 - 1, y0 + band - 1], fill=(0, 0, 0))
                draw.rectangle([SIZE // 2, y0, SIZE - 1, y0 + band - 1], fill=ROLE_COLORS[role])
            else:
                draw.rectangle([SIZE // 2, y0, SIZE - 1, y0 + band - 1], fill=(0, 0, 0))
            ann_id = 1000 + index * 10 + band_index
            ids[role] = ann_id
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": role_category[role],
                    "bbox": [0, y0, SIZE, band],
                    "area": SIZE * band,
                    "iscrowd": 0,
                    "role": role,
                    "reading_order": band_index + 1,
                    "column_id": column,
                }
            )
        for ann in annotations:
            if ann["image_id"] == image_id and ann["role"] == "answer":
                ann["parent_id"] = ids["question"]
        name = f"layout_{index}.png"
        image.save(image_dir / name)
        images.append({"id": image_id, "file_name": f"images/{name}", "width": SIZE, "height": SIZE})


def _write_script(image_dir: Path, images: list[dict], annotations: list[dict]) -> None:
    rows = [
        ("printed", [("AB+12", "en"), ("中文", "zh")]),
        ("handwritten", [("10=10", "en"), ("人数", "zh")]),
        ("printed", [("B2", "en"), ("文数", "zh")]),
        ("handwritten", [("A0", "en"), ("中人", "zh")]),
    ]
    if any(len(lines) != SCRIPT_LINES for _, lines in rows):
        raise SystemExit("文本示例行数不一致")
    for index, (script, lines) in enumerate(rows):
        image = Image.new("RGB", (SIZE, SIZE), (255, 255, 255))
        draw = ImageDraw.Draw(image)
        image_id = 20 + index
        band = SIZE // SCRIPT_LINES
        cell = SIZE // SCRIPT_STEPS
        for line_index, (text, lang) in enumerate(lines):
            if len(text) > SCRIPT_STEPS:
                raise SystemExit(f"文本超过示例网络长度：{text}")
            y0 = line_index * band
            for char_index, char in enumerate(text):
                x0 = char_index * cell
                draw.rectangle([x0, y0, x0 + cell - 1, y0 + band - 1], fill=script_color(char))
            annotations.append(
                {
                    "id": 2000 + index * 10 + line_index,
                    "image_id": image_id,
                    "category_id": 5 if script == "printed" else 6,
                    "bbox": [0, y0, SIZE, band],
                    "area": SIZE * band,
                    "iscrowd": 0,
                    "text": text,
                    "script": script,
                    "lang": lang,
                    "reading_order": line_index + 1,
                }
            )
        name = f"script_{index}.png"
        image.save(image_dir / name)
        images.append({"id": image_id, "file_name": f"images/{name}", "width": SIZE, "height": SIZE})


def _write_expressions(image_dir: Path, images: list[dict], expressions: list[dict]) -> None:
    specs = [
        ("formula", ["1", "+", "2"], None, None),
        ("formula", ["frac", "{", "1", "}", "{", "2", "}"], None, None),
        ("arithmetic", ["3", "+", "4"], {"op": "+", "args": [{"num": "3"}, {"num": "4"}]}, None),
        (
            "vertical",
            ["vert", "+", "1", "2", "#", "3", "4", "#", "4", "6"],
            None,
            {"operator": "+", "operands": ["12", "34"], "result": "46"},
        ),
    ]
    for index, (kind, tokens, tree, vertical) in enumerate(specs):
        if len(tokens) > EXPR_STEPS:
            raise SystemExit("表达式超过示例网络长度")
        if kind == "formula":
            parsed = parse_formula(tokens)
            latex = latex_of(parsed)
        elif kind == "arithmetic":
            parsed = parse_arithmetic(tokens)
            if parsed != tree:
                raise SystemExit("口算树和符号不一致")
            latex = ""
        else:
            parsed_vertical = parse_vertical(tokens)
            if parsed_vertical != vertical:
                raise SystemExit("竖式结构和符号不一致")
            latex = ""
        image = Image.new("RGB", (SIZE, SIZE), (255, 255, 255))
        draw = ImageDraw.Draw(image)
        cell = SIZE // EXPR_STEPS
        for token_index, token in enumerate(tokens):
            x0 = token_index * cell
            draw.rectangle([x0, 0, x0 + cell - 1, SIZE - 1], fill=token_color(token))
        name = f"expr_{index}.png"
        image.save(image_dir / name)
        image_id = 30 + index
        images.append({"id": image_id, "file_name": f"images/{name}", "width": SIZE, "height": SIZE})
        expr = {
            "id": 3000 + index,
            "image_id": image_id,
            "kind": kind,
            "tokens": tokens,
            "bbox": [0, 0, cell * len(tokens), SIZE],
        }
        if kind == "formula":
            expr["latex"] = latex
        elif kind == "arithmetic":
            expr["expression"] = tree
        else:
            expr["vertical"] = vertical
        expressions.append(expr)


def _assert_colors() -> None:
    script = [script_color(char) for char in SCRIPT_CHARS]
    if len(set(script)) != len(script):
        raise SystemExit("文字色块重复")
    tokens = ["1", "+", "2", "frac", "{", "}", "3", "4", "vert", "#", "6"]
    colors = [token_color(token) for token in tokens]
    if len(set(colors)) != len(tokens):
        raise SystemExit(f"符号色块重复：{list(zip(tokens, colors))}")
    if any(sum(color) > 680 for color in script + colors):
        raise SystemExit("色块太接近白色")


if __name__ == "__main__":
    main()
