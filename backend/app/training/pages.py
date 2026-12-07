"""页面任务的轻量 PyTorch 训练。

网络只负责把合成样例上的契约跑通：页边和阴影、版面槽位、文字行、公式和竖式符号。
指标调用 pages.metrics，不在这里另算一套分数。
"""

from __future__ import annotations

import inspect
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn

from app.pages.metrics import expression_batch_scores, geometry_scores, layout_scores, recognition_scores
from app.pages.schema import EXPR_STEPS, LAYOUT_ROLES, LAYOUT_SLOTS, SCRIPT_LINES, SCRIPT_STEPS
from app.pages.synthetic import BACKGROUND_COLOR, CORNER_COLORS, ROLE_COLORS, SHADOW_COLOR, script_color, token_color
from app.training.base import Cancelled, TrainContext, TrainResult
from app.training.pytorch_adapter import _normalize_config, _normalize_xywh

COLUMN_COUNT = 4
COLOR_SCALE = 48.0


class PagePreprocessNet(nn.Module):
    """用四角色板做软定位，用一维颜色边界找阴影。只服务合成色块。"""

    def __init__(self) -> None:
        super().__init__()
        colors = torch.tensor(CORNER_COLORS, dtype=torch.float32) / 255.0
        self.prototypes = nn.Parameter(colors)
        self.temperature = nn.Parameter(torch.tensor(30.0))
        shadow = torch.tensor(SHADOW_COLOR, dtype=torch.float32) / 255.0
        background = torch.tensor(BACKGROUND_COLOR, dtype=torch.float32) / 255.0
        direction = shadow - background
        scale = 2000.0
        self.register_buffer("shadow_weight", (direction * scale).view(1, 3, 1, 1))
        midpoint = (shadow + background) / 2
        self.register_buffer("shadow_bias", (-(direction * midpoint).sum() * scale).view(1))
        self.shadow_residual = nn.Conv2d(3, 1, 1)
        nn.init.zeros_(self.shadow_residual.weight)
        nn.init.zeros_(self.shadow_residual.bias)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        distance = ((images.unsqueeze(1) - self.prototypes.view(1, 4, 3, 1, 1)) ** 2).sum(dim=2)
        flat = torch.softmax((-distance * self.temperature).flatten(2), dim=-1)
        _, _, height, width = images.shape
        xs = (torch.arange(width, device=images.device, dtype=images.dtype) + 0.5) / width
        ys = (torch.arange(height, device=images.device, dtype=images.dtype) + 0.5) / height
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        x = (flat * grid_x.reshape(1, 1, -1)).sum(dim=-1)
        y = (flat * grid_y.reshape(1, 1, -1)).sum(dim=-1)
        corners = torch.stack((x, y), dim=-1).flatten(1)
        base = nn.functional.conv2d(images, self.shadow_weight, self.shadow_bias)
        return corners, base + 0.01 * self.shadow_residual(images)

    def output_names(self) -> list[str]:
        return ["corners", "shadow"]


class LayoutNet(nn.Module):
    def __init__(self, roles: int, columns: int, slots: int) -> None:
        super().__init__()
        self.slots = slots
        self.role = nn.Linear(6, roles)
        self.column = nn.Linear(6, columns)
        self.box_bias = nn.Parameter(torch.zeros(slots, 4))
        self.order_bias = nn.Parameter(torch.zeros(slots))
        _init_layout_color(self)
        _init_slot_geometry(self.box_bias, self.order_bias, slots)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pooled = nn.functional.adaptive_avg_pool2d(images, (self.slots, 2))
        pooled = pooled.permute(0, 2, 1, 3).flatten(2)
        roles = self.role(pooled)
        boxes = torch.sigmoid(self.box_bias).unsqueeze(0).expand(images.shape[0], -1, -1)
        order = torch.sigmoid(self.order_bias).unsqueeze(0).expand(images.shape[0], -1)
        columns = self.column(pooled)
        return roles, boxes, order, columns

    def output_names(self) -> list[str]:
        return ["role_logits", "bbox", "order", "column_logits"]


class ScriptNet(nn.Module):
    def __init__(self, vocab: int, lines: int, steps: int) -> None:
        super().__init__()
        self.lines = lines
        self.steps = steps
        self.register_buffer("char_weight", torch.zeros(vocab, 3))
        self.register_buffer("char_bias", torch.zeros(vocab))
        self.char_residual = nn.Linear(3, vocab)
        nn.init.zeros_(self.char_residual.weight)
        nn.init.zeros_(self.char_residual.bias)
        self.box_bias = nn.Parameter(torch.zeros(lines, 4))
        _init_slot_geometry(self.box_bias, None, lines)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cells = nn.functional.adaptive_avg_pool2d(images, (self.lines, self.steps))
        flat = cells.permute(0, 2, 3, 1)
        logits = nn.functional.linear(flat, self.char_weight, self.char_bias) + 0.01 * self.char_residual(flat)
        boxes = torch.sigmoid(self.box_bias).unsqueeze(0).expand(images.shape[0], -1, -1)
        return boxes, logits

    def output_names(self) -> list[str]:
        return ["line_bbox", "char_logits"]


class ExpressionNet(nn.Module):
    def __init__(self, vocab: int, steps: int) -> None:
        super().__init__()
        self.steps = steps
        self.register_buffer("token_weight", torch.zeros(vocab, 3))
        self.register_buffer("token_bias", torch.zeros(vocab))
        self.token_residual = nn.Linear(3, vocab)
        nn.init.zeros_(self.token_residual.weight)
        nn.init.zeros_(self.token_residual.bias)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        cells = nn.functional.adaptive_avg_pool2d(images, (1, self.steps)).squeeze(2)
        flat = cells.permute(0, 2, 1)
        return nn.functional.linear(flat, self.token_weight, self.token_bias) + 0.01 * self.token_residual(flat)

    def output_names(self) -> list[str]:
        return ["token_logits"]


def train_page(ctx: TrainContext) -> TrainResult:
    config = _normalize_config(ctx.config)
    torch.manual_seed(config["seed"])
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    ctx.log(
        "有效配置："
        f"epochs={config['epochs']} batch_size={config['batch_size']} "
        f"image_size={config['image_size']} learning_rate={config['learning_rate']}"
    )
    if ctx.task == "page_preprocess":
        samples, meta_extra, model = _preprocess_samples(ctx, config["image_size"])
    elif ctx.task == "layout_analysis":
        samples, meta_extra, model = _layout_samples(ctx, config["image_size"])
    elif ctx.task == "script_recognition":
        samples, meta_extra, model = _script_samples(ctx, config["image_size"])
    elif ctx.task == "expression_recognition":
        samples, meta_extra, model = _expression_samples(ctx, config["image_size"])
    else:
        raise RuntimeError(f"未知页面任务：{ctx.task}")
    ctx.log(f"训练样本 {len(samples)} 张。示例网络是轻量占位，指标按标注契约计算。")
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    history: list[dict[str, float | int]] = []
    order = list(range(len(samples)))
    for epoch in range(1, config["epochs"] + 1):
        if ctx.should_cancel():
            raise Cancelled()
        model.train()
        random.Random(config["seed"] + epoch).shuffle(order)
        losses: list[float] = []
        for start in range(0, len(order), config["batch_size"]):
            batch = [samples[index] for index in order[start : start + config["batch_size"]]]
            optimizer.zero_grad()
            loss = _loss(model, batch, ctx.task)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        metrics = _evaluate(model, samples, ctx.task)
        metrics["epoch"] = epoch
        metrics["epochs"] = config["epochs"]
        metrics["loss"] = round(sum(losses) / max(len(losses), 1), 6)
        history.append(metrics)
        ctx.report_metrics(metrics)
        extra = " ".join(f"{key}={value}" for key, value in metrics.items() if key not in {"epoch", "epochs"})
        ctx.log(f"第 {epoch}/{config['epochs']} 轮 {extra}")
    if ctx.should_cancel():
        raise Cancelled()
    onnx_path = ctx.work_dir / "model.onnx"
    _export_onnx(model, config["image_size"], onnx_path)
    ctx.log(f"已写入 {onnx_path.name}")
    meta = {
        "format": "onnx",
        "opset": 17,
        "task": ctx.task,
        "framework": "pytorch",
        "image_size": config["image_size"],
        "input": {
            "name": "images",
            "layout": "NCHW",
            "dtype": "float32",
            "shape": ["batch", 3, config["image_size"], config["image_size"]],
            "range": [0, 1],
            "color": "RGB",
        },
        "outputs": model.output_names(),
        "preprocessing": "将页面转为 RGB，缩放到 image_size，像素除以 255。",
        **meta_extra,
    }
    return TrainResult(onnx_path=onnx_path, metrics={"history": history}, meta=meta)


def _preprocess_samples(ctx: TrainContext, image_size: int) -> tuple[list[dict[str, Any]], dict[str, Any], nn.Module]:
    images = {image["id"]: image for image in ctx.coco.get("images", [])}
    samples: list[dict[str, Any]] = []
    for page in ctx.coco.get("pages", []):
        image = images.get(page.get("image_id"))
        if image is None:
            continue
        path = ctx.images_dir / str(image["file_name"])
        if not path.is_file():
            ctx.log(f"跳过缺失图片 {image['file_name']}")
            continue
        width = float(image["width"])
        height = float(image["height"])
        quad = [float(value) for value in page["quad"]]
        scaled = _scale_flat(quad, image_size / width, image_size / height)
        shadow = [_scale_flat(list(poly), image_size / width, image_size / height) for poly in page.get("shadow") or []]
        samples.append(
            {
                "tensor": _load_page_tensor(path, image_size),
                "corners": torch.tensor(_normalize_quad(quad, width, height), dtype=torch.float32),
                "shadow": torch.from_numpy(_raster(shadow, image_size, image_size)).float(),
                "quad_px": scaled,
                "shadow_px": shadow,
                "width": image_size,
                "height": image_size,
            }
        )
    if not samples:
        raise RuntimeError("投影后没有页边样本")
    meta = {
        "classes": [],
        "limitation": "示例网络按合成色板定位四角和阴影，用来验证切边和去阴影的标注契约。",
        "corner_order": ["top_left", "top_right", "bottom_right", "bottom_left"],
    }
    return samples, meta, PagePreprocessNet()


def _layout_samples(ctx: TrainContext, image_size: int) -> tuple[list[dict[str, Any]], dict[str, Any], nn.Module]:
    images = {image["id"]: image for image in ctx.coco.get("images", [])}
    grouped: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for ann in ctx.coco.get("annotations", []):
        grouped[ann["image_id"]].append(ann)
    role_index = {role: index for index, role in enumerate(LAYOUT_ROLES)}
    samples: list[dict[str, Any]] = []
    for image_id, anns in grouped.items():
        image = images.get(image_id)
        if image is None:
            continue
        path = ctx.images_dir / str(image["file_name"])
        if not path.is_file():
            continue
        ordered = sorted(anns, key=lambda item: int(item.get("reading_order") or 0))
        width = float(image["width"])
        height = float(image["height"])
        roles, boxes, orders, columns, regions = [], [], [], [], []
        for ann in ordered[:LAYOUT_SLOTS]:
            roles.append(role_index[str(ann["role"])])
            boxes.append(_normalize_xywh(ann["bbox"], width, height))
            orders.append(float(ann["reading_order"]) / LAYOUT_SLOTS)
            columns.append(int(ann["column_id"]))
            regions.append(
                {
                    "bbox": [float(value) for value in ann["bbox"]],
                    "role": ann["role"],
                    "reading_order": int(ann["reading_order"]),
                    "column_id": int(ann["column_id"]),
                }
            )
        extra = [
            {
                "bbox": [float(value) for value in ann["bbox"]],
                "role": ann["role"],
                "reading_order": int(ann["reading_order"]),
                "column_id": int(ann["column_id"]),
            }
            for ann in ordered[LAYOUT_SLOTS:]
        ]
        samples.append(
            {
                "tensor": _load_page_tensor(path, image_size),
                "roles": torch.tensor(roles, dtype=torch.long),
                "boxes": torch.tensor(boxes, dtype=torch.float32),
                "orders": torch.tensor(orders, dtype=torch.float32),
                "columns": torch.tensor(columns, dtype=torch.long),
                "count": len(roles),
                "regions": regions,
                "extra_regions": extra,
                "width": width,
                "height": height,
            }
        )
    if not samples:
        raise RuntimeError("投影后没有版面样本")
    meta = {
        "classes": [{"index": index, "name": role} for index, role in enumerate(LAYOUT_ROLES)],
        "columns": list(range(COLUMN_COUNT)),
        "slots": LAYOUT_SLOTS,
        "limitation": f"示例网络最多监督 {LAYOUT_SLOTS} 个区域槽。投影文件仍保留全部区域。",
    }
    return samples, meta, LayoutNet(len(LAYOUT_ROLES), COLUMN_COUNT, LAYOUT_SLOTS)


def _script_samples(ctx: TrainContext, image_size: int) -> tuple[list[dict[str, Any]], dict[str, Any], nn.Module]:
    images = {image["id"]: image for image in ctx.coco.get("images", [])}
    grouped: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for ann in ctx.coco.get("annotations", []):
        grouped[ann["image_id"]].append(ann)
    charset = sorted({char for anns in grouped.values() for ann in anns for char in str(ann.get("text", ""))})
    vocab = ["<pad>", *charset]
    index = {char: pos for pos, char in enumerate(vocab)}
    samples: list[dict[str, Any]] = []
    for image_id, anns in grouped.items():
        image = images.get(image_id)
        if image is None:
            continue
        path = ctx.images_dir / str(image["file_name"])
        if not path.is_file():
            continue
        ordered = sorted(anns, key=lambda item: (int(item.get("reading_order") or 0), float(item["bbox"][1])))
        width = float(image["width"])
        height = float(image["height"])
        token_rows = []
        boxes = []
        lines = []
        for ann in ordered[:SCRIPT_LINES]:
            text = str(ann["text"])
            ids = [index[char] for char in text][:SCRIPT_STEPS]
            ids.extend([0] * (SCRIPT_STEPS - len(ids)))
            token_rows.append(ids)
            boxes.append(_normalize_xywh(ann["bbox"], width, height))
            lines.append({"text": text, "script": ann.get("script") or "", "bbox": [float(value) for value in ann["bbox"]]})
        extra = [
            {"text": str(ann["text"]), "script": ann.get("script") or "", "bbox": [float(value) for value in ann["bbox"]]}
            for ann in ordered[SCRIPT_LINES:]
        ]
        while len(token_rows) < SCRIPT_LINES:
            token_rows.append([0] * SCRIPT_STEPS)
            boxes.append([0.0, 0.0, 0.0, 0.0])
        samples.append(
            {
                "tensor": _load_page_tensor(path, image_size),
                "tokens": torch.tensor(token_rows, dtype=torch.long),
                "boxes": torch.tensor(boxes, dtype=torch.float32),
                "count": min(len(ordered), SCRIPT_LINES),
                "lines": lines,
                "extra_lines": extra,
                "width": width,
                "height": height,
                "vocab": vocab,
            }
        )
    if not samples:
        raise RuntimeError("投影后没有文本行样本")
    model = ScriptNet(len(vocab), SCRIPT_LINES, SCRIPT_STEPS)
    _init_nearest_color(model.char_weight, model.char_bias, vocab, script_color)
    meta = {
        "classes": [{"index": pos, "name": token} for pos, token in enumerate(vocab)],
        "vocab": vocab,
        "lines": SCRIPT_LINES,
        "steps": SCRIPT_STEPS,
        "limitation": f"示例网络每个页面输出 {SCRIPT_LINES} 行、每行最多 {SCRIPT_STEPS} 个字符。更长的参考文本仍会计入字符错误率。",
    }
    return samples, meta, model


def _expression_samples(ctx: TrainContext, image_size: int) -> tuple[list[dict[str, Any]], dict[str, Any], nn.Module]:
    images = {image["id"]: image for image in ctx.coco.get("images", [])}
    expressions = [expr for expr in ctx.coco.get("expressions", []) if images.get(expr.get("image_id"))]
    if not expressions:
        raise RuntimeError("投影后没有表达式样本")
    vocab_tokens = sorted({token for expr in expressions for token in expr.get("tokens") or []})
    vocab = ["<pad>", *vocab_tokens]
    index = {token: pos for pos, token in enumerate(vocab)}
    samples: list[dict[str, Any]] = []
    for expr in expressions:
        image = images[expr["image_id"]]
        path = ctx.images_dir / str(image["file_name"])
        if not path.is_file():
            ctx.log(f"跳过缺失图片 {image['file_name']}")
            continue
        ids = [index[token] for token in expr["tokens"]][:EXPR_STEPS]
        ids.extend([0] * (EXPR_STEPS - len(ids)))
        samples.append(
            {
                "tensor": _load_page_tensor(path, image_size),
                "tokens": torch.tensor(ids, dtype=torch.long),
                "expr": expr,
                "vocab": vocab,
            }
        )
    if not samples:
        raise RuntimeError("投影后没有表达式样本")
    model = ExpressionNet(len(vocab), EXPR_STEPS)
    _init_nearest_color(model.token_weight, model.token_bias, vocab, token_color)
    meta = {
        "classes": [{"index": pos, "name": token} for pos, token in enumerate(vocab)],
        "vocab": vocab,
        "steps": EXPR_STEPS,
        "limitation": "示例网络按符号格输出序列。公式导出由语法树生成 LaTeX；口算和竖式只比较结构，不判断数值对错。",
    }
    return samples, meta, model


def _loss(model: nn.Module, batch: list[dict[str, Any]], task: str) -> torch.Tensor:
    images = torch.stack([sample["tensor"] for sample in batch])
    if task == "page_preprocess":
        corners, shadow = model(images)
        target = torch.stack([sample["corners"] for sample in batch])
        masks = torch.stack([sample["shadow"] for sample in batch]).unsqueeze(1)
        resized = nn.functional.interpolate(masks, size=shadow.shape[-2:], mode="nearest")
        shadow_loss = nn.functional.binary_cross_entropy_with_logits(shadow, resized)
        return nn.functional.l1_loss(corners, target) + shadow_loss
    if task == "layout_analysis":
        roles, boxes, order, columns = model(images)
        role_loss = []
        box_loss = []
        order_loss = []
        column_loss = []
        for index, sample in enumerate(batch):
            count = int(sample["count"])
            role_loss.append(nn.functional.cross_entropy(roles[index, :count], sample["roles"]))
            box_loss.append(nn.functional.l1_loss(boxes[index, :count], sample["boxes"]))
            order_loss.append(nn.functional.l1_loss(order[index, :count], sample["orders"]))
            column_loss.append(nn.functional.cross_entropy(columns[index, :count], sample["columns"]))
        return sum(role_loss) / len(role_loss) + sum(box_loss) / len(box_loss) + sum(order_loss) / len(order_loss) + sum(column_loss) / len(column_loss)
    if task == "script_recognition":
        boxes, logits = model(images)
        token_losses = []
        box_losses = []
        for index, sample in enumerate(batch):
            count = int(sample["count"])
            token_losses.append(nn.functional.cross_entropy(logits[index, :count].reshape(-1, logits.shape[-1]), sample["tokens"][:count].reshape(-1)))
            if count:
                box_losses.append(nn.functional.l1_loss(boxes[index, :count], sample["boxes"][:count]))
        loss = sum(token_losses) / len(token_losses)
        if box_losses:
            loss = loss + sum(box_losses) / len(box_losses)
        return loss
    logits = model(images)
    target = torch.stack([sample["tokens"] for sample in batch])
    return nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))


@torch.no_grad()
def _evaluate(model: nn.Module, samples: list[dict[str, Any]], task: str) -> dict[str, float]:
    model.eval()
    images = torch.stack([sample["tensor"] for sample in samples])
    if task == "page_preprocess":
        corners, shadow = model(images)
        probability = torch.sigmoid(shadow).cpu().numpy()
        items = []
        for index, sample in enumerate(samples):
            predicted = corners[index].tolist()
            width = float(sample["width"])
            height = float(sample["height"])
            items.append(
                {
                    "gt_quad": sample["quad_px"],
                    "pred_quad": _denormalize_quad(predicted, width, height),
                    "gt_shadow": sample["shadow_px"],
                    "pred_shadow": probability[index, 0],
                    "width": sample["width"],
                    "height": sample["height"],
                }
            )
        return _round_metrics(geometry_scores(items))
    if task == "layout_analysis":
        roles, boxes, order, columns = model(images)
        groups = []
        for index, sample in enumerate(samples):
            count = int(sample["count"])
            predictions = []
            for slot in range(count):
                predictions.append(
                    {
                        "bbox": _xywh_from_cxcywh(boxes[index, slot].tolist(), sample["width"], sample["height"]),
                        "role": LAYOUT_ROLES[int(roles[index, slot].argmax())],
                        "order": float(order[index, slot]),
                        "column": int(columns[index, slot].argmax()),
                    }
                )
            references = list(sample["regions"]) + list(sample["extra_regions"])
            groups.append((references, predictions))
        return _round_metrics(layout_scores(groups))
    if task == "script_recognition":
        boxes, logits = model(images)
        references: list[str] = []
        hypotheses: list[str] = []
        ious: list[float] = []
        printed_refs: list[str] = []
        printed_hyps: list[str] = []
        handwritten_refs: list[str] = []
        handwritten_hyps: list[str] = []
        for index, sample in enumerate(samples):
            vocab = sample["vocab"]
            decoded = [_decode(logits[index, slot].argmax(dim=-1).tolist(), vocab) for slot in range(logits.shape[1])]
            lines = list(sample["lines"]) + list(sample["extra_lines"])
            for line_index, line in enumerate(lines):
                hypothesis = decoded[line_index] if line_index < len(decoded) else ""
                references.append(line["text"])
                hypotheses.append(hypothesis)
                if line_index < boxes.shape[1]:
                    predicted = _xywh_from_cxcywh(boxes[index, line_index].tolist(), sample["width"], sample["height"])
                    ious.append(_iou(predicted, line["bbox"]))
                else:
                    ious.append(0.0)
                if line["script"] == "printed":
                    printed_refs.append(line["text"])
                    printed_hyps.append(hypothesis)
                elif line["script"] == "handwritten":
                    handwritten_refs.append(line["text"])
                    handwritten_hyps.append(hypothesis)
            for extra_index, hypothesis in enumerate(decoded[len(lines) :], start=len(lines)):
                if hypothesis:
                    references.append("")
                    hypotheses.append(hypothesis)
                    ious.append(0.0)
                    _ = extra_index
        scores = recognition_scores(references, hypotheses)
        scores["line_iou"] = sum(ious) / len(ious)
        if printed_refs:
            scores["cer_printed"] = recognition_scores(printed_refs, printed_hyps)["cer"]
        if handwritten_refs:
            scores["cer_handwritten"] = recognition_scores(handwritten_refs, handwritten_hyps)["cer"]
        return _round_metrics(scores)
    logits = model(images)
    formulas = []
    structures = []
    for index, sample in enumerate(samples):
        expr = sample["expr"]
        tokens = _token_ids(logits[index].argmax(dim=-1).tolist(), sample["vocab"])
        kind = str(expr["kind"])
        if kind == "formula":
            formulas.append((list(expr["tokens"]), tokens))
        else:
            reference = expr["expression"] if kind == "arithmetic" else expr["vertical"]
            structures.append((kind, reference, tokens))
    return _round_metrics(expression_batch_scores(formulas, structures))


def _logit(value: float) -> float:
    clipped = min(max(value, 1e-4), 1.0 - 1e-4)
    return math.log(clipped / (1.0 - clipped))


def _init_slot_geometry(box_bias: nn.Parameter, order_bias: nn.Parameter | None, slots: int) -> None:
    with torch.no_grad():
        for slot in range(slots):
            center_y = (slot + 0.5) / slots
            box_bias[slot].copy_(
                torch.tensor([_logit(0.5), _logit(center_y), _logit(1.0), _logit(1.0 / slots)], dtype=torch.float32)
            )
            if order_bias is not None:
                order_bias[slot] = _logit((slot + 1) / slots)


def _init_nearest_color(weight: torch.Tensor, bias: torch.Tensor, labels: list[str], color_of: Any) -> None:
    """把每个符号的权重设成对应色块，空白格对应白色。argmax 就是最近色。"""
    with torch.no_grad():
        for index, label in enumerate(labels):
            if label == "<pad>":
                rgb = torch.tensor([1.0, 1.0, 1.0])
            else:
                rgb = torch.tensor(color_of(label), dtype=torch.float32) / 255.0
            weight[index].copy_(rgb * COLOR_SCALE)
            bias[index] = -0.5 * COLOR_SCALE * float(torch.dot(rgb, rgb))


def _init_layout_color(model: LayoutNet) -> None:
    with torch.no_grad():
        model.role.weight.zero_()
        model.role.bias.fill_(-20.0)
        for index, role in enumerate(LAYOUT_ROLES):
            color = ROLE_COLORS.get(role)
            if color is None:
                continue
            rgb = torch.tensor(color, dtype=torch.float32) / 255.0
            for channel, value in enumerate(rgb.tolist()):
                model.role.weight[index, channel * 2] = value * COLOR_SCALE
                model.role.weight[index, channel * 2 + 1] = value * COLOR_SCALE
            model.role.bias[index] = -0.5 * COLOR_SCALE * float(torch.dot(rgb, rgb))
        model.column.weight.zero_()
        model.column.bias.zero_()
        model.column.weight[0, 1] = 1.0
        model.column.weight[0, 3] = 1.0
        model.column.weight[0, 5] = 1.0
        model.column.weight[0, 0] = -1.0
        model.column.weight[0, 2] = -1.0
        model.column.weight[0, 4] = -1.0
        model.column.weight[1].copy_(-model.column.weight[0])
        if int(model.column.bias.shape[0]) > 2:
            model.column.bias[2:] = -8.0


def _decode(ids: list[int], vocab: list[str]) -> str:
    return "".join(_token_ids(ids, vocab))


def _token_ids(ids: list[int], vocab: list[str]) -> list[str]:
    return [vocab[item] for item in ids if 0 < item < len(vocab)]


def _load_page_tensor(path: Path, image_size: int) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    if image.size != (image_size, image_size):
        image = image.resize((image_size, image_size), Image.NEAREST)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def _normalize_quad(quad: list[float], width: float, height: float) -> list[float]:
    normalized = []
    for index, value in enumerate(quad):
        limit = width if index % 2 == 0 else height
        normalized.append(min(1.0, max(0.0, float(value) / max(limit, 1.0))))
    return normalized


def _denormalize_quad(quad: list[float], width: float, height: float) -> list[float]:
    values = []
    for index, value in enumerate(quad):
        limit = width if index % 2 == 0 else height
        values.append(float(value) * limit)
    return values


def _scale_flat(flat: list[float], scale_x: float, scale_y: float) -> list[float]:
    scaled = []
    for index, value in enumerate(flat):
        scaled.append(float(value) * (scale_x if index % 2 == 0 else scale_y))
    return scaled


def _raster(polygons: list[list[float]], width: int, height: int) -> np.ndarray:
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    for polygon in polygons:
        if len(polygon) >= 6:
            draw.polygon(polygon, fill=1)
    return np.asarray(canvas, dtype=np.float32)


def _xywh_from_cxcywh(box: list[float], width: float, height: float) -> list[float]:
    cx, cy, bw, bh = [float(value) for value in box]
    pixel_w = bw * width
    pixel_h = bh * height
    return [cx * width - pixel_w / 2.0, cy * height - pixel_h / 2.0, pixel_w, pixel_h]


def _iou(left: list[float], right: list[float]) -> float:
    from app.pages.metrics import iou_xywh

    return iou_xywh(left, right)


def _round_metrics(metrics: dict[str, float]) -> dict[str, float]:
    return {key: round(float(value), 4) for key, value in metrics.items()}


def _export_onnx(model: nn.Module, image_size: int, path: Path) -> None:
    model.eval()
    dummy = torch.zeros(1, 3, image_size, image_size)
    output_names = model.output_names()
    dynamic_axes = {"images": {0: "batch"}}
    for name in output_names:
        dynamic_axes[name] = {0: "batch"}
    kwargs: dict[str, Any] = {
        "input_names": ["images"],
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
        "opset_version": 17,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    torch.onnx.export(model, dummy, str(path), **kwargs)
