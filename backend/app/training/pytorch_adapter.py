from __future__ import annotations

import inspect
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn

from app.training.base import Cancelled, TrainContext, TrainResult
from app.training.nets import TaskNet

LINE_POINTS = 8


class PyTorchAdapter:
    id = "pytorch"
    display_name = "PyTorch"
    description = (
        "可在本机 CPU 上训练的小型网络，并把权重导出为 ONNX。"
        "图像任务针对每张图片的主实例。视频复用同一套接口：逐帧检测带跟踪编号，片段分类先把若干帧取平均。"
        "文本用字符嵌入做分类或序列标注。"
        "页面任务复用同一套适配器：预处理、版面、文字和表达式都导出 ONNX。"
    )
    supported_tasks = [
        "detection",
        "segmentation",
        "classification",
        "keypoints",
        "line_detection",
        "video_tracking",
        "video_action",
        "text_classification",
        "sequence_labeling",
        "page_preprocess",
        "layout_analysis",
        "script_recognition",
        "expression_recognition",
    ]
    implemented = True

    def train(self, ctx: TrainContext) -> TrainResult:
        if ctx.task in {"page_preprocess", "layout_analysis", "script_recognition", "expression_recognition"}:
            from app.training.pages import train_page

            return train_page(ctx)
        if ctx.task in {"video_tracking", "video_action", "text_classification", "sequence_labeling"}:
            from app.training.sequences import train_sequence

            return train_sequence(ctx)
        config = _normalize_config(ctx.config)
        torch.manual_seed(config["seed"])
        random.seed(config["seed"])
        np.random.seed(config["seed"])
        ctx.log(
            "有效配置："
            f"epochs={config['epochs']} batch_size={config['batch_size']} "
            f"image_size={config['image_size']} learning_rate={config['learning_rate']}"
        )
        if ctx.task != "classification":
            ctx.log("该示例网络对每张图片学习一个主实例（面积最大，或折线最长）。投影文件仍保留全部实例，供替换成完整训练器。")

        samples, classes = _build_samples(ctx, config["image_size"])
        ctx.log(f"训练样本 {len(samples)} 张，类别 {len(classes)} 个。")
        model = TaskNet(
            ctx.task,
            num_classes=len(classes),
            keypoint_count=samples[0]["keypoint_count"],
            line_points=LINE_POINTS,
        )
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
                loss = _batch_loss(model, batch, ctx.task)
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
            "framework": self.id,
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
            "classes": classes,
            "preprocessing": "将图片转为 RGB，缩放到 image_size，像素除以 255。",
            "limitation": "检测、分割、关键点、折线示例网络每张图片只监督一个主实例。",
            "line_points": LINE_POINTS,
            "keypoint_count": samples[0]["keypoint_count"],
        }
        return TrainResult(onnx_path=onnx_path, metrics={"history": history}, meta=meta)


def _normalize_config(raw: dict[str, Any]) -> dict[str, Any]:
    epochs = int(raw.get("epochs", 4))
    batch_size = int(raw.get("batch_size", 4))
    image_size = int(raw.get("image_size", 96))
    learning_rate = float(raw.get("learning_rate", 0.01))
    seed = int(raw.get("seed", 1))
    if not 1 <= epochs <= 30:
        raise ValueError("epochs 需要在 1 到 30 之间")
    if not 1 <= batch_size <= 32:
        raise ValueError("batch_size 需要在 1 到 32 之间")
    if not 32 <= image_size <= 256:
        raise ValueError("image_size 需要在 32 到 256 之间")
    image_size -= image_size % 8
    if not 1e-6 <= learning_rate <= 1:
        raise ValueError("learning_rate 需要在 0.000001 到 1 之间")
    return {
        "epochs": epochs,
        "batch_size": batch_size,
        "image_size": image_size,
        "learning_rate": learning_rate,
        "seed": seed,
    }


def _build_samples(ctx: TrainContext, image_size: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    images = {image["id"]: image for image in ctx.coco.get("images", [])}
    grouped: dict[Any, list[dict[str, Any]]] = {}
    for ann in ctx.coco.get("annotations", []):
        grouped.setdefault(ann["image_id"], []).append(ann)

    raw: list[dict[str, Any]] = []
    for image_id, anns in grouped.items():
        image = images.get(image_id)
        if image is None:
            continue
        path = ctx.images_dir / str(image["file_name"])
        if not path.is_file():
            ctx.log(f"跳过缺失图片 {image['file_name']}")
            continue
        chosen = _choose_primary(anns, ctx.task)
        if chosen is None:
            continue
        raw.append({"image": image, "ann": chosen, "path": path})

    if not raw:
        raise RuntimeError("投影后没有可用于该任务的训练样本")

    category_ids = sorted({int(item["ann"]["category_id"]) for item in raw})
    names = {int(cat["id"]): str(cat["name"]) for cat in ctx.coco.get("categories", [])}
    classes = [{"index": index, "category_id": cid, "name": names.get(cid, str(cid))} for index, cid in enumerate(category_ids)]
    index_of = {item["category_id"]: item["index"] for item in classes}
    keypoint_count = _keypoint_count(ctx.coco, raw)

    samples: list[dict[str, Any]] = []
    for item in raw:
        image = item["image"]
        ann = item["ann"]
        width = float(image["width"])
        height = float(image["height"])
        tensor = _load_tensor(item["path"], image_size)
        sample: dict[str, Any] = {
            "tensor": tensor,
            "class_index": index_of[int(ann["category_id"])],
            "keypoint_count": keypoint_count,
        }
        if ctx.task == "detection":
            sample["bbox"] = torch.tensor(_normalize_xywh(ann["bbox"], width, height), dtype=torch.float32)
        elif ctx.task == "segmentation":
            sample["mask"] = _rasterize_mask(ann.get("segmentation"), width, height, image_size)
        elif ctx.task == "keypoints":
            sample["keypoints"] = _normalize_keypoints(ann.get("keypoints"), width, height, keypoint_count)
        elif ctx.task == "line_detection":
            sample["polyline"] = _resample_polyline(ann.get("polyline"), width, height, LINE_POINTS)
        samples.append(sample)
    return samples, classes


def _choose_primary(anns: list[dict[str, Any]], task: str) -> dict[str, Any] | None:
    if task == "line_detection":
        ranked = [ann for ann in anns if isinstance(ann.get("polyline"), list)]
        if not ranked:
            return None
        return max(ranked, key=lambda ann: len(ann["polyline"]))
    return max(anns, key=_ann_area)


def _ann_area(ann: dict[str, Any]) -> float:
    if isinstance(ann.get("area"), (int, float)):
        return float(ann["area"])
    bbox = ann.get("bbox")
    if isinstance(bbox, list) and len(bbox) == 4:
        return float(bbox[2]) * float(bbox[3])
    return 0.0


def _keypoint_count(coco: dict[str, Any], raw: list[dict[str, Any]]) -> int:
    counts = []
    for category in coco.get("categories", []):
        keypoints = category.get("keypoints")
        if isinstance(keypoints, list) and keypoints:
            counts.append(len(keypoints))
    for item in raw:
        keypoints = item["ann"].get("keypoints")
        if isinstance(keypoints, list) and keypoints:
            counts.append(len(keypoints) // 3)
    return max(counts) if counts else 17


def _load_tensor(path: Path, image_size: int) -> torch.Tensor:
    image = Image.open(path).convert("RGB").resize((image_size, image_size), Image.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def _normalize_xywh(bbox: list[Any], width: float, height: float) -> list[float]:
    x, y, w, h = [float(v) for v in bbox]
    return [
        min(1.0, max(0.0, (x + w / 2) / width)),
        min(1.0, max(0.0, (y + h / 2) / height)),
        min(1.0, max(0.0, w / width)),
        min(1.0, max(0.0, h / height)),
    ]


def _rasterize_mask(segmentation: Any, width: float, height: float, image_size: int) -> torch.Tensor:
    canvas = Image.new("L", (int(width), int(height)), 0)
    draw = ImageDraw.Draw(canvas)
    if isinstance(segmentation, list):
        for poly in segmentation:
            if isinstance(poly, list) and len(poly) >= 6:
                draw.polygon(list(poly), fill=1)
    resized = canvas.resize((image_size, image_size), Image.NEAREST)
    array = np.asarray(resized, dtype=np.float32)
    array = (array > 0).astype(np.float32)
    return torch.from_numpy(array)


def _normalize_keypoints(keypoints: Any, width: float, height: float, count: int) -> torch.Tensor:
    target = torch.zeros((count, 3), dtype=torch.float32)
    if not isinstance(keypoints, list):
        return target
    for slot in range(min(count, len(keypoints) // 3)):
        x, y, visible = keypoints[slot * 3 : slot * 3 + 3]
        target[slot, 0] = min(1.0, max(0.0, float(x) / width))
        target[slot, 1] = min(1.0, max(0.0, float(y) / height))
        target[slot, 2] = 1.0 if float(visible) > 0 else 0.0
    return target


def _resample_polyline(polyline: Any, width: float, height: float, count: int) -> torch.Tensor:
    if not isinstance(polyline, list) or len(polyline) < 4:
        return torch.zeros((count, 2), dtype=torch.float32)
    points = np.array(polyline, dtype=np.float32).reshape(-1, 2)
    points[:, 0] /= max(width, 1.0)
    points[:, 1] /= max(height, 1.0)
    if len(points) == 1:
        sampled = np.repeat(points, count, axis=0)
    else:
        segment = np.linalg.norm(np.diff(points, axis=0), axis=1)
        distance = np.concatenate([[0.0], np.cumsum(segment)])
        total = float(distance[-1])
        if total < 1e-6:
            sampled = np.repeat(points[:1], count, axis=0)
        else:
            targets = np.linspace(0.0, total, count)
            sampled = np.stack(
                [np.interp(targets, distance, points[:, 0]), np.interp(targets, distance, points[:, 1])],
                axis=1,
            )
    return torch.from_numpy(np.clip(sampled, 0.0, 1.0).astype(np.float32))


def _stack(samples: list[dict[str, Any]], key: str) -> torch.Tensor:
    return torch.stack([sample[key] for sample in samples])


def _batch_loss(model: TaskNet, batch: list[dict[str, Any]], task: str) -> torch.Tensor:
    images = _stack(batch, "tensor")
    labels = torch.tensor([sample["class_index"] for sample in batch], dtype=torch.long)
    outputs = model(images)
    if task == "classification":
        return nn.functional.cross_entropy(outputs, labels)
    logits = outputs[0]
    loss = nn.functional.cross_entropy(logits, labels)
    if task == "detection":
        pred = outputs[1]
        target = _stack(batch, "bbox")
        return loss + nn.functional.l1_loss(pred, target)
    if task == "segmentation":
        pred = outputs[1]
        target = _stack(batch, "mask").unsqueeze(1)
        return loss + nn.functional.binary_cross_entropy_with_logits(pred, target)
    if task == "keypoints":
        pred = outputs[1].view(len(batch), -1, 2)
        target = _stack(batch, "keypoints")
        visible = target[:, :, 2]
        point_loss = (pred - target[:, :, :2]).abs().sum(dim=-1)
        return loss + (point_loss * visible).sum() / visible.sum().clamp(min=1.0)
    pred = outputs[1].view(len(batch), -1, 2)
    target = _stack(batch, "polyline")
    return loss + nn.functional.l1_loss(pred, target)


@torch.no_grad()
def _evaluate(model: TaskNet, samples: list[dict[str, Any]], task: str) -> dict[str, float]:
    model.eval()
    images = _stack(samples, "tensor")
    labels = torch.tensor([sample["class_index"] for sample in samples], dtype=torch.long)
    outputs = model(images)
    logits = outputs if task == "classification" else outputs[0]
    accuracy = float((logits.argmax(dim=-1) == labels).float().mean())
    metrics: dict[str, float] = {"accuracy": round(accuracy, 4)}
    if task == "detection":
        pred = outputs[1]
        target = _stack(samples, "bbox")
        ious = [_box_iou(pred[i].tolist(), target[i].tolist()) for i in range(len(samples))]
        metrics["bbox_iou"] = round(sum(ious) / len(ious), 4)
    elif task == "segmentation":
        pred = torch.sigmoid(outputs[1]) > 0.5
        target = _stack(samples, "mask").unsqueeze(1) > 0.5
        intersection = (pred & target).float().sum(dim=(1, 2, 3))
        union = (pred | target).float().sum(dim=(1, 2, 3)).clamp(min=1)
        metrics["mask_iou"] = round(float((intersection / union).mean()), 4)
    elif task == "keypoints":
        pred = outputs[1].view(len(samples), -1, 2)
        target = _stack(samples, "keypoints")
        visible = target[:, :, 2]
        distance = torch.linalg.norm(pred - target[:, :, :2], dim=-1)
        metrics["keypoint_distance"] = round(float((distance * visible).sum() / visible.sum().clamp(min=1)), 4)
    elif task == "line_detection":
        pred = outputs[1].view(len(samples), -1, 2)
        target = _stack(samples, "polyline")
        metrics["line_distance"] = round(float(torch.linalg.norm(pred - target, dim=-1).mean()), 4)
    return metrics


def _box_iou(pred: list[float], target: list[float]) -> float:
    def to_xyxy(box: list[float]) -> tuple[float, float, float, float]:
        cx, cy, w, h = box
        return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2

    ax1, ay1, ax2, ay2 = to_xyxy(pred)
    bx1, by1, bx2, by2 = to_xyxy(target)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def _export_onnx(model: TaskNet, image_size: int, path: Path) -> None:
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
