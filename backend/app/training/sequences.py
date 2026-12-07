"""视频和文本训练。

走同一个 PyTorch 适配器和 TrainContext，不另起训练进程或框架。
视频帧优先读 frames/<视频名>/000.png；没有帧图时，本机有 ffmpeg 才抽帧。
文本按字符建模，和 JSONL 的 labels、spans 对齐。
"""

from __future__ import annotations

import inspect
import random
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn

from app.training.base import Cancelled, TrainContext, TrainResult
from app.training.nets import FrameTrackNet, TaskNet, TextNet
from app.training.pytorch_adapter import _box_iou, _export_onnx, _normalize_config, _normalize_xywh

CLIP_FRAMES = 4


def train_sequence(ctx: TrainContext) -> TrainResult:
    if ctx.task in {"video_tracking", "video_action"}:
        return _train_video(ctx)
    if ctx.task in {"text_classification", "sequence_labeling"}:
        return _train_text(ctx)
    raise RuntimeError(f"没有序列训练实现：{ctx.task}")


def _train_video(ctx: TrainContext) -> TrainResult:
    config = _normalize_config(ctx.config)
    _seed(config["seed"])
    document = ctx.document or {}
    if ctx.task == "video_tracking":
        samples, classes, tracks = _tracking_samples(ctx, document, config["image_size"])
        ctx.log(f"逐帧样本 {len(samples)} 张，类别 {len(classes)} 个，跟踪编号 {len(tracks)} 个。")
        ctx.log("同一帧有多个框时，只监督面积最大的一个。跟踪编号来自标注里的 track_id。")
        model: nn.Module = FrameTrackNet(num_classes=len(classes), num_tracks=len(tracks))
    else:
        samples, classes = _action_samples(ctx, document, config["image_size"])
        ctx.log(f"片段样本 {len(samples)} 个，类别 {len(classes)} 个。片段内最多 {CLIP_FRAMES} 帧取平均后再分类。")
        model = TaskNet("classification", num_classes=len(classes))
    history = _fit(ctx, model, samples, config, _video_loss if ctx.task == "video_tracking" else _classify_loss, _video_eval if ctx.task == "video_tracking" else _classify_eval)
    onnx_path = ctx.work_dir / "model.onnx"
    _export_onnx(model, config["image_size"], onnx_path)  # type: ignore[arg-type]
    ctx.log(f"已写入 {onnx_path.name}")
    outputs = ["logits", "bbox", "track_logits"] if ctx.task == "video_tracking" else ["logits"]
    meta = _vision_meta(ctx.task, config["image_size"], classes, outputs)
    if ctx.task == "video_tracking":
        meta["tracks"] = tracks
        meta["limitation"] = "示例网络每帧只监督一个主框，并同时预测跟踪编号。"
    else:
        meta["limitation"] = f"示例网络把片段中最多 {CLIP_FRAMES} 帧取平均，再做分类。"
    return TrainResult(onnx_path=onnx_path, metrics={"history": history}, meta=meta)


def _train_text(ctx: TrainContext) -> TrainResult:
    config = _normalize_config({**ctx.config, "image_size": 64})
    max_len = _max_len(ctx.config)
    _seed(config["seed"])
    documents = list((ctx.document or {}).get("documents") or [])
    if ctx.task == "text_classification":
        raw, classes = _classification_rows(documents)
        ctx.log(f"文档 {len(raw)} 篇，类别 {len(classes)} 个，序列长度 {max_len}。多个 labels 时取第一个。")
    else:
        raw, classes = _span_rows(documents, max_len)
        ctx.log(f"文档 {len(raw)} 篇，片段标签 {len(classes)} 个，序列长度 {max_len}。按字符标注。")
    vocab = _vocab(raw)
    samples = [_encode_text(row, vocab, max_len, ctx.task) for row in raw]
    if ctx.task == "sequence_labeling":
        samples = _prepare_text_samples(samples, ctx.task)
    num_tags = len(samples[0]["tag_names"]) if ctx.task == "sequence_labeling" else 1
    model = TextNet(len(vocab), len(classes), num_tags, ctx.task)
    history = _fit(
        ctx,
        model,
        samples,
        config,
        _text_loss,
        _text_eval,
    )
    onnx_path = ctx.work_dir / "model.onnx"
    _export_tokens(model, max_len, onnx_path, ctx.task)
    ctx.log(f"已写入 {onnx_path.name}")
    meta = {
        "format": "onnx",
        "opset": 17,
        "task": ctx.task,
        "framework": "pytorch",
        "input": {
            "name": "tokens",
            "layout": "BL",
            "dtype": "int64",
            "shape": ["batch", max_len],
            "padding": 0,
            "unknown": 1,
        },
        "outputs": ["tags"] if ctx.task == "sequence_labeling" else ["logits"],
        "classes": classes,
        "vocab": vocab,
        "max_len": max_len,
        "preprocessing": "按字符切分。词表没有的字符用 1，短句用 0 补齐，超长截断。",
        "limitation": "示例网络是字符嵌入，不是预训练语言模型。",
    }
    if ctx.task == "sequence_labeling":
        meta["tags"] = samples[0]["tag_names"]
    return TrainResult(onnx_path=onnx_path, metrics={"history": history}, meta=meta)


def _fit(ctx: TrainContext, model: nn.Module, samples: list[dict[str, Any]], config: dict[str, Any], loss_fn, eval_fn) -> list[dict[str, float | int]]:
    torch.manual_seed(config["seed"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    history: list[dict[str, float | int]] = []
    order = list(range(len(samples)))
    ctx.log(
        "有效配置："
        f"epochs={config['epochs']} batch_size={config['batch_size']} learning_rate={config['learning_rate']}"
    )
    for epoch in range(1, config["epochs"] + 1):
        if ctx.should_cancel():
            raise Cancelled()
        model.train()
        random.Random(config["seed"] + epoch).shuffle(order)
        losses: list[float] = []
        for start in range(0, len(order), config["batch_size"]):
            batch = [samples[index] for index in order[start : start + config["batch_size"]]]
            optimizer.zero_grad()
            loss = loss_fn(model, batch)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        metrics = eval_fn(model, samples)
        metrics["epoch"] = epoch
        metrics["epochs"] = config["epochs"]
        metrics["loss"] = round(sum(losses) / max(len(losses), 1), 6)
        history.append(metrics)
        ctx.report_metrics(metrics)
        extra = " ".join(f"{key}={value}" for key, value in metrics.items() if key not in {"epoch", "epochs"})
        ctx.log(f"第 {epoch}/{config['epochs']} 轮 {extra}")
    if ctx.should_cancel():
        raise Cancelled()
    return history


def _tracking_samples(ctx: TrainContext, document: dict[str, Any], image_size: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    videos = {int(video["id"]): video for video in document.get("videos") or []}
    grouped: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for track in document.get("tracks") or []:
        video_id = int(track.get("video_id"))
        track_key = track.get("track_id", track.get("id"))
        for frame in track.get("frames") or []:
            if not isinstance(frame, dict) or "bbox" not in frame:
                continue
            grouped.setdefault((video_id, int(frame["frame"])), []).append({**frame, "category_id": track.get("category_id"), "track_key": track_key})
    chosen: list[dict[str, Any]] = []
    for (video_id, frame_index), boxes in grouped.items():
        video = videos.get(video_id)
        if video is None:
            continue
        primary = max(boxes, key=lambda item: float(item["bbox"][2]) * float(item["bbox"][3]))
        chosen.append({"video": video, "frame": frame_index, "ann": primary})
    if not chosen:
        raise RuntimeError("没有带框的视频帧，不能训练逐帧检测")
    classes = _classes(document, [int(item["ann"]["category_id"]) for item in chosen])
    class_index = {item["category_id"]: item["index"] for item in classes}
    track_keys = sorted({str(item["ann"]["track_key"]) for item in chosen})
    tracks = [{"index": index, "track_id": key, "name": key} for index, key in enumerate(track_keys)]
    track_index = {item["track_id"]: item["index"] for item in tracks}
    samples = []
    for item in chosen:
        video = item["video"]
        width = float(video.get("width") or image_size)
        height = float(video.get("height") or image_size)
        path = _frame_file(ctx, video, int(item["frame"]))
        samples.append(
            {
                "tensor": _load_tensor(path, image_size),
                "class_index": class_index[int(item["ann"]["category_id"])],
                "bbox": torch.tensor(_normalize_xywh(item["ann"]["bbox"], width, height), dtype=torch.float32),
                "track_index": track_index[str(item["ann"]["track_key"])],
            }
        )
    return samples, classes, tracks


def _action_samples(ctx: TrainContext, document: dict[str, Any], image_size: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    videos = {int(video["id"]): video for video in document.get("videos") or []}
    rows: list[dict[str, Any]] = []
    for segment in document.get("segments") or []:
        video = videos.get(int(segment.get("video_id")))
        if video is None:
            continue
        label = str(segment.get("label") or _category_name(document, segment.get("category_id")) or "").strip()
        if not label:
            continue
        rows.append({"video": video, "label": label, "start": float(segment.get("start_sec") or 0), "end": float(segment.get("end_sec") or 0)})
    if not rows:
        for video in videos.values():
            labels = [
                _category_name(document, track.get("category_id"))
                for track in document.get("tracks") or []
                if int(track.get("video_id", -1)) == int(video["id"])
            ]
            labels = [item for item in labels if item]
            if not labels:
                continue
            rows.append({"video": video, "label": max(set(labels), key=labels.count), "start": 0.0, "end": float(video.get("duration_sec") or 0)})
    if not rows:
        raise RuntimeError("没有片段或跟踪类别，不能训练视频分类")
    names = sorted(set(row["label"] for row in rows))
    classes = [{"index": index, "category_id": index, "name": name} for index, name in enumerate(names)]
    index_of = {item["name"]: item["index"] for item in classes}
    samples = []
    for row in rows:
        frames = [_load_tensor(_frame_file(ctx, row["video"], index), image_size) for index in _segment_indexes(row)]
        tensor = torch.stack(frames).mean(dim=0)
        samples.append({"tensor": tensor, "class_index": index_of[row["label"]]})
    return samples, classes


def _classification_rows(documents: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []
    for document in documents:
        labels = [str(label) for label in document.get("labels") or [] if str(label).strip()]
        if not labels or not isinstance(document.get("text"), str):
            continue
        rows.append({"id": document.get("id"), "text": document["text"], "label": labels[0]})
    if not rows:
        raise RuntimeError("没有带 labels 的文档，不能训练文本分类")
    names = sorted({row["label"] for row in rows})
    classes = [{"index": index, "category_id": index, "name": name} for index, name in enumerate(names)]
    index_of = {item["name"]: item["index"] for item in classes}
    for row in rows:
        row["class_index"] = index_of[row["label"]]
    return rows, classes


def _span_rows(documents: list[dict[str, Any]], max_len: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []
    names: set[str] = set()
    for document in documents:
        spans = document.get("spans") or []
        if not spans or not isinstance(document.get("text"), str):
            continue
        text = document["text"][:max_len]
        tags = ["O"] * len(text)
        for span in spans:
            label = str(span.get("label") or "")
            start, end = int(span.get("start", 0)), int(span.get("end", 0))
            if not label or start >= len(text) or end <= start:
                continue
            end = min(end, len(text))
            tags[start] = f"B-{label}"
            for offset in range(start + 1, end):
                tags[offset] = f"I-{label}"
            names.add(label)
        if any(tag != "O" for tag in tags):
            rows.append({"id": document.get("id"), "text": text, "tags": tags})
    if not rows:
        raise RuntimeError("没有 spans，不能训练序列标注")
    classes = [{"index": index, "category_id": index, "name": name} for index, name in enumerate(sorted(names))]
    return rows, classes


def _vocab(rows: list[dict[str, Any]]) -> list[str]:
    chars = sorted({char for row in rows for char in str(row["text"])})
    return ["<pad>", "<unk>", *chars]


def _encode_text(row: dict[str, Any], vocab: list[str], max_len: int, task: str) -> dict[str, Any]:
    index_of = {char: index for index, char in enumerate(vocab)}
    text = str(row["text"])[:max_len]
    ids = [index_of.get(char, 1) for char in text]
    ids.extend([0] * (max_len - len(ids)))
    sample: dict[str, Any] = {
        "tokens": torch.tensor(ids, dtype=torch.long),
        "length": len(text),
        "class_index": int(row.get("class_index", 0)),
    }
    if task == "sequence_labeling":
        names = ["O"]
        for tag in row["tags"]:
            if tag not in names:
                names.append(tag)
        # 词表在全部样本上统一，单条里先占位，真正的下标在组 batch 前重算。
        sample["raw_tags"] = list(row["tags"])
        sample["tag_names"] = names
    return sample


def _text_batch(batch: list[dict[str, Any]], task: str) -> list[dict[str, Any]]:
    if task != "sequence_labeling":
        return batch
    names = ["O"]
    for sample in batch:
        for tag in sample["raw_tags"]:
            if tag not in names:
                names.append(tag)
    # 训练时用全体样本的标签表，避免批内缺标签。
    full = batch[0].get("all_tag_names")
    if isinstance(full, list):
        names = full
    index_of = {name: index for index, name in enumerate(names)}
    prepared = []
    for sample in batch:
        tags = [index_of.get(tag, 0) for tag in sample["raw_tags"]]
        tags.extend([0] * (sample["tokens"].shape[0] - len(tags)))
        prepared.append({**sample, "tag_index": torch.tensor(tags, dtype=torch.long), "tag_names": names})
    return prepared


def _prepare_text_samples(samples: list[dict[str, Any]], task: str) -> list[dict[str, Any]]:
    if task != "sequence_labeling":
        return samples
    names = ["O"]
    for sample in samples:
        for tag in sample["raw_tags"]:
            if tag not in names:
                names.append(tag)
    for sample in samples:
        sample["all_tag_names"] = names
        sample["tag_names"] = names
    return samples


def _text_loss(model: nn.Module, batch: list[dict[str, Any]]) -> torch.Tensor:
    task = "sequence_labeling" if "raw_tags" in batch[0] else "text_classification"
    prepared = _text_batch(batch, task)
    tokens = torch.stack([sample["tokens"] for sample in prepared])
    outputs = model(tokens)
    if task == "text_classification":
        labels = torch.tensor([sample["class_index"] for sample in prepared], dtype=torch.long)
        return nn.functional.cross_entropy(outputs, labels)
    tags = torch.stack([sample["tag_index"] for sample in prepared])
    mask = tokens != 0
    loss = nn.functional.cross_entropy(outputs.transpose(1, 2), tags, reduction="none")
    return (loss * mask).sum() / mask.sum().clamp(min=1)


@torch.no_grad()
def _text_eval(model: nn.Module, samples: list[dict[str, Any]]) -> dict[str, float]:
    model.eval()
    task = "sequence_labeling" if "raw_tags" in samples[0] else "text_classification"
    prepared = _text_batch(_prepare_text_samples(samples, task), task)
    tokens = torch.stack([sample["tokens"] for sample in prepared])
    outputs = model(tokens)
    if task == "text_classification":
        labels = torch.tensor([sample["class_index"] for sample in prepared], dtype=torch.long)
        accuracy = float((outputs.argmax(dim=-1) == labels).float().mean())
        return {"accuracy": round(accuracy, 4)}
    tags = torch.stack([sample["tag_index"] for sample in prepared])
    pred = outputs.argmax(dim=-1)
    names = prepared[0]["tag_names"]
    scores = [_span_f1(_decode_spans(pred[i].tolist(), names, int(prepared[i]["length"])), _decode_spans(tags[i].tolist(), names, int(prepared[i]["length"]))) for i in range(len(prepared))]
    return {"span_f1": round(sum(scores) / len(scores), 4)}


def _decode_spans(ids: list[int], names: list[str], length: int) -> set[tuple[int, int, str]]:
    spans: set[tuple[int, int, str]] = set()
    start = None
    label = ""
    for index in range(length):
        name = names[ids[index]] if ids[index] < len(names) else "O"
        if name.startswith("B-"):
            if start is not None:
                spans.add((start, index, label))
            start = index
            label = name[2:]
        elif name.startswith("I-") and start is not None and name[2:] == label:
            continue
        else:
            if start is not None:
                spans.add((start, index, label))
            start = None
            label = ""
    if start is not None:
        spans.add((start, length, label))
    return spans


def _span_f1(pred: set[tuple[int, int, str]], target: set[tuple[int, int, str]]) -> float:
    if not pred and not target:
        return 1.0
    if not pred or not target:
        return 0.0
    hit = len(pred & target)
    precision = hit / len(pred)
    recall = hit / len(target)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _video_loss(model: nn.Module, batch: list[dict[str, Any]]) -> torch.Tensor:
    images = torch.stack([sample["tensor"] for sample in batch])
    logits, bbox, tracks = model(images)
    labels = torch.tensor([sample["class_index"] for sample in batch], dtype=torch.long)
    track_labels = torch.tensor([sample["track_index"] for sample in batch], dtype=torch.long)
    target = torch.stack([sample["bbox"] for sample in batch])
    return nn.functional.cross_entropy(logits, labels) + nn.functional.l1_loss(bbox, target) + nn.functional.cross_entropy(tracks, track_labels)


def _classify_loss(model: nn.Module, batch: list[dict[str, Any]]) -> torch.Tensor:
    images = torch.stack([sample["tensor"] for sample in batch])
    labels = torch.tensor([sample["class_index"] for sample in batch], dtype=torch.long)
    return nn.functional.cross_entropy(model(images), labels)


@torch.no_grad()
def _video_eval(model: nn.Module, samples: list[dict[str, Any]]) -> dict[str, float]:
    model.eval()
    images = torch.stack([sample["tensor"] for sample in samples])
    logits, bbox, tracks = model(images)
    labels = torch.tensor([sample["class_index"] for sample in samples], dtype=torch.long)
    track_labels = torch.tensor([sample["track_index"] for sample in samples], dtype=torch.long)
    target = torch.stack([sample["bbox"] for sample in samples])
    ious = [_box_iou(bbox[i].tolist(), target[i].tolist()) for i in range(len(samples))]
    return {
        "accuracy": round(float((logits.argmax(dim=-1) == labels).float().mean()), 4),
        "bbox_iou": round(sum(ious) / len(ious), 4),
        "track_accuracy": round(float((tracks.argmax(dim=-1) == track_labels).float().mean()), 4),
    }


@torch.no_grad()
def _classify_eval(model: nn.Module, samples: list[dict[str, Any]]) -> dict[str, float]:
    model.eval()
    images = torch.stack([sample["tensor"] for sample in samples])
    labels = torch.tensor([sample["class_index"] for sample in samples], dtype=torch.long)
    accuracy = float((model(images).argmax(dim=-1) == labels).float().mean())
    return {"accuracy": round(accuracy, 4)}


def _frame_file(ctx: TrainContext, video: dict[str, Any], index: int) -> Path:
    stem = Path(str(video.get("file_name") or "clip")).stem
    root = ctx.images_dir
    for name in (f"{index:03d}.png", f"{index}.png", f"{index:03d}.jpg"):
        path = root / "frames" / stem / name
        if path.is_file():
            return path
    video_path = _find_media(root, str(video.get("file_name") or ""))
    ffmpeg = shutil.which("ffmpeg")
    if video_path is None or not ffmpeg:
        raise RuntimeError(f"找不到 {stem} 的第 {index} 帧。请提供 frames/{stem}/000.png，或安装 ffmpeg 后再训练。")
    dest = ctx.work_dir / "frames" / stem / f"{index:03d}.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        return dest
    fps = float(video.get("fps") or 1) or 1
    timestamp = max(index, 0) / fps
    completed = subprocess.run(
        [ffmpeg, "-y", "-ss", f"{timestamp:.3f}", "-i", str(video_path), "-frames:v", "1", str(dest)],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0 or not dest.is_file():
        detail = completed.stderr.decode("utf-8", errors="replace")[-300:]
        raise RuntimeError(f"ffmpeg 没能抽出 {stem} 的第 {index} 帧。{detail}")
    return dest


def _find_media(root: Path, file_name: str) -> Path | None:
    direct = root / file_name
    if direct.is_file():
        return direct
    name = Path(file_name).name
    for path in root.rglob(name):
        if path.is_file():
            return path
    return None


def _segment_indexes(row: dict[str, Any]) -> list[int]:
    video = row["video"]
    fps = float(video.get("fps") or 1) or 1
    frame_count = int(video.get("frame_count") or 0)
    start = max(0, int(float(row["start"]) * fps))
    end = int(float(row["end"]) * fps)
    if frame_count:
        end = min(end, frame_count)
    end = max(start + 1, end)
    if end - start == 1:
        return [start] * CLIP_FRAMES
    return [int(round(start + (end - start - 1) * slot / (CLIP_FRAMES - 1))) for slot in range(CLIP_FRAMES)]


def _classes(document: dict[str, Any], category_ids: list[int]) -> list[dict[str, Any]]:
    names = {int(item["id"]): str(item["name"]) for item in document.get("categories") or [] if isinstance(item, dict)}
    ordered = sorted(set(category_ids))
    return [{"index": index, "category_id": cid, "name": names.get(cid, str(cid))} for index, cid in enumerate(ordered)]


def _category_name(document: dict[str, Any], category_id: Any) -> str:
    for item in document.get("categories") or []:
        if isinstance(item, dict) and item.get("id") == category_id:
            return str(item.get("name") or "")
    return ""


def _load_tensor(path: Path, image_size: int) -> torch.Tensor:
    image = Image.open(path).convert("RGB").resize((image_size, image_size), Image.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def _vision_meta(task: str, image_size: int, classes: list[dict[str, Any]], outputs: list[str]) -> dict[str, Any]:
    return {
        "format": "onnx",
        "opset": 17,
        "task": task,
        "framework": "pytorch",
        "image_size": image_size,
        "input": {
            "name": "images",
            "layout": "NCHW",
            "dtype": "float32",
            "shape": ["batch", 3, image_size, image_size],
            "range": [0, 1],
            "color": "RGB",
        },
        "outputs": outputs,
        "classes": classes,
        "preprocessing": "将帧转为 RGB，缩放到 image_size，像素除以 255。",
    }


def _max_len(raw: dict[str, Any]) -> int:
    value = int(raw.get("max_len", raw.get("image_size", 48)))
    if not 8 <= value <= 128:
        raise ValueError("序列长度需要在 8 到 128 之间")
    return value


def _seed(seed: int) -> None:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


def _export_tokens(model: nn.Module, max_len: int, path: Path, task: str) -> None:
    model.eval()
    dummy = torch.zeros(1, max_len, dtype=torch.long)
    output_names = ["tags"] if task == "sequence_labeling" else ["logits"]
    dynamic_axes = {"tokens": {0: "batch"}, output_names[0]: {0: "batch"}}
    kwargs: dict[str, Any] = {
        "input_names": ["tokens"],
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
        "opset_version": 17,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    torch.onnx.export(model, dummy, str(path), **kwargs)
