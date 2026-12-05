from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image


def check_onnx(path: Path) -> onnx.ModelProto:
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    return model


def write_package(work_dir: Path, files: list[Path], manifest: dict[str, Any]) -> Path:
    manifest_path = work_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    archive = work_dir / "package.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        handle.write(manifest_path, arcname="manifest.json")
        for path in files:
            handle.write(path, arcname=path.name)
    return archive


def input_size(meta: dict[str, Any]) -> int:
    shape = meta.get("input", {}).get("shape", [])
    if len(shape) >= 4 and isinstance(shape[-1], int):
        return int(shape[-1])
    value = meta.get("image_size", 96)
    return int(value) if isinstance(value, int) else 96


def calibration_arrays(directory: Path | None, size: int, limit: int) -> list[np.ndarray]:
    if directory is None or not directory.exists():
        return []
    paths = [
        path
        for path in sorted(directory.rglob("*"))
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    ][:limit]
    arrays: list[np.ndarray] = []
    for path in paths:
        image = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
        array = np.asarray(image, dtype=np.float32) / 255.0
        arrays.append(np.transpose(array, (2, 0, 1))[None, ...])
    return arrays


def run_calibration(onnx_path: Path, arrays: list[np.ndarray]) -> dict[str, Any]:
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    summary: dict[str, dict[str, float]] = {}
    used = 0
    for array in arrays:
        outputs = session.run(None, {input_name: array})
        used += 1
        for spec, value in zip(session.get_outputs(), outputs):
            flat = np.asarray(value).astype(np.float64).reshape(-1)
            if flat.size == 0:
                continue
            slot = summary.setdefault(spec.name, {"min": float(flat.min()), "max": float(flat.max()), "sum": 0.0, "count": 0.0})
            slot["min"] = min(slot["min"], float(flat.min()))
            slot["max"] = max(slot["max"], float(flat.max()))
            slot["sum"] += float(flat.sum())
            slot["count"] += float(flat.size)
    rendered = {}
    for name, slot in summary.items():
        rendered[name] = {
            "min": slot["min"],
            "max": slot["max"],
            "mean": slot["sum"] / slot["count"] if slot["count"] else 0.0,
        }
    return {"images": used, "outputs": rendered}
