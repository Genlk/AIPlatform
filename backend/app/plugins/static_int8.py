"""带校准的静态 INT8。有图片就用图片，否则按模型输入造少量校准张量。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

from app.plugins.base import ConvertContext, ConvertResult
from app.plugins.common import calibration_arrays, check_onnx, input_size, write_package


class StaticInt8Plugin:
    id = "static_int8"
    display_name = "静态 INT8 量化"
    description = "用校准样本做静态 INT8。有图片时用图片，否则按模型输入生成少量校准张量。不绑定具体芯片。"
    soc_family = "generic-int8-static"
    kind = "generic"
    implemented = True
    config_schema = {
        "fields": [
            {
                "key": "calibration_limit",
                "label": "校准样本数量",
                "type": "number",
                "min": 1,
                "max": 32,
                "default": 8,
            }
        ]
    }

    def convert(self, ctx: ConvertContext) -> ConvertResult:
        limit = int(ctx.config.get("calibration_limit", 8))
        if not 1 <= limit <= 32:
            raise ValueError("校准样本数量需要在 1 到 32 之间")
        ctx.log("检查待量化的 ONNX。")
        check_onnx(ctx.onnx_path)
        name, samples, source = _calibration_samples(ctx.onnx_path, ctx.calibration_dir, ctx.meta, limit)
        ctx.log(f"静态量化使用 {len(samples)} 个{source}。")
        output = ctx.work_dir / "model.static.int8.onnx"
        quantize_static(
            model_input=str(ctx.onnx_path),
            model_output=str(output),
            calibration_data_reader=_Reader(name, samples),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
        )
        check_onnx(output)
        manifest = {
            "plugin": self.id,
            "display_name": self.display_name,
            "soc_family": self.soc_family,
            "kind": self.kind,
            "runtime": "onnxruntime",
            "model": output.name,
            "quantization": {
                "method": "static",
                "format": "QDQ",
                "activation": "QUInt8",
                "weight": "QInt8",
                "calibration_samples": len(samples),
                "calibration_source": source,
            },
            "task": ctx.meta.get("task"),
            "note": "通用静态 INT8。需要厂商校准表或编译器时，请另写插件。",
        }
        package = write_package(ctx.work_dir, [output], manifest)
        ctx.log(f"已生成 {package.name}")
        return ConvertResult(package_path=package, manifest=manifest)


class _Reader(CalibrationDataReader):
    def __init__(self, input_name: str, samples: list[np.ndarray]) -> None:
        self.input_name = input_name
        self.samples = samples
        self.index = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self.index >= len(self.samples):
            return None
        array = self.samples[self.index]
        self.index += 1
        return {self.input_name: array}

    def rewind(self) -> None:
        self.index = 0


def _calibration_samples(
    onnx_path: Path,
    directory: Path | None,
    meta: dict[str, Any],
    limit: int,
) -> tuple[str, list[np.ndarray], str]:
    model = onnx.load(str(onnx_path))
    graph_input = model.graph.input[0]
    name = graph_input.name
    tensor = graph_input.type.tensor_type
    shape = [dim.dim_value if dim.dim_value else 1 for dim in tensor.shape.dim]
    if shape:
        shape[0] = 1
    elem = tensor.elem_type
    float_type = elem == onnx.TensorProto.FLOAT
    if float_type and len(shape) == 4:
        height = int(shape[-2] or input_size(meta))
        width = int(shape[-1] or height)
        channels = int(shape[1] or 3)
        images = calibration_arrays(directory, height if height == width else width, limit)
        if images and images[0].shape[-2:] == (height, width):
            fitted = [_fit_channels(array, channels) for array in images]
            if fitted:
                return name, fitted, "校准图片"
        return name, [_float_sample(shape) for _ in range(min(limit, 4))], "合成浮点张量"
    count = min(limit, 4)
    if elem in {onnx.TensorProto.INT64, onnx.TensorProto.INT32}:
        return name, [_int_sample(shape, np.int64 if elem == onnx.TensorProto.INT64 else np.int32) for _ in range(count)], "合成整数张量"
    return name, [_float_sample(shape) for _ in range(count)], "合成浮点张量"


def _fit_channels(array: np.ndarray, channels: int) -> np.ndarray:
    current = int(array.shape[1])
    if current == channels:
        return array
    if current > channels:
        return array[:, :channels]
    repeats = int(np.ceil(channels / current))
    tiled = np.concatenate([array] * repeats, axis=1)
    return tiled[:, :channels]


def _float_sample(shape: list[int]) -> np.ndarray:
    rng = np.random.default_rng(1)
    return rng.random(shape, dtype=np.float32)


def _int_sample(shape: list[int], dtype: Any) -> np.ndarray:
    rng = np.random.default_rng(1)
    vocab = max(int(shape[-1]), 2)
    return rng.integers(1, min(vocab, 32), size=shape, dtype=dtype)
