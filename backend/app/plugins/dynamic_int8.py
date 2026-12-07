from __future__ import annotations

from pathlib import Path

import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic

from app.plugins.base import ConvertContext, ConvertResult
from app.plugins.common import check_onnx, write_package


class DynamicInt8Plugin:
    id = "dynamic_int8"
    display_name = "动态 INT8 量化"
    description = "用 ONNX Runtime 对权重做动态 INT8 量化，并打包量化后的模型。不绑定具体芯片工具链。"
    soc_family = "generic-int8"
    kind = "generic"
    implemented = True
    config_schema = {
        "fields": [
            {
                "key": "weight_type",
                "label": "权重量化类型",
                "type": "select",
                "options": ["QInt8", "QUInt8"],
                "default": "QInt8",
            }
        ]
    }

    def convert(self, ctx: ConvertContext) -> ConvertResult:
        choice = str(ctx.config.get("weight_type", "QInt8"))
        if choice not in {"QInt8", "QUInt8"}:
            raise ValueError("权重量化类型只能是 QInt8 或 QUInt8")
        weight_type = QuantType.QInt8 if choice == "QInt8" else QuantType.QUInt8
        ctx.log("检查待量化的 ONNX。")
        check_onnx(ctx.onnx_path)
        output = ctx.work_dir / "model.int8.onnx"
        ctx.log(f"开始动态量化，权重类型 {choice}。")
        quantize_dynamic(
            model_input=str(ctx.onnx_path),
            model_output=str(output),
            weight_type=weight_type,
        )
        _check_quantized(output)
        manifest = {
            "plugin": self.id,
            "display_name": self.display_name,
            "soc_family": self.soc_family,
            "runtime": "onnxruntime",
            "model": output.name,
            "quantization": {"method": "dynamic", "weight_type": choice},
            "task": ctx.meta.get("task"),
            "note": "动态量化只处理权重。若目标芯片需要校准表或专用编译器，请另写插件。",
        }
        package = write_package(ctx.work_dir, [output], manifest)
        ctx.log(f"已生成 {package.name}")
        return ConvertResult(package_path=package, manifest=manifest)


def _check_quantized(path: Path) -> None:
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
