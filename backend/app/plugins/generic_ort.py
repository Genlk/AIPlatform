from __future__ import annotations

import json
import shutil

from app.plugins.base import ConvertContext, ConvertResult
from app.plugins.common import calibration_arrays, check_onnx, input_size, run_calibration, write_package


class GenericOrtPlugin:
    id = "generic_ort"
    display_name = "通用运行时打包"
    description = "检查 ONNX，用若干校准图片在 ONNX Runtime 上试跑，并打成不含厂商工具链的压缩包。"
    soc_family = "generic-cpu"
    kind = "generic"
    implemented = True
    config_schema = {
        "fields": [
            {
                "key": "calibration_limit",
                "label": "校准图片数量",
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
            raise ValueError("校准图片数量需要在 1 到 32 之间")
        ctx.log("检查 ONNX 模型。")
        check_onnx(ctx.onnx_path)
        model_copy = ctx.work_dir / "model.onnx"
        shutil.copyfile(ctx.onnx_path, model_copy)
        size = input_size(ctx.meta)
        arrays = calibration_arrays(ctx.calibration_dir, size, limit)
        ctx.log(f"使用 {len(arrays)} 张图片做输出范围统计。")
        stats = run_calibration(model_copy, arrays)
        stats_path = ctx.work_dir / "calibration.json"
        stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest = {
            "plugin": self.id,
            "display_name": self.display_name,
            "soc_family": self.soc_family,
            "runtime": "onnxruntime",
            "model": "model.onnx",
            "calibration": "calibration.json",
            "input": ctx.meta.get("input", {}),
            "task": ctx.meta.get("task"),
            "note": "通用 CPU 运行时包。部署到具体芯片时，请按同一接口替换插件。",
        }
        package = write_package(ctx.work_dir, [model_copy, stats_path], manifest)
        ctx.log(f"已生成 {package.name}")
        return ConvertResult(package_path=package, manifest=manifest)
