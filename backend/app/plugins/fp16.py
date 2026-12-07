from __future__ import annotations

import onnx

from app.plugins.base import ConvertContext, ConvertResult
from app.plugins.common import check_onnx, write_package


class Fp16Plugin:
    id = "fp16"
    display_name = "FP16 转换"
    description = "把浮点权重转成 FP16，输入输出保持 FP32，方便通用运行时加载。不绑定具体芯片。"
    soc_family = "generic-fp16"
    kind = "generic"
    implemented = True
    config_schema = {"fields": []}

    def convert(self, ctx: ConvertContext) -> ConvertResult:
        ctx.log("检查待转换的 ONNX。")
        model = check_onnx(ctx.onnx_path)
        ctx.log("转换为 FP16，并保持输入输出为 FP32。")
        converted = _to_fp16(model)
        output = ctx.work_dir / "model.fp16.onnx"
        onnx.save(converted, str(output))
        check_onnx(output)
        manifest = {
            "plugin": self.id,
            "display_name": self.display_name,
            "soc_family": self.soc_family,
            "kind": self.kind,
            "runtime": "onnxruntime",
            "model": output.name,
            "precision": "fp16",
            "io_precision": "fp32",
            "task": ctx.meta.get("task"),
            "note": "通用 FP16 权重。具体厂商芯片请在业主指定后再加插件。",
        }
        package = write_package(ctx.work_dir, [output], manifest)
        ctx.log(f"已生成 {package.name}")
        return ConvertResult(package_path=package, manifest=manifest)


def _to_fp16(model: onnx.ModelProto) -> onnx.ModelProto:
    try:
        from onnxruntime.transformers.float16 import convert_float_to_float16
    except ImportError as exc:
        raise RuntimeError("当前 ONNX Runtime 没有 FP16 转换模块。") from exc
    converted = convert_float_to_float16(model, keep_io_types=True)
    # keep_io_types 插入的 Cast 有时落在使用它的节点之后，检查器会拒绝这张图。
    _topological_sort(converted)
    return converted


def _topological_sort(model: onnx.ModelProto) -> None:
    graph = model.graph
    ready = {item.name for item in graph.initializer}
    ready.update(item.name for item in graph.input)
    pending = list(graph.node)
    ordered: list[onnx.NodeProto] = []
    while pending:
        moved = False
        rest: list[onnx.NodeProto] = []
        for node in pending:
            if all((not name) or name in ready for name in node.input):
                ordered.append(node)
                ready.update(name for name in node.output if name)
                moved = True
            else:
                rest.append(node)
        if not moved:
            missing = sorted({name for node in rest for name in node.input if name and name not in ready})
            raise RuntimeError(f"FP16 图无法排序，缺少 {', '.join(missing[:6])}")
        pending = rest
    del graph.node[:]
    graph.node.extend(ordered)
