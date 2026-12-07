"""瑞芯微 RKNN-Toolkit2。只在本机已安装该发行包时真正转换。"""

from __future__ import annotations

import time
from pathlib import Path

from app.plugins import vendor_common
from app.plugins.base import ConvertContext, ConvertResult
from app.plugins.common import check_onnx, write_package

DOCS = "https://github.com/airockchip/rknn-toolkit2"

# target_platform 取值来自 RKNN-Toolkit2 / RKNN SDK 用户指南。RK3588S 使用 rk3588。
TARGETS: dict[str, str] = {
    "rk3588": "RK3588 系列（含 RK3588S，target 为 rk3588）",
    "rk3576": "RK3576",
    "rk3568": "RK3568",
    "rk3566": "RK3566",
    "rk3562": "RK3562",
    "rv1103": "RV1103",
    "rv1103b": "RV1103B",
    "rv1106": "RV1106",
    "rv1106b": "RV1106B",
    "rv1126b": "RV1126B",
    "rk2118": "RK2118",
}
PRECISIONS = {
    "fp": "不量化（rknn.build do_quantization=False）",
    "int8": "INT8（rknn.build do_quantization=True，默认 w8a8）",
}

_SCRIPT = r"""
import sys
from rknn.api import RKNN

onnx_path, out_path, target, precision, dataset = sys.argv[1:6]
rknn = RKNN(verbose=True)

def failed(code):
    return isinstance(code, int) and code != 0

try:
    if failed(rknn.config(target_platform=target)):
        raise SystemExit("rknn.config 失败")
    if failed(rknn.load_onnx(model=onnx_path)):
        raise SystemExit("rknn.load_onnx 失败")
    if precision == "int8":
        built = rknn.build(do_quantization=True, dataset=dataset)
    else:
        built = rknn.build(do_quantization=False)
    if failed(built):
        raise SystemExit("rknn.build 失败")
    if failed(rknn.export_rknn(out_path)):
        raise SystemExit("rknn.export_rknn 失败")
finally:
    release = getattr(rknn, "release", None)
    if callable(release):
        release()
"""


def locate() -> str | None:
    return vendor_common.python_with_distribution("RKNN_TOOLKIT2_PYTHON", {"rknn-toolkit2"})


class RockchipRknn2Plugin:
    id = "rockchip_rknn2"
    display_name = "瑞芯微 RKNN-Toolkit2"
    description = (
        "用本机的 RKNN-Toolkit2 把 ONNX 转成 RKNN。RK3588 与 RK3588S 的 target 都是 rk3588。"
        "未安装工具链时转换失败，不会生成模型文件。不要和旧版 RKNN-Toolkit 装在同一个解释器里。"
    )
    soc_family = "rockchip-rknn2"
    kind = "vendor"
    vendor = "rockchip"
    implemented = True
    docs_url = DOCS
    install_hint = (
        "未检测到 RKNN-Toolkit2（发行包 rknn-toolkit2）。转换没有执行，不会生成 RKNN。"
        "请按公开文档安装对应 Python 版本的 wheel，并设置 RKNN_TOOLKIT2_PYTHON 为那个解释器；"
        f"未设置时才会查看当前进程的 Python。文档：{DOCS}"
    )
    config_schema = {
        "fields": [
            vendor_common.select_field("target", "目标型号", list(TARGETS.items()), "rk3588"),
            vendor_common.select_field("precision", "精度", list(PRECISIONS.items()), "fp"),
        ]
    }

    def convert(self, ctx: ConvertContext) -> ConvertResult:
        target = vendor_common.require_choice(ctx.config, "target", TARGETS, "目标型号")
        precision = vendor_common.require_choice(ctx.config, "precision", PRECISIONS, "精度")
        if target == "rk2118" and precision == "int8":
            raise ValueError("RK2118 的官方量化说明不支持默认的 w8a8。请改用不量化，或按该芯片文档另选数据类型。")
        python = locate()
        if not python:
            raise RuntimeError(self.install_hint)
        dataset = ""
        if precision == "int8":
            images = vendor_common.image_files(ctx.calibration_dir)
            if not images:
                raise RuntimeError("INT8 需要校准图片。数据集里没有可用图片，转换已停止。")
            dataset = str(vendor_common.write_list_file(images, ctx.work_dir / "dataset.txt"))
        ctx.log(f"RKNN-Toolkit2，target_platform={target}，精度 {precision}。")
        check_onnx(ctx.onnx_path)
        output = ctx.work_dir / "model.rknn"
        started = time.time()
        vendor_common.run_command(
            [python, "-c", _SCRIPT, str(ctx.onnx_path), str(output), target, precision, dataset],
            ctx.work_dir,
            ctx.log,
        )
        produced = output if output.is_file() and output.stat().st_mtime + 1 >= started else None
        if produced is None:
            raise RuntimeError("RKNN-Toolkit2 已返回，但没有生成 model.rknn。")
        manifest = _manifest(self, target, precision, produced.name)
        package = write_package(ctx.work_dir, [produced], manifest)
        ctx.log(f"已生成 {package.name}")
        return ConvertResult(package_path=package, manifest=manifest)


def _manifest(plugin: RockchipRknn2Plugin, target: str, precision: str, artifact: str) -> dict[str, object]:
    return {
        "plugin": plugin.id,
        "display_name": plugin.display_name,
        "vendor": plugin.vendor,
        "soc_family": plugin.soc_family,
        "kind": plugin.kind,
        "target": target,
        "target_label": TARGETS[target],
        "toolchain": "rknn-toolkit2",
        "docs": DOCS,
        "precision": precision,
        "artifact": artifact,
        "format": "rknn",
        "note": "RKNN 与 target_platform 绑定。RK3588S 不单独占一个 target，官方取值为 rk3588。",
    }
