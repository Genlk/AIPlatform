"""旧版 RKNN-Toolkit（RKNPU1）。与 Toolkit2 分开探测，避免混用。"""

from __future__ import annotations

import time

from app.plugins import vendor_common
from app.plugins.base import ConvertContext, ConvertResult
from app.plugins.common import check_onnx, write_package

DOCS = "https://github.com/airockchip/rknn-toolkit"

# 官方 README 的平台是 RK1808 / RK1806 / RK3399Pro / RV1109 / RV1126。
# 本次只列出任务点名的四款。RK1806 仍在同一工具链里，没有另做选项。
TARGETS = {
    "rk3399pro": "RK3399Pro",
    "rv1126": "RV1126",
    "rv1109": "RV1109",
    "rk1808": "RK1808",
}
PRECISIONS = {
    "fp": "不量化（do_quantization=False）",
    "int8": "量化（do_quantization=True）",
}

_SCRIPT = r"""
import sys
from rknn.api import RKNN

onnx_path, out_path, target, precision, dataset = sys.argv[1:6]
rknn = RKNN(verbose=True)

def failed(code):
    return isinstance(code, int) and code != 0

try:
    if failed(rknn.config(target_platform=[target])):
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
    return vendor_common.python_with_distribution("RKNN_TOOLKIT_PYTHON", {"rknn-toolkit"})


class RockchipRknn1Plugin:
    id = "rockchip_rknn1"
    display_name = "瑞芯微 RKNN-Toolkit（旧版）"
    description = (
        "用旧版 RKNN-Toolkit 转换 RK3399Pro、RV1126、RV1109、RK1808。产物仍是 RKNN，但不能在 RK3588 等 Toolkit2 芯片上使用。"
        "官方示例把 target_platform 写成列表。未安装时转换失败。"
    )
    soc_family = "rockchip-rknn1"
    kind = "vendor"
    vendor = "rockchip"
    implemented = True
    docs_url = DOCS
    install_hint = (
        "未检测到旧版 RKNN-Toolkit（发行包 rknn-toolkit，不是 rknn-toolkit2）。转换没有执行。"
        "请单独准备一个解释器，设置 RKNN_TOOLKIT_PYTHON。"
        f"文档：{DOCS}"
    )
    config_schema = {
        "fields": [
            vendor_common.select_field("target", "目标型号", list(TARGETS.items()), "rv1126"),
            vendor_common.select_field("precision", "精度", list(PRECISIONS.items()), "int8"),
        ]
    }

    def convert(self, ctx: ConvertContext) -> ConvertResult:
        target = vendor_common.require_choice(ctx.config, "target", TARGETS, "目标型号")
        precision = vendor_common.require_choice(ctx.config, "precision", PRECISIONS, "精度")
        python = locate()
        if not python:
            raise RuntimeError(self.install_hint)
        dataset = ""
        if precision == "int8":
            images = vendor_common.image_files(ctx.calibration_dir)
            if not images:
                raise RuntimeError("量化需要校准图片。数据集里没有可用图片，转换已停止。")
            dataset = str(vendor_common.write_list_file(images, ctx.work_dir / "dataset.txt"))
        ctx.log(f"旧版 RKNN-Toolkit，target_platform=['{target}']。")
        check_onnx(ctx.onnx_path)
        output = ctx.work_dir / "model.rknn"
        started = time.time()
        vendor_common.run_command(
            [python, "-c", _SCRIPT, str(ctx.onnx_path), str(output), target, precision, dataset],
            ctx.work_dir,
            ctx.log,
        )
        if not output.is_file() or output.stat().st_mtime + 1 < started:
            raise RuntimeError("旧版 RKNN-Toolkit 已返回，但没有生成 model.rknn。")
        manifest = {
            "plugin": self.id,
            "display_name": self.display_name,
            "vendor": self.vendor,
            "soc_family": self.soc_family,
            "kind": self.kind,
            "target": target,
            "target_label": TARGETS[target],
            "toolchain": "rknn-toolkit",
            "docs": DOCS,
            "precision": precision,
            "artifact": output.name,
            "format": "rknn",
            "note": "这是 RKNPU1 的 RKNN。同一仓库的工具链还支持 RK1806，本次目标列表未单列。",
        }
        package = write_package(ctx.work_dir, [output], manifest)
        ctx.log(f"已生成 {package.name}")
        return ConvertResult(package_path=package, manifest=manifest)
