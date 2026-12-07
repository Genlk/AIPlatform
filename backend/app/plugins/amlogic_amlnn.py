"""当前 amlnn-toolkit。编译参数使用官方 platform ID，产物为 .adla。"""

from __future__ import annotations

import time

from app.plugins import vendor_common
from app.plugins.base import ConvertContext, ConvertResult
from app.plugins.common import check_onnx, write_package

DOCS = "https://github.com/Amlogic-NN/amlnn-toolkit"

# platform ID 来自 amlnn_toolkit/readme 的对照表，传给 config 时写成 PRODUCT_PID0XA00N。
# A123X 出现在 amlnn-model-playground 的支持矩阵里，与 C305X2 同组；
# 工具包文档只把 008 标成 C305X2，没有单独编号。选择 A123X 时仍传入 008，并在清单里写明。
TARGETS = {
    "a311d2": ("A311D2 / T7", "003"),
    "s905x5": ("S905X5（官方 ID 005，与 S905D5 共用）", "005"),
    "a311y3": ("A311Y3", "007"),
    "c305x2": ("C305X2", "008"),
    "a123x": ("A123X（公开 platform 表未单列，编译使用与 C305X2 相同的 008）", "008"),
}
DTYPES = {
    "w8a8": "w8a8",
    "w8a16": "w8a16（模型库中出现在 A311Y3 / C305X2 / A123X）",
}
_WIDER = {"007", "008"}

_SCRIPT = r"""
import inspect
import sys
import time
from pathlib import Path
from amlnn.api import AMLNN

onnx_path, out_dir, product_pid, dtype, dataset = sys.argv[1:6]
out = Path(out_dir)
out.mkdir(parents=True, exist_ok=True)
started = time.time()
amlnn = AMLNN()
load_onnx = getattr(amlnn, "load_onnx", None)
if not callable(load_onnx):
    raise SystemExit("已安装的 amlnn.api.AMLNN 没有 load_onnx")
load_onnx(onnx_path)
amlnn.config(quantized_dtype=dtype, target_platform=product_pid, output_dir=str(out))
amlnn.compile(dataset=dataset)
export = amlnn.export_adla
try:
    export(str(out / "model.adla"))
except TypeError:
    export()

def collect(root):
    if not root.exists():
        return []
    return [path for path in root.rglob("*.adla") if path.is_file() and path.stat().st_mtime + 1 >= started]

found = collect(out) or collect(Path(onnx_path).resolve().parent)
if not found:
    raise SystemExit("没有找到 .adla")
newest = max(found, key=lambda path: path.stat().st_mtime)
target = out / "model.adla"
if newest.resolve() != target.resolve():
    target.write_bytes(newest.read_bytes())
"""


def locate() -> str | None:
    return vendor_common.python_with_distribution(
        "AMLNN_PYTHON",
        {"amlnn-toolkit", "amlnn-edge-toolkit"},
    )


class AmlogicAmlnnPlugin:
    id = "amlogic_amlnn"
    display_name = "晶晨 amlnn-toolkit"
    description = (
        "用当前 amlnn-toolkit 把 ONNX 编译成 .adla。目标使用官方 platform ID："
        "A311D2 为 003，S905X5 为 005，A311Y3 为 007，C305X2 为 008。"
        "A123X 在模型库支持列表中，但工具包的 ID 表没有单独编号。"
    )
    soc_family = "amlogic-adla"
    kind = "vendor"
    vendor = "amlogic"
    implemented = True
    docs_url = DOCS
    install_hint = (
        "未检测到 amlnn_toolkit 或 amlnn_edge_toolkit。转换没有执行，不会生成 .adla。"
        "请按公开仓库安装 Python 3.10 的 wheel，并设置 AMLNN_PYTHON。"
        f"文档：{DOCS}"
    )
    config_schema = {
        "fields": [
            vendor_common.select_field(
                "target",
                "目标型号",
                [(key, label) for key, (label, _) in TARGETS.items()],
                "a311d2",
            ),
            vendor_common.select_field("quantized_dtype", "量化类型", list(DTYPES.items()), "w8a8"),
        ]
    }

    def convert(self, ctx: ConvertContext) -> ConvertResult:
        target = vendor_common.require_choice(ctx.config, "target", TARGETS, "目标型号")
        dtype = vendor_common.require_choice(ctx.config, "quantized_dtype", DTYPES, "量化类型")
        label, platform_id = TARGETS[target]
        if dtype == "w8a16" and platform_id not in _WIDER:
            raise ValueError("w8a16 只在官方模型列表的 A311Y3、C305X2、A123X 一组里出现。当前目标请使用 w8a8。")
        python = locate()
        if not python:
            raise RuntimeError(self.install_hint)
        images = vendor_common.image_files(ctx.calibration_dir)
        if not images:
            raise RuntimeError("amlnn compile 需要校准列表。数据集里没有可用图片，转换已停止。")
        dataset = vendor_common.write_list_file(images, ctx.work_dir / "dataset.txt")
        product_pid = f"PRODUCT_PID0XA{platform_id}"
        ctx.log(f"amlnn-toolkit，target_platform={product_pid}，quantized_dtype={dtype}。")
        check_onnx(ctx.onnx_path)
        started = time.time()
        vendor_common.run_command(
            [python, "-c", _SCRIPT, str(ctx.onnx_path), str(ctx.work_dir), product_pid, dtype, str(dataset)],
            ctx.work_dir,
            ctx.log,
        )
        produced = vendor_common.newest_file([ctx.work_dir], ".adla", started)
        if produced is None:
            raise RuntimeError("amlnn-toolkit 已返回，但没有生成 .adla。")
        output = ctx.work_dir / "model.adla"
        if produced.resolve() != output.resolve():
            output.write_bytes(produced.read_bytes())
        note = "产物是目标平台专用的 .adla，不能换到另一个 platform ID 上使用。"
        if target == "a123x":
            note += " A123X 没有单独的官方 platform ID，本次传入的是文档标成 C305X2 的 008。"
        if target == "s905x5":
            note += " 官方 ID 表把 005 同时标为 S905X5 / S905D5。"
        manifest = {
            "plugin": self.id,
            "display_name": self.display_name,
            "vendor": self.vendor,
            "soc_family": self.soc_family,
            "kind": self.kind,
            "target": target,
            "target_label": label,
            "platform_id": platform_id,
            "product_pid": product_pid,
            "toolchain": "amlnn-toolkit",
            "docs": DOCS,
            "quantized_dtype": dtype,
            "artifact": output.name,
            "format": "adla",
            "note": note,
        }
        package = write_package(ctx.work_dir, [output], manifest)
        ctx.log(f"已生成 {package.name}")
        return ConvertResult(package_path=package, manifest=manifest)
