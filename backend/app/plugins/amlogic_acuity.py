"""旧款 A311D / S905D3。使用公开的 Acuity / aml_npu_sdk，不和 amlnn-toolkit 混用。"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from app.plugins import vendor_common
from app.plugins.base import ConvertContext, ConvertResult
from app.plugins.common import check_onnx, write_package

DOCS = "https://github.com/khadas/aml_npu_sdk"
BOARD_DOCS = "https://docs.khadas.com/products/sbc/vim3/npu/npu-sdk"

# Khadas 文档里 VIM3 对应 A311D，VIM3L 对应 S905D3。
# pegasus 导出使用 VIPNANOQI_PID0X88 / VIPNANOQI_PID0X99。S905D3 的该流程不支持 int16。
TARGETS = {
    "a311d": ("A311D", "VIM3", "VIPNANOQI_PID0X88"),
    "s905d3": ("S905D3", "VIM3L", "VIPNANOQI_PID0X99"),
}


@dataclass(frozen=True)
class AcuityTool:
    kind: str
    path: Path
    vcmdtools: Path | None = None


def locate() -> AcuityTool | None:
    override = os.environ.get("AML_NPU_CONVERT", "").strip()
    if override:
        path = Path(override)
        if not path.is_file():
            raise RuntimeError(f"AML_NPU_CONVERT 已设置，但文件不存在：{override}")
        return AcuityTool("convert", path)
    root_text = os.environ.get("AML_NPU_SDK", "").strip()
    if not root_text:
        return None
    root = Path(root_text)
    if not root.is_dir():
        raise RuntimeError(f"AML_NPU_SDK 已设置，但目录不存在：{root_text}")
    convert = root / "acuity-toolkit" / "python" / "convert"
    if convert.is_file():
        return AcuityTool("convert", convert)
    bin_dir = root / "acuity-toolkit" / "bin"
    for name in ("pegasus", "pegasus.py"):
        candidate = bin_dir / name
        if candidate.is_file():
            vcmd = bin_dir / "vcmdtools"
            return AcuityTool("pegasus", candidate, vcmd if vcmd.exists() else None)
    raise RuntimeError(
        "AML_NPU_SDK 里没有 acuity-toolkit/python/convert，也没有 acuity-toolkit/bin/pegasus。"
        f"请按 {DOCS} 取回公开工具链。"
    )


class AmlogicAcuityPlugin:
    id = "amlogic_acuity"
    display_name = "晶晨旧版 NPU（A311D / S905D3）"
    description = (
        "A311D 与 S905D3 走旧的 Acuity 工具链，产物是 .nb，不能用当前 amlnn-toolkit 的 .adla。"
        "公开入口是 aml_npu_sdk。A311D 对应 --kboard VIM3，S905D3 对应 --kboard VIM3L。"
    )
    soc_family = "amlogic-vipnano"
    kind = "vendor"
    vendor = "amlogic"
    implemented = True
    docs_url = DOCS
    install_hint = (
        "未检测到旧版 NPU 工具链。转换没有执行，不会生成 .nb。"
        "请克隆公开仓库并设置 AML_NPU_SDK 为含 acuity-toolkit 的目录，或用 AML_NPU_CONVERT 指向 python/convert。"
        f"仓库：{DOCS} 。板级说明：{BOARD_DOCS}"
    )
    config_schema = {
        "fields": [
            vendor_common.select_field(
                "target",
                "目标型号",
                [(key, label) for key, (label, _, _) in TARGETS.items()],
                "a311d",
            )
        ]
    }

    def convert(self, ctx: ConvertContext) -> ConvertResult:
        target = vendor_common.require_choice(ctx.config, "target", TARGETS, "目标型号")
        label, kboard, optimize = TARGETS[target]
        tool = locate()
        if tool is None:
            raise RuntimeError(self.install_hint)
        images = vendor_common.image_files(ctx.calibration_dir)
        if not images:
            raise RuntimeError("旧版量化需要校准图片。数据集里没有可用图片，转换已停止。")
        dataset = vendor_common.write_list_file(images, ctx.work_dir / "dataset.txt")
        ctx.log(f"旧版 Acuity，芯片 {label}，kboard {kboard}。")
        check_onnx(ctx.onnx_path)
        started = time.time()
        if tool.kind == "convert":
            _run_convert(tool.path, ctx, dataset, kboard)
            roots = [ctx.work_dir, tool.path.parent, tool.path.parent / "outputs"]
        else:
            _run_pegasus(tool, ctx, dataset, optimize)
            roots = [ctx.work_dir, tool.path.parent]
        produced = vendor_common.newest_file(roots, ".nb", started)
        if produced is None:
            raise RuntimeError("旧版工具链已返回，但没有生成 .nb。")
        output = ctx.work_dir / "model.nb"
        if produced.resolve() != output.resolve():
            output.write_bytes(produced.read_bytes())
        manifest = {
            "plugin": self.id,
            "display_name": self.display_name,
            "vendor": self.vendor,
            "soc_family": self.soc_family,
            "kind": self.kind,
            "target": target,
            "target_label": label,
            "kboard": kboard,
            "optimize": optimize,
            "toolchain": "aml_npu_sdk",
            "tool": tool.kind,
            "docs": DOCS,
            "artifact": output.name,
            "format": "nb",
            "quantized_dtype": "asymmetric_affine",
            "note": "这是旧 NPU 的 network binary。S905D3 的 pegasus 流程不支持 int16，因此使用 asymmetric_affine / uint8。mean-values 沿用公开示例。",
        }
        package = write_package(ctx.work_dir, [output], manifest)
        ctx.log(f"已生成 {package.name}")
        return ConvertResult(package_path=package, manifest=manifest)


def _command_prefix(path: Path) -> list[str]:
    if os.access(path, os.X_OK):
        return [str(path)]
    head = path.read_text(encoding="utf-8", errors="replace")[:80].lower()
    if path.suffix == ".py" or "python" in head:
        return [sys.executable, str(path)]
    return [str(path)]


def _run_convert(convert: Path, ctx: ConvertContext, dataset: Path, kboard: str) -> None:
    argv = [
        *_command_prefix(convert),
        "--model-name",
        "model",
        "--platform",
        "onnx",
        "--model",
        str(ctx.onnx_path),
        "--mean-values",
        "128 128 128 0.0078125",
        "--quantized-dtype",
        "asymmetric_affine",
        "--source-files",
        str(dataset),
        "--kboard",
        kboard,
        "--print-level",
        "1",
    ]
    vendor_common.run_command(argv, ctx.work_dir, ctx.log)


def _run_pegasus(tool: AcuityTool, ctx: ConvertContext, dataset: Path, optimize: str) -> None:
    if tool.vcmdtools is None:
        raise RuntimeError("找到 pegasus，但同目录没有 vcmdtools，无法按官方导出步骤生成 .nb。")
    name = "model"
    pegasus = _command_prefix(tool.path)
    cwd = ctx.work_dir
    vendor_common.run_command(
        [
            *pegasus,
            "import",
            "onnx",
            "--model",
            str(ctx.onnx_path),
            "--output-model",
            f"{name}.json",
            "--output-data",
            f"{name}.data",
        ],
        cwd,
        ctx.log,
    )
    vendor_common.run_command(
        [
            *pegasus,
            "generate",
            "inputmeta",
            "--model",
            f"{name}.json",
            "--input-meta-output",
            f"{name}_inputmeta.yml",
            "--channel-mean-value",
            "0 0 0 0.0039215",
            "--source-file",
            str(dataset),
        ],
        cwd,
        ctx.log,
    )
    vendor_common.run_command(
        [
            *pegasus,
            "quantize",
            "--quantizer",
            "asymmetric_affine",
            "--qtype",
            "uint8",
            "--rebuild",
            "--with-input-meta",
            f"{name}_inputmeta.yml",
            "--model",
            f"{name}.json",
            "--model-data",
            f"{name}.data",
        ],
        cwd,
        ctx.log,
    )
    vendor_common.run_command(
        [
            *pegasus,
            "export",
            "ovxlib",
            "--model",
            f"{name}.json",
            "--model-data",
            f"{name}.data",
            "--model-quantize",
            f"{name}.quantize",
            "--with-input-meta",
            f"{name}_inputmeta.yml",
            "--dtype",
            "quantized",
            "--optimize",
            optimize,
            "--viv-sdk",
            str(tool.vcmdtools),
            "--pack-nbg-unify",
        ],
        cwd,
        ctx.log,
    )
