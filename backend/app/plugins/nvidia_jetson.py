"""NVIDIA Jetson 上的 TensorRT / trtexec。

engine 与具体设备和 TensorRT 版本绑定。本机不是目标板，或版本对不上时，拒绝生成文件。
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path

from app.plugins import vendor_common
from app.plugins.base import ConvertContext, ConvertResult
from app.plugins.common import check_onnx, write_package

DOCS = "https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html"
JETPACK_DOCS = "https://developer.nvidia.com/embedded/jetpack"

# Jetson Nano 停在 JetPack 4.6.x / TensorRT 8.2.1。
# Orin Nano、Orin NX、AGX Orin 在 JetPack 5.1.4 上是 TensorRT 8.5.2，在 JetPack 6.1 与 6.2.x 上是 TensorRT 10.3.0。
BOARDS = {
    "jetson-nano": "Jetson Nano（Maxwell，JetPack 4.6.x）",
    "orin-nano": "Jetson Orin Nano",
    "orin-nx": "Jetson Orin NX",
    "agx-orin": "Jetson AGX Orin",
}
TENSORRT_VERSIONS = {
    "8.2.1": "TensorRT 8.2.1（JetPack 4.6.x，仅 Jetson Nano）",
    "8.5.2": "TensorRT 8.5.2（JetPack 5.1.x，Orin 系列）",
    "10.3.0": "TensorRT 10.3.0（JetPack 6.1 / 6.2.x，Orin 系列）",
}
MATRIX = {
    "jetson-nano": {"8.2.1"},
    "orin-nano": {"8.5.2", "10.3.0"},
    "orin-nx": {"8.5.2", "10.3.0"},
    "agx-orin": {"8.5.2", "10.3.0"},
}
PRECISIONS = {
    "fp32": "FP32（trtexec 默认）",
    "fp16": "FP16（trtexec --fp16）",
}


@dataclass(frozen=True)
class JetsonHost:
    trtexec: str
    device_model: str
    tensorrt_version: str


def locate() -> JetsonHost | None:
    trtexec = vendor_common.executable_from_env(
        "TRTEXEC",
        "trtexec",
        extra=[Path("/usr/src/tensorrt/bin/trtexec")],
    )
    if trtexec is None:
        return None
    return JetsonHost(str(trtexec), vendor_common.device_model(), vendor_common.tensorrt_version())


def versions_match(host: str, requested: str) -> bool:
    host_parts = _numeric(host)
    requested_parts = _numeric(requested)
    if not host_parts or not requested_parts:
        return False
    return host_parts[: len(requested_parts)] == requested_parts


def board_matches(device_model: str, board: str) -> bool:
    text = device_model.lower()
    if board == "jetson-nano":
        return "jetson nano" in text and "orin" not in text
    if board == "orin-nano":
        return "orin nano" in text
    if board == "orin-nx":
        return "orin nx" in text
    if board == "agx-orin":
        return "agx orin" in text
    return False


def _numeric(text: str) -> tuple[int, ...]:
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", text) or re.search(r"(\d+)\.(\d+)", text)
    if match is None:
        return ()
    return tuple(int(part) for part in match.groups())


class NvidiaJetsonPlugin:
    id = "nvidia_jetson"
    display_name = "NVIDIA Jetson TensorRT"
    description = (
        "在目标 Jetson 本机用 trtexec 把 ONNX 建成 TensorRT engine。"
        "engine 不能拿到另一块板或另一个 TensorRT 版本上用。"
        "没有对应工具链或当前机器不是所选开发板时，转换失败，不会凭空写出 engine。"
    )
    soc_family = "nvidia-jetson"
    kind = "vendor"
    vendor = "nvidia"
    implemented = True
    docs_url = DOCS
    install_hint = (
        "未检测到 trtexec。转换没有执行，不会生成 engine。"
        "请在目标板安装对应 JetPack 自带的 TensorRT，或设置 TRTEXEC 为该板上的 trtexec。"
        f"JetPack：{JETPACK_DOCS} 。trtexec：{DOCS}"
    )
    config_schema = {
        "fields": [
            vendor_common.select_field("target", "目标板", list(BOARDS.items()), "orin-nano"),
            vendor_common.select_field("tensorrt_version", "TensorRT 版本", list(TENSORRT_VERSIONS.items()), "10.3.0"),
            vendor_common.select_field("precision", "精度", list(PRECISIONS.items()), "fp16"),
        ]
    }

    def convert(self, ctx: ConvertContext) -> ConvertResult:
        board = vendor_common.require_choice(ctx.config, "target", BOARDS, "目标板")
        version = vendor_common.require_choice(ctx.config, "tensorrt_version", TENSORRT_VERSIONS, "TensorRT 版本")
        precision = vendor_common.require_choice(ctx.config, "precision", PRECISIONS, "精度")
        if version not in MATRIX[board]:
            allowed = "、".join(sorted(MATRIX[board]))
            raise ValueError(f"{BOARDS[board]} 的官方 JetPack 没有 TensorRT {version}。可选版本：{allowed}。")
        host = locate()
        if host is None:
            raise RuntimeError(self.install_hint)
        if not host.tensorrt_version:
            raise RuntimeError(
                "找到了 trtexec，但没有读到 TensorRT 版本。不能确认这份 engine 属于所选开发板，转换已停止。"
                f" 文档：{DOCS}"
            )
        if not versions_match(host.tensorrt_version, version):
            raise RuntimeError(
                f"本机 TensorRT 是 {host.tensorrt_version}，与所选 {version} 不一致。"
                "engine 与 TensorRT 版本绑定，不能在这台机器上生成该版本的可上板文件。"
            )
        if not board_matches(host.device_model, board):
            seen = host.device_model or "没有读到 /proc/device-tree/model"
            raise RuntimeError(
                f"当前机器不是 {BOARDS[board]}（设备标识：{seen}）。"
                "没有目标板时不能凭空生成可上板的 engine。请在该开发板上安装对应 JetPack 后再转换。"
            )
        ctx.log(f"trtexec，板卡 {board}，TensorRT {host.tensorrt_version}，精度 {precision}。")
        check_onnx(ctx.onnx_path)
        output = ctx.work_dir / "model.engine"
        argv = [host.trtexec, f"--onnx={ctx.onnx_path}", f"--saveEngine={output}"]
        if precision == "fp16":
            argv.append("--fp16")
        started = time.time()
        vendor_common.run_command(argv, ctx.work_dir, ctx.log)
        if not output.is_file() or output.stat().st_mtime + 1 < started:
            raise RuntimeError("trtexec 已返回，但没有生成 model.engine。")
        manifest = {
            "plugin": self.id,
            "display_name": self.display_name,
            "vendor": self.vendor,
            "soc_family": self.soc_family,
            "kind": self.kind,
            "target": board,
            "target_label": BOARDS[board],
            "tensorrt_version": version,
            "host_tensorrt_version": host.tensorrt_version,
            "device_model": host.device_model,
            "toolchain": "tensorrt-trtexec",
            "docs": DOCS,
            "precision": precision,
            "artifact": output.name,
            "format": "engine",
            "note": "此 engine 只适用于生成它的这台设备和这个 TensorRT 版本，不能拷到其他 Jetson 上使用。",
        }
        package = write_package(ctx.work_dir, [output], manifest)
        ctx.log(f"已生成 {package.name}")
        return ConvertResult(package_path=package, manifest=manifest)
