"""地平线 / D-Robotics Open Explorer 的 hb_mapper。产物为 .bin。"""

from __future__ import annotations

import time

from app.plugins import vendor_common
from app.plugins.base import ConvertContext, ConvertResult
from app.plugins.common import check_onnx, write_package

DOCS = "https://developer.d-robotics.cc/oe_x5_doc/"

# march 取值来自 hb_mapper checker / makertbin 文档。
MARCHES = {
    "bayes-e": "旭日 X5 / Sunrise 5（RDK X5，march bayes-e）",
    "bernoulli2": "X3（march bernoulli2，官方文档中 X/J3 系列共用）",
    "bayes": "征程 J5（march bayes）",
}
CALIBRATIONS = {
    "default": "default（需要校准图片，官方建议先试这个）",
    "skip": "skip（官方的随机校准，只适合看结构，不能用来对精度）",
}


def locate():
    return vendor_common.executable_from_env("HB_MAPPER", "hb_mapper")


def _quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _yaml(ctx: ConvertContext, march: str, calibration: str, input_name: str, input_shape: str, calib_dir: str) -> str:
    lines = [
        "model_parameters:",
        f"  onnx_model: {_quote(str(ctx.onnx_path))}",
        f"  march: {_quote(march)}",
        "  output_model_file_prefix: 'model'",
        f"  working_dir: {_quote(str(ctx.work_dir / 'mapper_out'))}",
        "input_parameters:",
        f"  input_name: {_quote(input_name)}",
        "  input_type_train: 'rgb'",
        "  input_layout_train: 'NCHW'",
        "  input_type_rt: 'rgb'",
        "  input_layout_rt: 'NCHW'",
    ]
    if input_shape:
        lines.append(f"  input_shape: {_quote(input_shape)}")
    lines.append("calibration_parameters:")
    if calibration == "skip":
        lines.append("  calibration_type: 'skip'")
    else:
        lines.extend(
            [
                f"  cal_data_dir: {_quote(calib_dir)}",
                "  cal_data_type: 'uint8'",
                "  preprocess_on: True",
                "  calibration_type: 'default'",
            ]
        )
    lines.extend(
        [
            "compiler_parameters:",
            "  compile_mode: 'latency'",
            "  optimize_level: 'O2'",
        ]
    )
    return "\n".join(lines) + "\n"


class HorizonMapperPlugin:
    id = "horizon_hb_mapper"
    display_name = "地平线 hb_mapper"
    description = (
        "用 Open Explorer 的 hb_mapper makertbin 把 ONNX 转成 .bin。"
        "旭日 X5 的 march 是 bayes-e，X3 是 bernoulli2，征程 J5 是 bayes。"
        "未安装 hb_mapper 时转换失败。"
    )
    soc_family = "horizon-bpu"
    kind = "vendor"
    vendor = "horizon"
    implemented = True
    docs_url = DOCS
    install_hint = (
        "未检测到 hb_mapper。转换没有执行，不会生成 .bin。"
        "请安装与目标芯片对应的 Open Explorer，并保证 hb_mapper 在 PATH 中，或设置 HB_MAPPER。"
        f"X5 文档：{DOCS}"
    )
    config_schema = {
        "fields": [
            vendor_common.select_field("target", "目标型号", list(MARCHES.items()), "bayes-e"),
            vendor_common.select_field("calibration", "校准", list(CALIBRATIONS.items()), "default"),
        ]
    }

    def convert(self, ctx: ConvertContext) -> ConvertResult:
        march = vendor_common.require_choice(ctx.config, "target", MARCHES, "目标型号")
        calibration = vendor_common.require_choice(ctx.config, "calibration", CALIBRATIONS, "校准")
        mapper = locate()
        if mapper is None:
            raise RuntimeError(self.install_hint)
        images = vendor_common.image_files(ctx.calibration_dir)
        if calibration == "default" and not images:
            raise RuntimeError("default 校准需要图片。没有图片时请改用官方的 skip，并知道那份 .bin 不能用来对精度。")
        model = check_onnx(ctx.onnx_path)
        tensor = model.graph.input[0]
        input_name = tensor.name or "input"
        dims = [dim.dim_value for dim in tensor.type.tensor_type.shape.dim]
        input_shape = ""
        if dims and all(isinstance(dim, int) and dim > 0 for dim in dims):
            input_shape = "x".join(str(dim) for dim in dims)
        calib_dir = ""
        if calibration == "default":
            calib_dir = str(vendor_common.stage_images(images, ctx.work_dir / "calibration_data"))
        config_path = ctx.work_dir / "hb_mapper.yaml"
        config_path.write_text(_yaml(ctx, march, calibration, input_name, input_shape, calib_dir), encoding="utf-8")
        ctx.log(f"hb_mapper makertbin，march={march}，校准 {calibration}。")
        started = time.time()
        vendor_common.run_command(
            [str(mapper), "makertbin", "--config", str(config_path), "--model-type", "onnx"],
            ctx.work_dir,
            ctx.log,
        )
        produced = vendor_common.newest_file([ctx.work_dir / "mapper_out", ctx.work_dir], ".bin", started)
        if produced is None:
            raise RuntimeError("hb_mapper 已返回，但没有生成 .bin。")
        output = ctx.work_dir / "model.bin"
        if produced.resolve() != output.resolve():
            output.write_bytes(produced.read_bytes())
        note = "产物一般是 .bin，并且 march 必须和芯片一致。"
        if calibration == "skip":
            note += " 本次使用官方 skip 校准，不能用来核对精度。"
        if march == "bernoulli2":
            note += " bernoulli2 在官方文档里同时对应 X/J3 系列，这里按 X3 提供。"
        manifest = {
            "plugin": self.id,
            "display_name": self.display_name,
            "vendor": self.vendor,
            "soc_family": self.soc_family,
            "kind": self.kind,
            "target": march,
            "target_label": MARCHES[march],
            "march": march,
            "toolchain": "hb_mapper",
            "docs": DOCS,
            "calibration": calibration,
            "artifact": output.name,
            "format": "bin",
            "note": note,
        }
        package = write_package(ctx.work_dir, [output], manifest)
        ctx.log(f"已生成 {package.name}")
        return ConvertResult(package_path=package, manifest=manifest)
