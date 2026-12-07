"""厂商芯片插件：目标取值、缺工具链时的失败，以及 mock 工具链下的包契约。"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import onnx
import pytest
from fastapi.testclient import TestClient
from onnx import TensorProto, helper
from PIL import Image

from app.config import settings
from app.database import SessionLocal, init_db
from app.main import app
from app.models import Artifact, TrainJob, new_id, now_iso
from app.plugins import amlogic_acuity, amlogic_amlnn, horizon_mapper, nvidia_jetson, rockchip_rknn1, rockchip_rknn2, vendor_common
from app.plugins.amlogic_acuity import AcuityTool, AmlogicAcuityPlugin
from app.plugins.amlogic_amlnn import AmlogicAmlnnPlugin
from app.plugins.base import ConvertContext
from app.plugins.horizon_mapper import HorizonMapperPlugin
from app.plugins.nvidia_jetson import JetsonHost, NvidiaJetsonPlugin
from app.plugins.registry import get_plugin, list_plugins
from app.plugins.rockchip_rknn1 import RockchipRknn1Plugin
from app.plugins.rockchip_rknn2 import RockchipRknn2Plugin
from app.services.runner import execute_convert
from tests.support import login

VENDOR_IDS = {
    "rockchip_rknn2",
    "rockchip_rknn1",
    "amlogic_amlnn",
    "amlogic_acuity",
    "nvidia_jetson",
    "horizon_hb_mapper",
}
TOOL_ENV = [
    "RKNN_TOOLKIT2_PYTHON",
    "RKNN_TOOLKIT_PYTHON",
    "AMLNN_PYTHON",
    "AML_NPU_SDK",
    "AML_NPU_CONVERT",
    "TRTEXEC",
    "HB_MAPPER",
    "KMLOPS_PLUGINS",
]


def _clear_tool_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in TOOL_ENV:
        monkeypatch.delenv(key, raising=False)


def _write_onnx(path: Path) -> None:
    node = helper.make_node("Identity", ["x"], ["y"])
    graph = helper.make_graph(
        [node],
        "tiny",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 8, 8])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))


def _ctx(tmp_path: Path, config: dict, *, images: bool = True) -> ConvertContext:
    onnx_path = tmp_path / "model.onnx"
    _write_onnx(onnx_path)
    calibration = None
    if images:
        calibration = tmp_path / "images"
        calibration.mkdir()
        Image.new("RGB", (8, 8), (12, 24, 36)).save(calibration / "sample.png")
    work = tmp_path / "work"
    work.mkdir()
    return ConvertContext(
        job_id="vendor-test",
        onnx_path=onnx_path,
        meta={"task": "classification"},
        calibration_dir=calibration,
        config=config,
        work_dir=work,
        log=lambda _line: None,
    )


def _option_values(plugin, key: str) -> list[str]:
    field = next(item for item in plugin.config_schema["fields"] if item["key"] == key)
    values = []
    for option in field["options"]:
        values.append(option["value"] if isinstance(option, dict) else option)
    return values


def _manifest(result) -> dict:
    with zipfile.ZipFile(result.package_path) as handle:
        names = set(handle.namelist())
        body = json.loads(handle.read("manifest.json"))
    assert body["artifact"] in names
    assert body["kind"] == "vendor"
    return body


def test_catalog_lists_official_targets() -> None:
    plugins = {plugin.id: plugin for plugin in list_plugins()}
    assert VENDOR_IDS <= set(plugins)
    assert [plugin.id for plugin in list_plugins()][:4] == ["generic_ort", "dynamic_int8", "fp16", "static_int8"]
    assert all(len(plugin_id) <= 40 for plugin_id in plugins)
    rknn2 = _option_values(plugins["rockchip_rknn2"], "target")
    assert rknn2 == [
        "rk3588",
        "rk3576",
        "rk3568",
        "rk3566",
        "rk3562",
        "rv1103",
        "rv1103b",
        "rv1106",
        "rv1106b",
        "rv1126b",
        "rk2118",
    ]
    assert "rk3588s" not in rknn2
    assert "RK3588S" in next(item["label"] for item in plugins["rockchip_rknn2"].config_schema["fields"][0]["options"] if item["value"] == "rk3588")
    assert _option_values(plugins["rockchip_rknn1"], "target") == ["rk3399pro", "rv1126", "rv1109", "rk1808"]
    assert _option_values(plugins["amlogic_amlnn"], "target") == ["a311d2", "s905x5", "a311y3", "c305x2", "a123x"]
    assert _option_values(plugins["amlogic_acuity"], "target") == ["a311d", "s905d3"]
    assert _option_values(plugins["nvidia_jetson"], "target") == ["jetson-nano", "orin-nano", "orin-nx", "agx-orin"]
    assert _option_values(plugins["nvidia_jetson"], "tensorrt_version") == ["8.2.1", "8.5.2", "10.3.0"]
    assert _option_values(plugins["horizon_hb_mapper"], "target") == ["bayes-e", "bernoulli2", "bayes"]
    for plugin in plugins.values():
        if getattr(plugin, "kind", "") == "vendor":
            assert plugin.install_hint
            assert plugin.docs_url.startswith("https://")


def test_plugins_can_still_be_appended_with_the_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KMLOPS_PLUGINS", "app.plugins.rockchip_rknn2:RockchipRknn2Plugin")
    loaded = list_plugins()
    assert [plugin.id for plugin in loaded].count("rockchip_rknn2") == 1


def test_unknown_chip_codes_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="rk3588"):
        RockchipRknn2Plugin().convert(_ctx(tmp_path / "a", {"target": "rk3588s", "precision": "fp"}))
    with pytest.raises(ValueError):
        RockchipRknn1Plugin().convert(_ctx(tmp_path / "b", {"target": "rk3588", "precision": "fp"}))
    with pytest.raises(ValueError):
        AmlogicAmlnnPlugin().convert(_ctx(tmp_path / "c", {"target": "a311d", "quantized_dtype": "w8a8"}))
    with pytest.raises(ValueError):
        NvidiaJetsonPlugin().convert(_ctx(tmp_path / "d", {"target": "jetson-nano", "tensorrt_version": "10.3.0", "precision": "fp16"}))
    with pytest.raises(ValueError):
        HorizonMapperPlugin().convert(_ctx(tmp_path / "e", {"target": "nash-e", "calibration": "skip"}))


def test_rk2118_and_amlogic_dtype_follow_the_docs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="RK2118"):
        RockchipRknn2Plugin().convert(_ctx(tmp_path / "a", {"target": "rk2118", "precision": "int8"}))
    with pytest.raises(ValueError, match="w8a16"):
        AmlogicAmlnnPlugin().convert(_ctx(tmp_path / "b", {"target": "a311d2", "quantized_dtype": "w8a16"}))


def test_missing_toolchain_fails_clearly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_tool_env(monkeypatch)
    cases = [
        (RockchipRknn2Plugin(), {"target": "rk3588", "precision": "fp"}, "rknn-toolkit2"),
        (RockchipRknn1Plugin(), {"target": "rv1126", "precision": "fp"}, "rknn-toolkit"),
        (AmlogicAmlnnPlugin(), {"target": "a311d2", "quantized_dtype": "w8a8"}, "amlnn"),
        (AmlogicAcuityPlugin(), {"target": "s905d3"}, "aml_npu_sdk"),
        (NvidiaJetsonPlugin(), {"target": "orin-nano", "tensorrt_version": "10.3.0", "precision": "fp16"}, "trtexec"),
        (HorizonMapperPlugin(), {"target": "bayes-e", "calibration": "skip"}, "hb_mapper"),
    ]
    for plugin, config, needle in cases:
        with pytest.raises(RuntimeError) as caught:
            plugin.convert(_ctx(tmp_path / plugin.id, config, images=False))
        message = str(caught.value)
        assert needle in message
        assert "https://" in message
        assert "没有" in message or "未检测" in message


def test_cloud_image_has_no_vendor_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_tool_env(monkeypatch)
    assert rockchip_rknn2.locate() is None
    assert rockchip_rknn1.locate() is None
    assert amlogic_amlnn.locate() is None
    assert amlogic_acuity.locate() is None
    assert nvidia_jetson.locate() is None
    assert horizon_mapper.locate() is None


def test_rknn_mock_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[str]] = []

    def fake_run(argv: list[str], cwd: Path, log) -> None:
        seen.append(argv)
        log("mock rknn")
        Path(argv[4]).write_bytes(b"RKNN")

    monkeypatch.setattr(rockchip_rknn2, "locate", lambda: "/usr/bin/python-rknn2")
    monkeypatch.setattr(vendor_common, "run_command", fake_run)
    result = RockchipRknn2Plugin().convert(_ctx(tmp_path, {"target": "rk3566", "precision": "fp"}))
    body = _manifest(result)
    assert body["target"] == "rk3566"
    assert body["format"] == "rknn"
    assert body["toolchain"] == "rknn-toolkit2"
    assert seen[0][0] == "/usr/bin/python-rknn2"
    assert "rk3566" in seen[0]
    assert "int8" not in seen[0][4:]


def test_rknn1_mock_uses_a_separate_interpreter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[str]] = []

    def fake_run(argv: list[str], cwd: Path, log) -> None:
        seen.append(argv)
        Path(argv[4]).write_bytes(b"RKNN1")

    monkeypatch.setattr(rockchip_rknn1, "locate", lambda: "/opt/rknn1/bin/python")
    monkeypatch.setattr(vendor_common, "run_command", fake_run)
    result = RockchipRknn1Plugin().convert(_ctx(tmp_path, {"target": "rk1808", "precision": "fp"}))
    body = _manifest(result)
    assert body["toolchain"] == "rknn-toolkit"
    assert body["target"] == "rk1808"
    assert seen[0][0] == "/opt/rknn1/bin/python"
    assert seen[0][5] == "rk1808"


def test_amlnn_mock_uses_product_pid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[str]] = []

    def fake_run(argv: list[str], cwd: Path, log) -> None:
        seen.append(argv)
        (Path(argv[4]) / "model.adla").write_bytes(b"ADLA")

    monkeypatch.setattr(amlogic_amlnn, "locate", lambda: "/opt/amlnn/bin/python")
    monkeypatch.setattr(vendor_common, "run_command", fake_run)
    result = AmlogicAmlnnPlugin().convert(_ctx(tmp_path, {"target": "a123x", "quantized_dtype": "w8a16"}))
    body = _manifest(result)
    assert body["format"] == "adla"
    assert body["platform_id"] == "008"
    assert body["product_pid"] == "PRODUCT_PID0XA008"
    assert "008" in body["note"]
    assert "PRODUCT_PID0XA008" in seen[0]
    assert "w8a16" in seen[0]


def test_legacy_acuity_mock_maps_boards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[str]] = []

    def fake_run(argv: list[str], cwd: Path, log) -> None:
        seen.append(argv)
        (cwd / "model.nb").write_bytes(b"NB")

    tool = tmp_path / "convert"
    tool.write_text("#!/usr/bin/env python\n", encoding="utf-8")
    monkeypatch.setattr(amlogic_acuity, "locate", lambda: AcuityTool("convert", tool))
    monkeypatch.setattr(vendor_common, "run_command", fake_run)
    result = AmlogicAcuityPlugin().convert(_ctx(tmp_path / "run", {"target": "s905d3"}))
    body = _manifest(result)
    assert body["format"] == "nb"
    assert body["kboard"] == "VIM3L"
    assert "VIM3L" in seen[0]
    assert "asymmetric_affine" in seen[0]


def test_pegasus_export_uses_the_documented_optimize_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[str]] = []

    def fake_run(argv: list[str], cwd: Path, log) -> None:
        seen.append(argv)
        if "ovxlib" in argv:
            (cwd / "network_binary.nb").write_bytes(b"NB")

    pegasus = tmp_path / "pegasus.py"
    pegasus.write_text("print('pegasus')\n", encoding="utf-8")
    vcmd = tmp_path / "vcmdtools"
    vcmd.mkdir()
    monkeypatch.setattr(amlogic_acuity, "locate", lambda: AcuityTool("pegasus", pegasus, vcmd))
    monkeypatch.setattr(vendor_common, "run_command", fake_run)
    result = AmlogicAcuityPlugin().convert(_ctx(tmp_path / "run", {"target": "a311d"}))
    body = _manifest(result)
    assert body["optimize"] == "VIPNANOQI_PID0X88"
    assert body["tool"] == "pegasus"
    export = next(argv for argv in seen if "ovxlib" in argv)
    assert "VIPNANOQI_PID0X88" in export
    assert "uint8" in seen[2]


def test_jetson_refuses_a_mismatched_board_or_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    called = {"run": False}

    def fake_run(*_args, **_kwargs) -> None:
        called["run"] = True

    monkeypatch.setattr(vendor_common, "run_command", fake_run)
    monkeypatch.setattr(
        nvidia_jetson,
        "locate",
        lambda: JetsonHost("/usr/bin/trtexec", "NVIDIA Jetson AGX Orin Developer Kit", "8.5.2"),
    )
    with pytest.raises(RuntimeError, match="不是"):
        NvidiaJetsonPlugin().convert(
            _ctx(tmp_path / "board", {"target": "orin-nano", "tensorrt_version": "8.5.2", "precision": "fp32"})
        )
    monkeypatch.setattr(
        nvidia_jetson,
        "locate",
        lambda: JetsonHost("/usr/bin/trtexec", "NVIDIA Jetson Nano Developer Kit", "8.5.2"),
    )
    with pytest.raises(RuntimeError, match="不一致"):
        NvidiaJetsonPlugin().convert(
            _ctx(tmp_path / "version", {"target": "jetson-nano", "tensorrt_version": "8.2.1", "precision": "fp16"})
        )
    assert called["run"] is False


def test_jetson_mock_engine_records_the_board(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[str]] = []

    def fake_run(argv: list[str], cwd: Path, log) -> None:
        seen.append(argv)
        engine = next(Path(arg.split("=", 1)[1]) for arg in argv if arg.startswith("--saveEngine="))
        engine.write_bytes(b"ENGINE")

    monkeypatch.setattr(
        nvidia_jetson,
        "locate",
        lambda: JetsonHost("/usr/src/tensorrt/bin/trtexec", "NVIDIA Jetson Orin Nano Developer Kit", "10.3.0"),
    )
    monkeypatch.setattr(vendor_common, "run_command", fake_run)
    result = NvidiaJetsonPlugin().convert(
        _ctx(tmp_path, {"target": "orin-nano", "tensorrt_version": "10.3.0", "precision": "fp16"})
    )
    body = _manifest(result)
    assert body["format"] == "engine"
    assert body["tensorrt_version"] == "10.3.0"
    assert "Orin Nano" in body["device_model"]
    assert "--fp16" in seen[0]
    assert any(arg.startswith("--onnx=") for arg in seen[0])


def test_horizon_mock_writes_march_and_skips_accuracy_claim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(argv: list[str], cwd: Path, log) -> None:
        assert argv[1:4] == ["makertbin", "--config", str(cwd / "hb_mapper.yaml")]
        text = (cwd / "hb_mapper.yaml").read_text(encoding="utf-8")
        assert "march: 'bayes-e'" in text
        assert "calibration_type: 'skip'" in text
        dest = cwd / "mapper_out" / "model.bin"
        dest.parent.mkdir()
        dest.write_bytes(b"BIN")

    monkeypatch.setattr(horizon_mapper, "locate", lambda: Path("/opt/oe/hb_mapper"))
    monkeypatch.setattr(vendor_common, "run_command", fake_run)
    result = HorizonMapperPlugin().convert(_ctx(tmp_path, {"target": "bayes-e", "calibration": "skip"}, images=False))
    body = _manifest(result)
    assert body["format"] == "bin"
    assert body["march"] == "bayes-e"
    assert "不能用来核对精度" in body["note"]


def test_horizon_default_calibration_requires_images(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(horizon_mapper, "locate", lambda: Path("/opt/oe/hb_mapper"))
    with pytest.raises(RuntimeError, match="校准"):
        HorizonMapperPlugin().convert(_ctx(tmp_path, {"target": "bayes", "calibration": "default"}, images=False))


def test_toolchain_that_returns_without_a_file_is_a_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rockchip_rknn2, "locate", lambda: "/usr/bin/python-rknn2")
    monkeypatch.setattr(vendor_common, "run_command", lambda *_args, **_kwargs: None)
    with pytest.raises(RuntimeError, match="没有生成"):
        RockchipRknn2Plugin().convert(_ctx(tmp_path, {"target": "rk3588", "precision": "fp"}))


def test_api_missing_toolchain_and_mocked_registration(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_tool_env(monkeypatch)
    init_db()
    with TestClient(app) as client:
        login(client)
        sample = client.post("/api/datasets/sample")
        assert sample.status_code == 200, sample.text
        created = client.post(
            "/api/jobs",
            json={"dataset_id": sample.json()["id"], "task": "classification", "framework": "pytorch", "config": {"epochs": 1}},
        )
        assert created.status_code == 200, created.text
        job_id = created.json()["id"]
        artifact_id = _store_onnx(job_id)
        evaluated = client.post(f"/api/jobs/{job_id}/evaluate", json={})
        assert evaluated.status_code == 200, evaluated.text
        assert evaluated.json()["gate_status"] == "passed"
        exported = client.post(f"/api/jobs/{job_id}/export")
        assert exported.status_code == 200, exported.text

        catalog = client.get("/api/plugins").json()
        assert VENDOR_IDS <= {item["id"] for item in catalog}
        rknn = next(item for item in catalog if item["id"] == "rockchip_rknn2")
        assert rknn["vendor"] == "rockchip"
        assert any(option["value"] == "rk3588" for option in rknn["config_schema"]["fields"][0]["options"])

        missing = client.post(
            "/api/convert-jobs",
            json={"artifact_id": artifact_id, "plugin_id": "horizon_hb_mapper", "config": {"target": "bernoulli2", "calibration": "skip"}},
        )
        assert missing.status_code == 200, missing.text
        execute_convert(missing.json()["id"])
        failed = client.get(f"/api/convert-jobs/{missing.json()['id']}").json()
        assert failed["status"] == "failed"
        assert "hb_mapper" in failed["error"]
        assert "https://" in failed["error"]

        def fake_run(argv: list[str], cwd: Path, log) -> None:
            Path(argv[4]).write_bytes(b"RKNN")

        monkeypatch.setattr(rockchip_rknn2, "locate", lambda: "/usr/bin/python-rknn2")
        monkeypatch.setattr(vendor_common, "run_command", fake_run)
        created_job = client.post(
            "/api/convert-jobs",
            json={"artifact_id": artifact_id, "plugin_id": "rockchip_rknn2", "config": {"target": "rk3576", "precision": "fp"}},
        )
        assert created_job.status_code == 200, created_job.text
        convert_id = created_job.json()["id"]
        execute_convert(convert_id)
        done = client.get(f"/api/convert-jobs/{convert_id}").json()
        assert done["status"] == "succeeded", done["error"]
        package = client.get(f"/api/convert-jobs/{convert_id}/download")
        assert package.status_code == 200
        assert package.content[:2] == b"PK"
        with zipfile.ZipFile(io.BytesIO(package.content)) as handle:
            manifest = json.loads(handle.read("manifest.json"))
            assert "model.rknn" in handle.namelist()
        assert manifest["target"] == "rk3576"
        assert manifest["format"] == "rknn"
        assert manifest["artifact"] == "model.rknn"

        registered = client.post(
            "/api/registry",
            json={"name": "厂商插件示例", "job_id": job_id, "kind": "package", "convert_job_id": convert_id, "note": "mock rknn"},
        )
        assert registered.status_code == 200, registered.text
        assert registered.json()["active_version"] == 1
        assert registered.json()["versions"][0]["kind"] == "package"


def _store_onnx(job_id: str) -> str:
    assert SessionLocal is not None
    artifact_id = new_id()
    relative = f"artifacts/{artifact_id}/model.onnx"
    path = settings.data_dir / relative
    _write_onnx(path)
    db = SessionLocal()
    try:
        job = db.get(TrainJob, job_id)
        assert job is not None
        db.add(
            Artifact(
                id=artifact_id,
                job_id=job.id,
                dataset_id=job.dataset_id,
                version=job.version,
                task=job.task,
                framework=job.framework,
                storage_path=relative,
                size_bytes=path.stat().st_size,
                meta_json="{}",
                created_at=now_iso(),
            )
        )
        job.status = "succeeded"
        job.artifact_id = artifact_id
        job.metrics_json = json.dumps([{"epoch": 1, "epochs": 1, "loss": 1.0, "accuracy": 0.5}])
        job.finished_at = now_iso()
        db.commit()
    finally:
        db.close()
    return artifact_id
