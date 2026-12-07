from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import onnx
import pytest
from fastapi.testclient import TestClient

pytest.importorskip("torch")

from app.database import init_db
from app.labelstudio.convert import documents_from_export, merge_documents
from app.main import app
from app.plugins.registry import list_plugins
from app.services.runner import execute_convert, execute_train
from tests.support import login

ROOT = Path(__file__).resolve().parents[2]


def test_label_studio_export_maps_choices_and_spans() -> None:
    exported = [
        {
            "id": 1,
            "data": {"text": "今天的示例句子。", "doc_id": "doc-1"},
            "annotations": [
                {
                    "result": [
                        {"type": "choices", "from_name": "labels", "value": {"choices": ["陈述"]}},
                        {"type": "labels", "from_name": "spans", "value": {"start": 0, "end": 2, "labels": ["时间"]}},
                    ]
                }
            ],
        },
        {"id": 2, "data": {"text": "没有提交。", "doc_id": "doc-2"}, "annotations": []},
    ]
    pulled = documents_from_export(exported)
    assert pulled == [
        {"id": "doc-1", "text": "今天的示例句子。", "labels": ["陈述"], "spans": [{"start": 0, "end": 2, "label": "时间"}]}
    ]
    merged = merge_documents(
        [
            {"id": "doc-1", "text": "今天的示例句子。", "labels": ["note"], "spans": []},
            {"id": "doc-2", "text": "没有提交。", "labels": [], "spans": []},
        ],
        pulled,
    )
    assert merged[0]["labels"] == ["陈述"]
    assert merged[1]["labels"] == []
    assert merged[1]["text"] == "没有提交。"


def test_text_simulate_and_external_refusal() -> None:
    init_db()
    with TestClient(app) as client:
        login(client)
        dataset = client.post("/api/datasets/sample-text")
        assert dataset.status_code == 200, dataset.text
        dataset_id = dataset.json()["id"]
        refused = client.post(f"/api/datasets/{dataset_id}/text-annotation", json={"annotator_id": "external"})
        assert refused.status_code == 501
        assert "JSONL" in refused.json()["detail"]
        created = client.post(f"/api/datasets/{dataset_id}/annotation-tasks", json={"mode": "simulate"})
        assert created.status_code == 200, created.text
        assert created.json()["tool"] == "label_studio"
        frozen = client.post(f"/api/annotation-tasks/{created.json()['id']}/simulate")
        assert frozen.status_code == 200, frozen.text
        assert frozen.json()["status"] == "frozen"
        version = frozen.json()["result_version"]
        body = client.get(f"/api/datasets/{dataset_id}/versions/{version}")
        assert body.json()["documents"][0]["labels"]


def test_ocr_stays_out_of_label_studio_and_text_training() -> None:
    init_db()
    with TestClient(app) as client:
        login(client)
        created = client.post(
            "/api/datasets/import-text",
            data={"name": "图像文字", "text_kind": "ocr"},
            files={"documents": ("ocr.jsonl", '{"id":"l1","text":"门牌","image":"a.png","bbox":[1,2,3,4]}\n'.encode(), "application/jsonl")},
        )
        assert created.status_code == 200, created.text
        dataset_id = created.json()["id"]
        blocked = client.post(f"/api/datasets/{dataset_id}/annotation-tasks", json={"mode": "simulate"})
        assert blocked.status_code == 422
        assert "CVAT" in blocked.json()["detail"]
        trained = client.post(
            "/api/jobs",
            json={"dataset_id": dataset_id, "task": "text_classification", "framework": "pytorch", "config": {}},
        )
        assert trained.status_code == 422


def test_label_studio_webhook_freezes_when_every_document_is_labeled() -> None:
    init_db()
    server = _FakeLabelStudio()
    server.start()
    previous = {key: os.environ.get(key) for key in _LS_ENV}
    os.environ["KMLOPS_LABEL_STUDIO_URL"] = server.url
    os.environ["KMLOPS_LABEL_STUDIO_UI_URL"] = server.url
    os.environ["KMLOPS_LABEL_STUDIO_USERNAME"] = "labelstudio"
    os.environ["KMLOPS_LABEL_STUDIO_PASSWORD"] = "labelstudio-local"
    os.environ["KMLOPS_LABEL_STUDIO_WEBHOOK_SECRET"] = "ls-secret"
    os.environ["KMLOPS_PUBLIC_API_URL"] = "http://api:47121"
    os.environ["KMLOPS_LABEL_STUDIO_MODE"] = "live"
    try:
        with TestClient(app) as client:
            login(client)
            dataset = client.post("/api/datasets/sample-text")
            assert dataset.status_code == 200, dataset.text
            dataset_id = dataset.json()["id"]
            created = client.post(f"/api/datasets/{dataset_id}/annotation-tasks", json={})
            assert created.status_code == 200, created.text
            assert created.json()["mode"] == "live"
            assert created.json()["external_id"] == "9"
            payload = {"action": "ANNOTATION_UPDATED", "project": {"id": 9}}
            raw = json.dumps(payload).encode()
            rejected = client.post("/api/label-studio/webhook", content=raw)
            assert rejected.status_code == 401
            accepted = client.post("/api/label-studio/webhook", content=raw, headers={"X-Kmlops-Token": "ls-secret"})
            assert accepted.status_code == 200, accepted.text
            assert accepted.json()["frozen"] is True
            version = accepted.json()["version"]
            documents = client.get(f"/api/datasets/{dataset_id}/versions/{version}").json()["documents"]
            first = next(item for item in documents if item["id"] == "t1")
            assert first["labels"] == ["已标注"]
            assert first["spans"][0]["label"] == "时间"
            again = client.post("/api/label-studio/webhook", content=raw, headers={"X-Kmlops-Token": "ls-secret"})
            assert again.json().get("idempotent") is True
    finally:
        server.stop()
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_video_and_text_train_through_gate_export_and_registry() -> None:
    init_db()
    with TestClient(app) as client:
        login(client)
        video = client.post("/api/datasets/sample-video")
        assert video.status_code == 200, video.text
        text = client.post("/api/datasets/sample-text")
        assert text.status_code == 200, text.text
        jobs = []
        for dataset_id, task in (
            (video.json()["id"], "video_tracking"),
            (video.json()["id"], "video_action"),
            (text.json()["id"], "text_classification"),
            (text.json()["id"], "sequence_labeling"),
        ):
            created = client.post(
                "/api/jobs",
                json={
                    "dataset_id": dataset_id,
                    "task": task,
                    "framework": "pytorch",
                    "config": {"epochs": 1, "batch_size": 4, "image_size": 64, "max_len": 32, "learning_rate": 0.05},
                },
            )
            assert created.status_code == 200, created.text
            execute_train(created.json()["id"])
            detail = client.get(f"/api/jobs/{created.json()['id']}").json()
            assert detail["status"] == "succeeded", (task, detail.get("error"))
            assert detail["gate_status"] == "passed", (task, detail.get("gate_result"), detail.get("metrics"))
            exported = client.post(f"/api/jobs/{detail['id']}/export")
            assert exported.status_code == 200, exported.text
            blob = client.get(f"/api/artifacts/{detail['artifact_id']}/download")
            assert blob.status_code == 200
            onnx.checker.check_model(onnx.load_from_string(blob.content))
            jobs.append(detail)

        tracked = jobs[0]
        for plugin_id in ("fp16", "static_int8"):
            created = client.post(
                "/api/convert-jobs",
                json={"artifact_id": tracked["artifact_id"], "plugin_id": plugin_id, "config": {"calibration_limit": 2}},
            )
            assert created.status_code == 200, created.text
            execute_convert(created.json()["id"])
            finished = client.get(f"/api/convert-jobs/{created.json()['id']}")
            assert finished.json()["status"] == "succeeded", (plugin_id, finished.json().get("error"))
            package = client.get(f"/api/convert-jobs/{created.json()['id']}/download")
            assert package.status_code == 200
            assert package.content[:2] == b"PK"

        registered = client.post(
            "/api/registry",
            json={"name": "短片跟踪", "job_id": tracked["id"], "kind": "onnx", "note": "示例"},
        )
        assert registered.status_code == 200, registered.text
        assert registered.json()["active_version"] == 1

        monitor = client.get("/api/monitor")
        assert monitor.status_code == 200, monitor.text
        body = monitor.json()
        assert body["training"]["succeeded"] >= 4
        assert body["gates"]["passed"] >= 4
        assert body["registry"]["series"] >= 1
        actions = {item["action"] for item in body["events"]}
        assert "train.start" in actions
        assert "model.export" in actions
        assert "model.register" in actions


def test_plugin_list_keeps_generic_plugins_and_accepts_an_extra_module() -> None:
    ids = [plugin.id for plugin in list_plugins()]
    assert ids[:4] == ["generic_ort", "dynamic_int8", "fp16", "static_int8"]
    assert "rockchip_rknn2" in ids
    previous = os.environ.get("KMLOPS_PLUGINS")
    os.environ["KMLOPS_PLUGINS"] = "app.plugins.fp16:Fp16Plugin"
    try:
        loaded = list_plugins()
    finally:
        if previous is None:
            os.environ.pop("KMLOPS_PLUGINS", None)
        else:
            os.environ["KMLOPS_PLUGINS"] = previous
    assert [plugin.id for plugin in loaded].count("fp16") == 1
    generic = [plugin for plugin in loaded if getattr(plugin, "kind", "generic") == "generic"]
    assert [plugin.id for plugin in generic] == ["generic_ort", "dynamic_int8", "fp16", "static_int8"]


def test_sample_files_exist() -> None:
    assert (ROOT / "sample_data" / "video_mini" / "frames" / "clip_person" / "000.png").is_file()
    assert (ROOT / "sample_data" / "video_mini" / "videos" / "clip_person.mp4").is_file()
    assert (ROOT / "sample_data" / "text_mini" / "documents.jsonl").is_file()


_LS_ENV = [
    "KMLOPS_LABEL_STUDIO_URL",
    "KMLOPS_LABEL_STUDIO_UI_URL",
    "KMLOPS_LABEL_STUDIO_USERNAME",
    "KMLOPS_LABEL_STUDIO_PASSWORD",
    "KMLOPS_LABEL_STUDIO_WEBHOOK_SECRET",
    "KMLOPS_PUBLIC_API_URL",
    "KMLOPS_LABEL_STUDIO_MODE",
]


class _FakeLabelStudio:
    def __init__(self) -> None:
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._thread.join(timeout=3)


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        return

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/health":
            self._bytes(200, b"ok", "text/plain")
            return
        if path == "/user/login/":
            self.send_response(200)
            self.send_header("Set-Cookie", "csrftoken=test-csrf")
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(b"<html></html>")
            return
        if path == "/api/current-user/token":
            self._json(200, {"token": "ls-token"})
            return
        if path == "/api/projects/9":
            self._json(200, {"id": 9, "task_number": 6, "num_tasks_with_annotations": 6})
            return
        if path == "/api/projects/9/export":
            rows = []
            source = (ROOT / "sample_data" / "text_mini" / "documents.jsonl").read_text(encoding="utf-8")
            for line in source.splitlines():
                if not line.strip():
                    continue
                document = json.loads(line)
                rows.append(
                    {
                        "data": {"text": document["text"], "doc_id": document["id"]},
                        "annotations": [
                            {
                                "result": [
                                    {"type": "choices", "value": {"choices": ["已标注"]}},
                                    {"type": "labels", "value": {"start": 0, "end": 1, "labels": ["时间"]}},
                                ]
                            }
                        ],
                    }
                )
            self._json(200, rows)
            return
        self._json(404, {"detail": path})

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length:
            self.rfile.read(length)
        path = self.path.split("?", 1)[0].rstrip("/")
        if path == "/user/login":
            self._json(200, {"ok": True})
            return
        if path == "/api/projects":
            self._json(201, {"id": 9})
            return
        if path == "/api/projects/9/import":
            self._json(201, {"task_count": 6})
            return
        if path == "/api/webhooks":
            self._json(201, {"id": 1})
            return
        self._json(404, {"detail": path})

    def _json(self, status: int, payload: object) -> None:
        raw = json.dumps(payload).encode()
        self._bytes(status, raw, "application/json")

    def _bytes(self, status: int, raw: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
