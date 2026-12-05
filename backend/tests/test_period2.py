from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from fastapi.testclient import TestClient

from app.cvat.convert import merge_exports, merge_video
from app.cvat.service import webhook_signature
from app.database import init_db
from app.main import app
from tests.support import login


def test_webhook_signature_matches_documented_empty_body() -> None:
    body = b""
    secret = "mykey"
    expected = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    assert expected == "sha256=e1b24265bf2e0b20c81837993b4f1415f7b68c503114d100a40601eca6a2745f"
    assert webhook_signature(secret, body) == expected


def test_merge_polyline_from_datumaro_and_xml() -> None:
    coco = {
        "images": [{"id": 1, "file_name": "images/default/img_01.png", "width": 320, "height": 240}],
        "categories": [{"id": 1, "name": "bicycle"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40], "iscrowd": 0}],
    }
    datumaro = {
        "categories": {"label": {"labels": [{"name": "bicycle"}]}},
        "items": [
            {
                "id": "img_01",
                "annotations": [
                    {
                        "type": "polyline",
                        "label_id": 0,
                        "points": [10, 20, 40, 20, 40, 60],
                        "attributes": {"text": "门牌"},
                    }
                ],
            }
        ],
    }
    merged = merge_exports(coco=coco, datumaro=datumaro)
    line = next(item for item in merged["annotations"] if item.get("polyline"))
    assert line["polyline"] == [10, 20, 40, 20, 40, 60]
    assert line["text"] == "门牌"
    assert "bbox" in line

    xml = b"""<?xml version="1.0"?>
    <annotations>
      <image name="img_01.png" width="320" height="240">
        <polyline label="lane" points="1,2;3,4;5,6"/>
      </image>
    </annotations>"""
    with_xml = merge_exports(coco=coco, xml=xml)
    assert any(item.get("polyline") == [1, 2, 3, 4, 5, 6] for item in with_xml["annotations"])


def test_merge_video_tracks() -> None:
    source = {
        "videos": [{"id": 1, "file_name": "videos/clip.mp4"}],
        "categories": [{"id": 1, "name": "person"}],
        "tracks": [],
        "segments": [{"id": 1, "video_id": 1, "category_id": 1, "start_sec": 0, "end_sec": 1, "label": "walk"}],
    }
    datumaro = {
        "categories": {"label": {"labels": [{"name": "person"}]}},
        "items": [
            {
                "id": "frame_000000",
                "annotations": [
                    {"type": "bbox", "label_id": 0, "bbox": [1, 2, 3, 4], "attributes": {"track_id": 7}}
                ],
            },
            {
                "id": "frame_000001",
                "annotations": [
                    {"type": "bbox", "label_id": 0, "bbox": [2, 2, 3, 4], "attributes": {"track_id": 7}}
                ],
            },
        ],
    }
    merged = merge_video(source, datumaro)
    assert merged["segments"][0]["label"] == "walk"
    assert merged["tracks"][0]["track_id"] == 7
    assert [frame["frame"] for frame in merged["tracks"][0]["frames"]] == [0, 1]


def test_auth_roles_and_modal_import() -> None:
    init_db()
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/datasets").status_code == 401

        admin = login(client)
        assert admin["role"] == "admin"
        created = client.post(
            "/api/users",
            json={"username": "drawer", "password": "drawer-pass", "role": "annotator", "display_name": "标注"},
        )
        assert created.status_code == 200, created.text
        member = client.post(
            "/api/users",
            json={"username": "trainer", "password": "trainer-pass", "role": "member", "display_name": "成员"},
        )
        assert member.status_code == 200, member.text
        assert client.get("/api/audit").status_code == 200

        client.post("/api/auth/logout")
        login(client, "drawer", "drawer-pass")
        denied = client.post("/api/users", json={"username": "x", "password": "xxxxxxxx", "role": "member"})
        assert denied.status_code == 403
        sample = client.post("/api/datasets/sample")
        assert sample.status_code == 403

        client.post("/api/auth/logout")
        login(client, "trainer", "trainer-pass")
        assert client.get("/api/users").status_code == 403
        sample = client.post("/api/datasets/sample")
        assert sample.status_code == 200, sample.text
        dataset_id = sample.json()["id"]
        removed = client.delete(f"/api/datasets/{dataset_id}")
        assert removed.status_code == 403

        video = client.post(
            "/api/datasets/import-video",
            data={"name": "路口片段", "description": "帧级和片段级"},
            files={
                "annotation": ("annotations.json", json.dumps(_video_doc()).encode(), "application/json"),
                "videos": ("clip.mp4", b"fake-video", "video/mp4"),
            },
        )
        assert video.status_code == 200, video.text
        assert video.json()["kind"] == "video"
        video_id = video.json()["id"]
        detail = client.get(f"/api/datasets/{video_id}/versions/1")
        assert detail.status_code == 200
        body = detail.json()
        assert body["videos"][0]["file_name"].endswith("clip.mp4")
        assert body["tracks"][0]["frames"][0]["bbox"][2] == 30
        assert body["segments"][0]["label"] == "walk"
        blocked = client.post(
            "/api/jobs",
            json={"dataset_id": video_id, "task": "detection", "framework": "pytorch", "config": {}},
        )
        assert blocked.status_code == 422

        text = client.post(
            "/api/datasets/import-text",
            data={"name": "说明文档", "description": "纯文本", "text_kind": "document"},
            files={"documents": ("docs.jsonl", _text_lines().encode(), "application/jsonl")},
        )
        assert text.status_code == 200, text.text
        assert text.json()["kind"] == "text"
        text_id = text.json()["id"]
        preview = client.get(f"/api/datasets/{text_id}/versions/1")
        assert preview.json()["documents"][0]["spans"][0]["label"] == "time"
        handoff = client.post(f"/api/datasets/{text_id}/text-annotation", json={"annotator_id": "external"})
        assert handoff.status_code == 501
        assert "JSONL" in handoff.json()["detail"]

        sent = client.post(f"/api/datasets/{video_id}/annotation-tasks", json={"mode": "simulate"})
        assert sent.status_code == 200, sent.text
        task_id = sent.json()["id"]
        frozen = client.post(f"/api/annotation-tasks/{task_id}/simulate")
        assert frozen.status_code == 200, frozen.text
        assert frozen.json()["status"] == "frozen"
        assert frozen.json()["result_version"] == 2


def test_simulate_image_keeps_polyline_and_live_webhook_merges_it() -> None:
    init_db()
    with TestClient(app) as client:
        login(client)
        sample = client.post("/api/datasets/sample")
        assert sample.status_code == 200, sample.text
        dataset_id = sample.json()["id"]
        created = client.post(f"/api/datasets/{dataset_id}/annotation-tasks", json={"mode": "simulate"})
        assert created.status_code == 200, created.text
        done = client.post(f"/api/annotation-tasks/{created.json()['id']}/simulate")
        assert done.status_code == 200, done.text
        version = done.json()["result_version"]
        coco = client.get(f"/api/datasets/{dataset_id}/versions/{version}/coco")
        assert coco.status_code == 200
        assert any("polyline" in item for item in coco.json()["annotations"])

        server = _FakeCvat()
        server.start()
        previous = {key: os.environ.get(key) for key in _CVAT_ENV}
        os.environ["KMLOPS_CVAT_URL"] = server.url
        os.environ["KMLOPS_CVAT_UI_URL"] = server.url
        os.environ["KMLOPS_CVAT_USERNAME"] = "cvat"
        os.environ["KMLOPS_CVAT_PASSWORD"] = "cvat-local"
        os.environ["KMLOPS_CVAT_WEBHOOK_SECRET"] = "test-secret"
        os.environ["KMLOPS_PUBLIC_API_URL"] = "http://api:47121"
        os.environ["KMLOPS_CVAT_MODE"] = "live"
        try:
            live = client.post(f"/api/datasets/{dataset_id}/annotation-tasks", json={})
            assert live.status_code == 200, live.text
            assert live.json()["cvat_task_id"] == "11"
            assert live.json()["mode"] == "live"
            payload = {"event": "update:task", "task": {"id": 11, "status": "completed"}}
            raw = json.dumps(payload).encode()
            signature = webhook_signature("test-secret", raw)
            rejected = client.post("/api/cvat/webhook", content=raw, headers={"Content-Type": "application/json"})
            assert rejected.status_code == 401
            accepted = client.post(
                "/api/cvat/webhook",
                content=raw,
                headers={"Content-Type": "application/json", "X-Signature-256": signature},
            )
            assert accepted.status_code == 200, accepted.text
            assert accepted.json()["frozen"] is True
            again = client.post(
                "/api/cvat/webhook",
                content=raw,
                headers={"Content-Type": "application/json", "X-Signature-256": signature},
            )
            assert again.json().get("idempotent") is True
            frozen_version = accepted.json()["version"]
            exported = client.get(f"/api/datasets/{dataset_id}/versions/{frozen_version}/coco").json()
            line = next(item for item in exported["annotations"] if item.get("polyline"))
            assert line["polyline"] == [10, 20, 40, 20, 40, 60]
            assert line["text"] == "门牌"
            manual = client.post(f"/api/annotation-tasks/{live.json()['id']}/sync")
            assert manual.status_code == 200, manual.text
            assert manual.json()["result_version"] != frozen_version
        finally:
            server.stop()
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


_CVAT_ENV = [
    "KMLOPS_CVAT_URL",
    "KMLOPS_CVAT_UI_URL",
    "KMLOPS_CVAT_USERNAME",
    "KMLOPS_CVAT_PASSWORD",
    "KMLOPS_CVAT_WEBHOOK_SECRET",
    "KMLOPS_PUBLIC_API_URL",
    "KMLOPS_CVAT_MODE",
]


def _video_doc() -> dict:
    return {
        "videos": [{"id": 1, "file_name": "clip.mp4", "fps": 25, "frame_count": 10, "width": 320, "height": 240, "duration_sec": 0.4}],
        "categories": [{"id": 1, "name": "person"}],
        "tracks": [{"id": 1, "video_id": 1, "category_id": 1, "frames": [{"frame": 0, "bbox": [1, 2, 30, 40]}]}],
        "segments": [{"id": 1, "video_id": 1, "category_id": 1, "start_sec": 0, "end_sec": 0.4, "label": "walk"}],
    }


def _text_lines() -> str:
    rows = [
        {"id": "doc-1", "text": "今天的示例句子。", "labels": ["note"], "spans": [{"start": 0, "end": 2, "label": "time"}]},
        {"id": "doc-2", "text": "另一段没有标注。", "labels": [], "spans": []},
    ]
    return "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)


class _FakeCvat:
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
        if path == "/api/server/about":
            self._json(200, {"name": "cvat"})
            return
        if path == "/api/tasks/11":
            self._json(200, {"id": 11, "status": "annotation", "size": 1})
            return
        if path.startswith("/api/requests/") and path.endswith("/result"):
            rq_id = path.split("/")[3]
            self._zip(_zip_for(rq_id))
            return
        if path.startswith("/api/requests/"):
            rq_id = path.rstrip("/").split("/")[-1]
            self._json(200, {"status": "finished", "result_url": f"/api/requests/{rq_id}/result"})
            return
        self._json(404, {"detail": "missing"})

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length:
            self.rfile.read(length)
        path = self.path.split("?", 1)[0]
        if path == "/api/auth/login":
            self._json(200, {"key": "token"})
            return
        if path == "/api/projects":
            self._json(201, {"id": 3})
            return
        if path == "/api/tasks":
            self._json(201, {"id": 11})
            return
        if path == "/api/tasks/11/data":
            self._json(202, {})
            return
        if path == "/api/webhooks":
            self._json(201, {"id": 1})
            return
        if path == "/api/tasks/11/dataset/export":
            query = self.path.split("?", 1)[1] if "?" in self.path else ""
            format_name = "coco"
            for part in query.split("&"):
                if part.startswith("format="):
                    from urllib.parse import unquote_plus

                    format_name = unquote_plus(part.split("=", 1)[1])
            rq_id = {
                "COCO 1.0": "rq-coco",
                "COCO Keypoints 1.0": "rq-keypoints",
                "Datumaro 1.0": "rq-datumaro",
                "CVAT for images 1.1": "rq-xml",
            }.get(format_name, "rq-unknown")
            self._json(202, {"rq_id": rq_id})
            return
        self._json(404, {"detail": path})

    def _json(self, status: int, payload: dict) -> None:
        raw = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _zip(self, blob: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/zip")
        self.send_header("Content-Length", str(len(blob)))
        self.end_headers()
        self.wfile.write(blob)


def _zip_for(rq_id: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as handle:
        if rq_id == "rq-coco":
            handle.writestr("annotations/instances_default.json", json.dumps(_export_coco()))
        elif rq_id == "rq-datumaro":
            handle.writestr("annotations/default.json", json.dumps(_export_datumaro()))
        elif rq_id == "rq-keypoints":
            handle.writestr("annotations/person_keypoints_default.json", json.dumps(_export_keypoints()))
        else:
            handle.writestr("annotations.xml", "<annotations></annotations>")
    return buffer.getvalue()


def _export_coco() -> dict:
    return {
        "images": [{"id": 1, "file_name": "images/default/img_01.png", "width": 320, "height": 240}],
        "categories": [{"id": 1, "name": "bicycle"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40], "iscrowd": 0}],
    }


def _export_datumaro() -> dict:
    return {
        "categories": {"label": {"labels": [{"name": "bicycle"}]}},
        "items": [
            {
                "id": "img_01",
                "annotations": [
                    {
                        "type": "polyline",
                        "label_id": 0,
                        "points": [10, 20, 40, 20, 40, 60],
                        "attributes": {"text": "门牌"},
                    }
                ],
            }
        ],
    }


def _export_keypoints() -> dict:
    return {
        "images": [{"id": 1, "file_name": "img_01.png", "width": 320, "height": 240}],
        "categories": [{"id": 1, "name": "bicycle", "keypoints": ["a", "b"]}],
        "annotations": [],
    }


def test_paths_exist() -> None:
    assert Path(__file__).resolve().parents[2].joinpath("sample_data", "coco_mini", "images", "img_01.png").is_file()
