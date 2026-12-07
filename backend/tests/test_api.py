from __future__ import annotations

from fastapi.testclient import TestClient

from app.database import init_db
from app.main import app
from tests.support import login


def test_import_sample_and_project_polyline() -> None:
    init_db()
    with TestClient(app) as client:
        login(client)
        created = client.post("/api/datasets/sample")
        assert created.status_code == 200, created.text
        dataset_id = created.json()["id"]
        version = created.json()["latest_version"]
        detail = client.get(f"/api/datasets/{dataset_id}/versions/{version}")
        assert detail.status_code == 200
        body = detail.json()
        assert body["image_count"] >= 12
        assert any(category["name"] == "person" for category in body["categories"])
        image = client.get(f"/api/datasets/{dataset_id}/versions/{version}/images/2")
        assert image.status_code == 200
        assert any("polyline" in ann or "segmentation" in ann for ann in image.json()["annotations"])
        file_name = body["images"][0]["file_name"]
        downloaded = client.get(f"/api/datasets/{dataset_id}/versions/{version}/files/{file_name}")
        assert downloaded.status_code == 200
        assert downloaded.content[:8] == b"\x89PNG\r\n\x1a\n"
        projection = client.get(
            f"/api/datasets/{dataset_id}/versions/{version}/projection",
            params={"task": "line_detection"},
        )
        assert projection.status_code == 200
        assert projection.json()["summary"]["annotations_out"] > 0
        catalog = client.get("/api/tasks")
        assert {item["id"] for item in catalog.json()} == {
            "detection",
            "segmentation",
            "classification",
            "keypoints",
            "line_detection",
            "video_tracking",
            "video_action",
            "text_classification",
            "sequence_labeling",
            "page_preprocess",
            "layout_analysis",
            "script_recognition",
            "expression_recognition",
        }
        frameworks = client.get("/api/frameworks").json()
        assert any(item["id"] == "pytorch" and item["implemented"] for item in frameworks)
        assert any(item["id"] == "external" and not item["implemented"] for item in frameworks)
        plugins = client.get("/api/plugins").json()
        assert {item["id"] for item in plugins} >= {"generic_ort", "dynamic_int8", "fp16", "static_int8", "rockchip_rknn2", "amlogic_amlnn", "nvidia_jetson", "horizon_hb_mapper"}
