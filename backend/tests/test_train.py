from __future__ import annotations

import onnx
import pytest
from fastapi.testclient import TestClient

pytest.importorskip("torch")

from app.database import init_db
from app.main import app
from app.services.runner import execute_convert, execute_train
from tests.support import login


def _train(client: TestClient, dataset_id: str, task: str, framework: str = "pytorch") -> dict:
    created = client.post(
        "/api/jobs",
        json={
            "dataset_id": dataset_id,
            "task": task,
            "framework": framework,
            "config": {"epochs": 1, "batch_size": 4, "image_size": 64, "learning_rate": 0.05},
        },
    )
    assert created.status_code == 200, created.text
    job = created.json()
    assert job["hyperparameters"]["epochs"] == 1
    assert job["task"] == task
    assert job["framework"] == framework
    assert job["version"] >= 1
    assert job["gate_status"] == "pending"
    execute_train(job["id"])
    detail = client.get(f"/api/jobs/{job['id']}")
    assert detail.status_code == 200
    return detail.json()


def _release(client: TestClient, job: dict) -> None:
    assert job["gate_status"] == "passed", job.get("gate_result") or job.get("error")
    blocked = client.get(f"/api/artifacts/{job['artifact_id']}/download")
    assert blocked.status_code == 409
    exported = client.post(f"/api/jobs/{job['id']}/export")
    assert exported.status_code == 200, exported.text
    assert exported.json()["exported"] is True


def test_pytorch_tasks_export_onnx_and_plugins_package() -> None:
    init_db()
    with TestClient(app) as client:
        login(client)
        dataset = client.post("/api/datasets/sample")
        assert dataset.status_code == 200, dataset.text
        dataset_id = dataset.json()["id"]

        for task in ("classification", "detection", "segmentation", "keypoints", "line_detection"):
            job = _train(client, dataset_id, task)
            assert job["status"] == "succeeded", (task, job["error"])
            assert job["metrics"], task
            tracked = client.get(f"/api/experiments/{job['id']}")
            assert tracked.status_code == 200
            assert tracked.json()["dataset_id"] == dataset_id
            assert tracked.json()["hyperparameters"]["image_size"] == 64
            _release(client, job)
            blob = client.get(f"/api/artifacts/{job['artifact_id']}/download")
            assert blob.status_code == 200
            model = onnx.load_from_string(blob.content)
            onnx.checker.check_model(model)

        packaged = _train(client, dataset_id, "classification")
        _release(client, packaged)
        for plugin_id, config in (
            ("generic_ort", {"calibration_limit": 2}),
            ("dynamic_int8", {"weight_type": "QInt8"}),
            ("fp16", {}),
            ("static_int8", {"calibration_limit": 2}),
        ):
            created = client.post(
                "/api/convert-jobs",
                json={"artifact_id": packaged["artifact_id"], "plugin_id": plugin_id, "config": config},
            )
            assert created.status_code == 200, created.text
            execute_convert(created.json()["id"])
            done = client.get(f"/api/convert-jobs/{created.json()['id']}").json()
            assert done["status"] == "succeeded", (plugin_id, done["error"])
            package = client.get(f"/api/convert-jobs/{done['id']}/download")
            assert package.status_code == 200
            assert package.content[:2] == b"PK"


def test_external_adapter_does_not_fake_a_model() -> None:
    init_db()
    with TestClient(app) as client:
        login(client)
        dataset = client.post("/api/datasets/sample").json()
        job = _train(client, dataset["id"], "classification", framework="external")
        assert job["status"] == "failed"
        assert "占位" in job["error"]
