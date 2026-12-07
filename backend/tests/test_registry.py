from __future__ import annotations

import io
import json
import zipfile

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.database import SessionLocal, init_db
from app.gates import BUILTIN, GateError, evaluate_gate, parse_gate
from app.main import app
from app.models import Artifact, ConvertJob, TrainJob, new_id, now_iso
from tests.support import login


def test_gate_math_and_rejected_config() -> None:
    failed = evaluate_gate(
        [{"accuracy": 0.4, "loss": 1.2}],
        {"checks": [{"metric": "accuracy", "op": ">=", "threshold": 0.5}]},
    )
    assert failed["passed"] is False
    assert failed["checks"][0]["value"] == 0.4

    infinite = evaluate_gate(
        [{"loss": float("inf")}],
        {"checks": [{"metric": "loss", "op": "<=", "threshold": 5}]},
    )
    assert infinite["passed"] is False

    missing = evaluate_gate([], {"checks": [{"metric": "accuracy", "op": ">=", "threshold": 0}]})
    assert missing["passed"] is False
    assert missing["checks"][0]["reason"] == "缺少指标"

    both = evaluate_gate(
        [{"epoch": 1, "epochs": 1, "accuracy": 0.4, "loss": 1.2}],
        {
            "checks": [
                {"metric": "accuracy", "op": ">=", "threshold": 0.2},
                {"metric": "loss", "op": "<=", "threshold": 5},
            ]
        },
    )
    assert both["passed"] is True
    assert "epoch" not in both["metrics"]

    with pytest.raises(GateError):
        parse_gate({"checks": [{"metric": "score", "op": ">=", "threshold": 1}]}, "classification")
    with pytest.raises(GateError):
        parse_gate({"checks": []}, "classification")


def test_tracking_gate_registry_and_rollback() -> None:
    init_db()
    with TestClient(app) as client:
      try:
        login(client)
        sample = client.post("/api/datasets/sample")
        assert sample.status_code == 200, sample.text
        dataset_id = sample.json()["id"]
        created = client.post(
            "/api/jobs",
            json={
                "dataset_id": dataset_id,
                "task": "classification",
                "framework": "pytorch",
                "config": {"epochs": 1, "batch_size": 4, "image_size": 64, "learning_rate": 0.05},
                "gate": {"name": "strict", "checks": [{"metric": "accuracy", "op": ">=", "threshold": 0.99}]},
            },
        )
        assert created.status_code == 200, created.text
        job = created.json()
        job_id = job["id"]
        assert job["dataset_id"] == dataset_id
        assert job["version"] >= 1
        assert job["task"] == "classification"
        assert job["framework"] == "pytorch"
        assert job["hyperparameters"]["learning_rate"] == 0.05
        assert job["gate"]["checks"][0]["threshold"] == 0.99
        assert job["gate_status"] == "pending"
        assert job["exported"] is False

        artifact_id = _finish_job(job_id, accuracy=0.4, loss=1.1)
        listed = client.get("/api/experiments").json()
        recorded = next(item for item in listed if item["id"] == job_id)
        assert recorded["metrics"][-1]["accuracy"] == 0.4
        assert recorded["artifact_id"] == artifact_id

        assert client.post(f"/api/jobs/{job_id}/export").status_code == 409
        evaluated = client.post(f"/api/jobs/{job_id}/evaluate", json={})
        assert evaluated.status_code == 200, evaluated.text
        assert evaluated.json()["gate_status"] == "failed"
        assert client.get(f"/api/artifacts/{artifact_id}/download").status_code == 409
        convert_blocked = client.post(
            "/api/convert-jobs",
            json={"artifact_id": artifact_id, "plugin_id": "dynamic_int8", "config": {"weight_type": "QInt8"}},
        )
        assert convert_blocked.status_code == 409
        register_blocked = client.post("/api/registry", json={"name": "分类演示", "job_id": job_id, "kind": "onnx"})
        assert register_blocked.status_code == 409

        passed = client.post(
            f"/api/jobs/{job_id}/evaluate",
            json={
                "gate": {
                    "name": "loose",
                    "task": "classification",
                    "checks": [
                        {"metric": "accuracy", "op": ">=", "threshold": 0.2},
                        {"metric": "loss", "op": "<=", "threshold": 5},
                    ],
                }
            },
        )
        assert passed.status_code == 200, passed.text
        assert passed.json()["gate_status"] == "passed"
        assert client.get(f"/api/artifacts/{artifact_id}/download").status_code == 409

        exported = client.post(f"/api/jobs/{job_id}/export")
        assert exported.status_code == 200, exported.text
        assert exported.json()["exported"] is True
        downloaded = client.get(f"/api/artifacts/{artifact_id}/download")
        assert downloaded.status_code == 200
        assert downloaded.content == b"not-a-real-onnx"

        registered = client.post(
            "/api/registry",
            json={"name": "分类演示", "job_id": job_id, "kind": "onnx", "note": "第一版"},
        )
        assert registered.status_code == 200, registered.text
        series = registered.json()
        assert series["active_version"] == 1
        assert series["task"] == "classification"
        assert series["versions"][0]["kind"] == "onnx"
        assert series["versions"][0]["active"] is True
        duplicate = client.post("/api/registry", json={"name": "分类演示", "job_id": job_id, "kind": "onnx"})
        assert duplicate.status_code == 409

        convert_id = _finish_convert(artifact_id)
        packaged = client.post(
            "/api/registry",
            json={
                "name": "分类演示",
                "job_id": job_id,
                "kind": "package",
                "convert_job_id": convert_id,
                "note": "量化包",
            },
        )
        assert packaged.status_code == 200, packaged.text
        assert packaged.json()["active_version"] == 2
        assert any(item["kind"] == "package" and item["active"] for item in packaged.json()["versions"])

        rolled = client.post(f"/api/registry/{series['id']}/rollback", json={"version": 1})
        assert rolled.status_code == 200, rolled.text
        assert rolled.json()["active_version"] == 1
        versions = {item["version"]: item["active"] for item in rolled.json()["versions"]}
        assert versions == {2: False, 1: True}
        assert client.post(f"/api/registry/{series['id']}/rollback", json={"version": 1}).status_code == 409
        assert client.post(f"/api/registry/{series['id']}/rollback", json={"version": 2}).status_code == 409
        assert client.post(f"/api/registry/{series['id']}/rollback", json={"version": 9}).status_code == 404

        assert client.get(f"/api/registry/{series['id']}/versions/1/download").content == b"not-a-real-onnx"
        package_bytes = client.get(f"/api/registry/{series['id']}/versions/2/download").content
        assert package_bytes[:2] == b"PK"

        updated = client.put(
            "/api/gates/default",
            json={
                "task": "classification",
                "name": "demo",
                "description": "收紧后的演示门禁",
                "checks": [{"metric": "accuracy", "op": ">=", "threshold": 0.8}],
            },
        )
        assert updated.status_code == 200, updated.text
        fresh = client.post(
            "/api/jobs",
            json={
                "dataset_id": dataset_id,
                "task": "classification",
                "framework": "pytorch",
                "config": {"epochs": 1, "batch_size": 2, "image_size": 64, "learning_rate": 0.01},
            },
        )
        assert fresh.status_code == 200, fresh.text
        assert fresh.json()["gate"]["checks"][0]["threshold"] == 0.8
        kept = client.get(f"/api/experiments/{job_id}").json()
        assert kept["gate"]["checks"][0]["threshold"] == 0.2
        assert kept["releases"]

        invalid = client.post(
            "/api/jobs",
            json={
                "dataset_id": dataset_id,
                "task": "classification",
                "framework": "pytorch",
                "config": {},
                "gate": {"checks": [{"metric": "score", "op": ">=", "threshold": 1}]},
            },
        )
        assert invalid.status_code == 422

        drawer = client.post(
            "/api/users",
            json={"username": "gate-annotator", "password": "drawer-pass", "role": "annotator"},
        )
        assert drawer.status_code == 200, drawer.text
        client.post("/api/auth/logout")
        login(client, "gate-annotator", "drawer-pass")
        assert client.post(f"/api/jobs/{job_id}/export").status_code == 403
        assert client.post("/api/registry", json={"name": "另一个", "job_id": job_id, "kind": "onnx"}).status_code == 403
        assert client.post(f"/api/registry/{series['id']}/rollback", json={"version": 1}).status_code == 403

        client.post("/api/auth/logout")
        login(client)
        actions = {row["action"] for row in client.get("/api/audit").json()}
        assert {"gate.evaluate", "model.export", "model.register", "model.rollback", "gate.update"} <= actions
        overview = client.get("/api/overview").json()
        assert overview["registered_models"] >= 1
        assert overview["gates_passed"] >= 1
        assert any(item["name"] == "分类演示" for item in overview["recent_releases"])
      finally:
        login(client)
        spec = BUILTIN["classification"]
        restored = client.put(
            "/api/gates/default",
            json={
                "task": "classification",
                "name": spec["name"],
                "description": spec["description"],
                "checks": spec["checks"],
            },
        )
        assert restored.status_code == 200, restored.text


def _finish_job(job_id: str, *, accuracy: float, loss: float) -> str:
    assert SessionLocal is not None
    artifact_id = new_id()
    relative = f"artifacts/{artifact_id}/model.onnx"
    path = settings.data_dir / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"not-a-real-onnx")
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
        job.metrics_json = json.dumps([{"epoch": 1, "epochs": 1, "loss": loss, "accuracy": accuracy}])
        job.finished_at = now_iso()
        db.commit()
    finally:
        db.close()
    return artifact_id


def _finish_convert(artifact_id: str) -> str:
    assert SessionLocal is not None
    convert_id = new_id()
    relative = f"packages/{convert_id}/package.zip"
    path = settings.data_dir / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as handle:
        handle.writestr("manifest.json", "{}")
    path.write_bytes(buffer.getvalue())
    db = SessionLocal()
    try:
        db.add(
            ConvertJob(
                id=convert_id,
                artifact_id=artifact_id,
                plugin_id="dynamic_int8",
                status="succeeded",
                package_path=relative,
                created_at=now_iso(),
                finished_at=now_iso(),
            )
        )
        db.commit()
    finally:
        db.close()
    return convert_id
