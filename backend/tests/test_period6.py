"""页面预处理、版面、文字和表达式：标注、指标、训练、门禁和 ONNX。"""

from __future__ import annotations

import json
from pathlib import Path

import onnx
import pytest
from fastapi.testclient import TestClient

pytest.importorskip("torch")

from app.database import init_db
from app.gates import METRICS
from app.main import app
from app.pages.metrics import (
    arithmetic_tree_equal,
    character_error_rate,
    formula_tree_equal,
    layout_scores,
    parse_arithmetic,
    vertical_structure_equal,
    word_error_rate,
)
from app.pages.schema import EXAMPLE, LAYOUT_ROLES, validate_page
from app.services.runner import execute_convert, execute_train
from tests.support import login

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "sample_data" / "page_mini" / "annotations.json"
TASKS = ("page_preprocess", "layout_analysis", "script_recognition", "expression_recognition")


def test_recognition_metrics_do_not_grade_answers() -> None:
    assert "mAP" not in METRICS
    assert "map" not in METRICS
    assert not any("accept" in item or "mastery" in item for item in METRICS)
    assert character_error_rate(["ab"], ["a"]) == pytest.approx(0.5)
    assert word_error_rate(["中文"], ["中"]) == pytest.approx(0.5)
    long_text = "文" * 24
    assert character_error_rate([long_text], ["文" * 8]) == pytest.approx(16 / 24)
    assert formula_tree_equal(["1", "+", "2"], ["1", "+", "2"])
    assert not formula_tree_equal(["frac", "{", "1", "}", "{", "2", "}"], ["frac", "{", "1", "}"])
    vertical = {"operator": "+", "operands": ["12", "34"], "result": "46"}
    assert vertical_structure_equal(vertical, ["vert", "+", "1", "2", "#", "3", "4", "#", "4", "6"])
    assert not vertical_structure_equal(vertical, ["1", "2", "+", "3", "4", "=", "4", "6"])
    wrong = {"operator": "+", "operands": ["12", "34"], "result": "99"}
    assert vertical_structure_equal(wrong, ["vert", "+", "1", "2", "#", "3", "4", "#", "9", "9"])
    assert not vertical_structure_equal(vertical, ["vert", "+", "1", "2", "#", "3", "4", "#", "9", "9"])
    tree = parse_arithmetic(["1", "+", "2"])
    assert arithmetic_tree_equal(tree, ["1", "+", "2"])
    assert not arithmetic_tree_equal(tree, ["12+34=46"])
    perfect = [({"bbox": [0, 0, 10, 10], "role": "question", "reading_order": 1, "column_id": 0},)]
    scores = layout_scores(
        [
            (
                [{"bbox": [0, 0, 10, 10], "role": "question", "reading_order": 1, "column_id": 0}],
                [{"bbox": [0, 0, 10, 10], "role": "question", "order": 0.2, "column": 0}],
            )
        ]
    )
    assert scores["role_f1"] == pytest.approx(1)
    assert "mAP" not in scores
    _ = perfect


def test_page_schema_projects_each_task() -> None:
    document = json.loads(PAGE.read_text(encoding="utf-8"))
    assert validate_page(document) == []
    assert validate_page(EXAMPLE) == []
    from app.pages.schema import project_page

    layout = project_page(document, "layout_analysis")
    assert layout["coco"]["expressions"] == []
    assert layout["coco"]["annotations"]
    assert {item["role"] for item in layout["coco"]["annotations"]} <= set(LAYOUT_ROLES)
    script = project_page(document, "script_recognition")
    assert all(item["text"] and item["script"] in {"printed", "handwritten"} for item in script["coco"]["annotations"])
    assert any(item["lang"] == "zh" for item in script["coco"]["annotations"])
    assert any(item["script"] == "handwritten" for item in script["coco"]["annotations"])
    prep = project_page(document, "page_preprocess")
    assert prep["coco"]["annotations"] == []
    assert prep["coco"]["pages"]
    expressions = project_page(document, "expression_recognition")
    kinds = {item["kind"] for item in expressions["coco"]["expressions"]}
    assert {"formula", "arithmetic", "vertical"} <= kinds
    broken = json.loads(json.dumps(EXAMPLE))
    broken["expressions"] = [
        {
            "id": 9,
            "image_id": 1,
            "kind": "vertical",
            "tokens": ["1", "2", "+", "3", "4", "=", "4", "6"],
            "vertical": {"operator": "+", "operands": ["12", "34"], "result": "46"},
        }
    ]
    assert any("vertical" in item for item in validate_page(broken))


def test_page_tasks_train_export_and_convert() -> None:
    init_db()
    with TestClient(app) as client:
        login(client)
        created = client.post("/api/datasets/sample-page")
        assert created.status_code == 200, created.text
        dataset_id = created.json()["id"]
        assert created.json()["kind"] == "page"
        catalog = {item["id"] for item in client.get("/api/tasks").json()}
        assert set(TASKS) <= catalog
        gates = client.get("/api/gates").json()["tasks"]
        assert "cer_printed" not in {item["metric"] for item in gates["script_recognition"]["checks"]}
        assert "mAP" not in {item["metric"] for item in gates["layout_analysis"]["checks"]}
        refused = client.post(
            "/api/jobs",
            json={"dataset_id": dataset_id, "task": "detection", "framework": "pytorch", "config": {}},
        )
        assert refused.status_code == 422
        blocked = client.post(f"/api/datasets/{dataset_id}/annotation-tasks", json={"mode": "simulate"})
        assert blocked.status_code == 422
        image = client.post("/api/datasets/sample")
        assert image.status_code == 200, image.text
        wrong = client.post(
            "/api/jobs",
            json={"dataset_id": image.json()["id"], "task": "page_preprocess", "framework": "pytorch", "config": {}},
        )
        assert wrong.status_code == 422
        config = {"epochs": 12, "batch_size": 4, "image_size": 96, "learning_rate": 0.05, "seed": 1}
        packaged = None
        for task in TASKS:
            job = client.post(
                "/api/jobs",
                json={"dataset_id": dataset_id, "task": task, "framework": "pytorch", "config": config},
            )
            assert job.status_code == 200, job.text
            execute_train(job.json()["id"])
            detail = client.get(f"/api/jobs/{job.json()['id']}").json()
            assert detail["status"] == "succeeded", (task, detail.get("error"))
            assert detail["gate_status"] == "passed", (task, detail.get("gate_result"), detail.get("metrics"))
            exported = client.post(f"/api/jobs/{detail['id']}/export")
            assert exported.status_code == 200, exported.text
            blob = client.get(f"/api/artifacts/{detail['artifact_id']}/download")
            assert blob.status_code == 200
            model = onnx.load_from_string(blob.content)
            onnx.checker.check_model(model)
            if task == "expression_recognition":
                packaged = detail
        assert packaged is not None
        for plugin_id in ("generic_ort", "fp16"):
            convert = client.post(
                "/api/convert-jobs",
                json={"artifact_id": packaged["artifact_id"], "plugin_id": plugin_id, "config": {"calibration_limit": 2}},
            )
            assert convert.status_code == 200, convert.text
            execute_convert(convert.json()["id"])
            done = client.get(f"/api/convert-jobs/{convert.json()['id']}").json()
            assert done["status"] == "succeeded", (plugin_id, done.get("error"))
            package = client.get(f"/api/convert-jobs/{done['id']}/download")
            assert package.status_code == 200
            assert package.content[:2] == b"PK"
        external = client.post(
            "/api/jobs",
            json={"dataset_id": dataset_id, "task": "script_recognition", "framework": "external", "config": config},
        )
        assert external.status_code == 200, external.text
        execute_train(external.json()["id"])
        failed = client.get(f"/api/jobs/{external.json()['id']}").json()
        assert failed["status"] == "failed"
        assert "占位" in failed["error"]


def test_page_json_is_not_imported_as_plain_coco() -> None:
    init_db()
    with TestClient(app) as client:
        login(client)
        raw = PAGE.read_bytes()
        response = client.post(
            "/api/datasets/import",
            data={"name": "误导入"},
            files={"annotation": ("annotations.json", raw, "application/json")},
        )
        assert response.status_code == 422
        assert "页面" in json.dumps(response.json(), ensure_ascii=False)
