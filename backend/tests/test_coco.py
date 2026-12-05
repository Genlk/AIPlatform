from __future__ import annotations

import json
from pathlib import Path

from app.coco.project import project_task
from app.coco.validate import validate_coco


ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "sample_data" / "coco_mini" / "annotations.json"


def _base() -> dict:
    return {
        "images": [{"id": 1, "file_name": "images/a.png", "width": 100, "height": 80}],
        "categories": [{"id": 1, "name": "person", "supercategory": "person"}],
        "annotations": [],
    }


def test_sample_file_is_valid_coco() -> None:
    document = json.loads(SAMPLE.read_text(encoding="utf-8"))
    assert validate_coco(document) == []
    assert any("polyline" in ann for ann in document["annotations"])
    assert any("keypoints" in ann for ann in document["annotations"])


def test_polyline_must_be_even_point_list() -> None:
    document = _base()
    document["annotations"] = [
        {"id": 1, "image_id": 1, "category_id": 1, "polyline": [1, 2, 3], "iscrowd": 0, "area": 1}
    ]
    errors = validate_coco(document)
    assert any("polyline" in error for error in errors)


def test_detection_derives_bbox_from_polygon_and_polyline() -> None:
    document = _base()
    document["annotations"] = [
        {
            "id": 1,
            "image_id": 1,
            "category_id": 1,
            "segmentation": [[10, 10, 40, 10, 40, 30, 10, 30]],
            "iscrowd": 0,
            "area": 600,
        },
        {"id": 2, "image_id": 1, "category_id": 1, "polyline": [0, 0, 20, 10, 30, 0], "iscrowd": 0, "area": 10},
    ]
    projected = project_task(document, "detection")
    anns = projected["coco"]["annotations"]
    assert projected["summary"]["derived_bbox"] == 2
    assert anns[0]["bbox_source"] == "segmentation"
    assert anns[1]["bbox_source"] == "polyline"
    assert anns[0]["bbox"][2] == 30
    assert anns[0]["bbox"][3] == 20


def test_segmentation_does_not_invent_masks_from_boxes() -> None:
    document = _base()
    document["annotations"] = [
        {"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 2, 3, 4], "area": 12, "iscrowd": 0},
        {
            "id": 2,
            "image_id": 1,
            "category_id": 1,
            "segmentation": [[0, 0, 10, 0, 10, 8]],
            "iscrowd": 0,
            "area": 40,
        },
    ]
    projected = project_task(document, "segmentation")
    assert projected["summary"]["annotations_out"] == 1
    assert projected["summary"]["dropped"] == 1
    assert "segmentation" in projected["coco"]["annotations"][0]
    assert "derived_fields" in projected["coco"]["annotations"][0]


def test_uncompressed_rle_can_derive_bbox() -> None:
    document = _base()
    # 4x3 image conceptually, but the image record stays 100x80. Counts paint pixels (1,0) and (2,0).
    document["annotations"] = [
        {
            "id": 1,
            "image_id": 1,
            "category_id": 1,
            "segmentation": {"size": [3, 4], "counts": [1, 2, 9]},
            "iscrowd": 0,
            "area": 2,
        }
    ]
    projected = project_task(document, "detection")
    bbox = projected["coco"]["annotations"][0]["bbox"]
    assert bbox[0] == 1
    assert bbox[1] == 0
    assert projected["coco"]["annotations"][0]["bbox_source"] == "segmentation"


def test_line_task_keeps_only_polylines() -> None:
    document = _base()
    document["annotations"] = [
        {"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 4, 4], "area": 16, "iscrowd": 0},
        {"id": 2, "image_id": 1, "category_id": 1, "polyline": [5, 5, 15, 8, 25, 5], "iscrowd": 0, "area": 1},
    ]
    projected = project_task(document, "line_detection")
    assert projected["summary"]["annotations_out"] == 1
    assert projected["coco"]["annotations"][0]["polyline"][0] == 5
    assert "bbox" in projected["coco"]["annotations"][0]
