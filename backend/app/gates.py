"""可配置的评估门禁。

比较一次训练最后一轮写下的指标。规则是「指标、比较符、阈值」的列表，全部通过才算通过。
每个任务有一条演示用的默认规则，可以在接口里改；已经创建的训练保存自己的快照。
"""

from __future__ import annotations

import json
import math
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

OPS = {
    ">=": lambda left, right: left >= right,
    ">": lambda left, right: left > right,
    "<=": lambda left, right: left <= right,
    "<": lambda left, right: left < right,
    "==": lambda left, right: left == right,
}

METRICS = (
    "loss",
    "accuracy",
    "bbox_iou",
    "mask_iou",
    "keypoint_distance",
    "line_distance",
    "track_accuracy",
    "span_f1",
    "corner_error",
    "page_iou",
    "shadow_iou",
    "role_f1",
    "order_accuracy",
    "column_accuracy",
    "region_iou",
    "cer",
    "wer",
    "line_iou",
    "cer_printed",
    "cer_handwritten",
    "formula_token_error",
    "formula_structure",
    "expr_structure",
)

# 演示默认值按内置示例、固定随机种子的短训练留了余量。
# 距离和 IoU 都在 0 到 1 的归一化坐标上。页面上可以收紧阈值。
BUILTIN: dict[str, dict[str, Any]] = {
    "classification": {
        "name": "demo",
        "description": "最后一轮准确率达到下限，并且损失不超过上限。",
        "checks": [
            {"metric": "accuracy", "op": ">=", "threshold": 0.15},
            {"metric": "loss", "op": "<=", "threshold": 12.0},
        ],
    },
    "detection": {
        "name": "demo",
        "description": "最后一轮框 IoU 达到下限，并且损失不超过上限。",
        "checks": [
            {"metric": "bbox_iou", "op": ">=", "threshold": 0.1},
            {"metric": "loss", "op": "<=", "threshold": 12.0},
        ],
    },
    "segmentation": {
        "name": "demo",
        "description": "最后一轮掩码 IoU 达到下限，并且损失不超过上限。",
        "checks": [
            {"metric": "mask_iou", "op": ">=", "threshold": 0.02},
            {"metric": "loss", "op": "<=", "threshold": 20.0},
        ],
    },
    "keypoints": {
        "name": "demo",
        "description": "最后一轮关键点距离不超过上限，并且损失不超过上限。",
        "checks": [
            {"metric": "keypoint_distance", "op": "<=", "threshold": 0.8},
            {"metric": "loss", "op": "<=", "threshold": 8.0},
        ],
    },
    "line_detection": {
        "name": "demo",
        "description": "最后一轮折线距离不超过上限，并且损失不超过上限。",
        "checks": [
            {"metric": "line_distance", "op": "<=", "threshold": 0.85},
            {"metric": "loss", "op": "<=", "threshold": 8.0},
        ],
    },
    "video_tracking": {
        "name": "demo",
        "description": "最后一轮框 IoU 和跟踪准确率达到下限，并且损失不超过上限。",
        "checks": [
            {"metric": "bbox_iou", "op": ">=", "threshold": 0.05},
            {"metric": "track_accuracy", "op": ">=", "threshold": 0.2},
            {"metric": "loss", "op": "<=", "threshold": 20.0},
        ],
    },
    "video_action": {
        "name": "demo",
        "description": "最后一轮片段分类准确率达到下限，并且损失不超过上限。",
        "checks": [
            {"metric": "accuracy", "op": ">=", "threshold": 0.2},
            {"metric": "loss", "op": "<=", "threshold": 12.0},
        ],
    },
    "text_classification": {
        "name": "demo",
        "description": "最后一轮文本分类准确率达到下限，并且损失不超过上限。",
        "checks": [
            {"metric": "accuracy", "op": ">=", "threshold": 0.2},
            {"metric": "loss", "op": "<=", "threshold": 12.0},
        ],
    },
    "sequence_labeling": {
        "name": "demo",
        "description": "最后一轮片段 F1 达到下限，并且损失不超过上限。",
        "checks": [
            {"metric": "span_f1", "op": ">=", "threshold": 0.0},
            {"metric": "loss", "op": "<=", "threshold": 20.0},
        ],
    },
    # 下面的阈值是内置合成样例、固定种子短训练的演示余量，不是公开基准。
    # 印刷体/手写可以另加 cer_printed、cer_handwritten，这里故意不设默认数字。
    "page_preprocess": {
        "name": "demo",
        "description": "演示门禁：最后一轮页角误差、页面重叠、阴影重叠和损失。阈值可改，不是公开基准。",
        "checks": [
            {"metric": "corner_error", "op": "<=", "threshold": 0.12},
            {"metric": "page_iou", "op": ">=", "threshold": 0.7},
            {"metric": "shadow_iou", "op": ">=", "threshold": 0.45},
            {"metric": "loss", "op": "<=", "threshold": 1.5},
        ],
    },
    "layout_analysis": {
        "name": "demo",
        "description": "演示门禁：角色 F1、阅读顺序、栏号和区域重叠。这不是检测 mAP，阈值可改。",
        "checks": [
            {"metric": "role_f1", "op": ">=", "threshold": 0.75},
            {"metric": "order_accuracy", "op": ">=", "threshold": 0.75},
            {"metric": "column_accuracy", "op": ">=", "threshold": 0.75},
            {"metric": "region_iou", "op": ">=", "threshold": 0.55},
            {"metric": "loss", "op": "<=", "threshold": 1.5},
        ],
    },
    "script_recognition": {
        "name": "demo",
        "description": "演示门禁：字符错误率、词错误率和行框重叠。阈值可改，不是公开基准。",
        "checks": [
            {"metric": "cer", "op": "<=", "threshold": 0.15},
            {"metric": "wer", "op": "<=", "threshold": 0.25},
            {"metric": "line_iou", "op": ">=", "threshold": 0.7},
            {"metric": "loss", "op": "<=", "threshold": 1.5},
        ],
    },
    "expression_recognition": {
        "name": "demo",
        "description": "演示门禁：公式符号错误率、公式语法树和口算/竖式结构。不判断数值对错，阈值可改。",
        "checks": [
            {"metric": "formula_token_error", "op": "<=", "threshold": 0.15},
            {"metric": "formula_structure", "op": ">=", "threshold": 0.75},
            {"metric": "expr_structure", "op": ">=", "threshold": 0.75},
            {"metric": "loss", "op": "<=", "threshold": 1.5},
        ],
    },
}


class GateError(ValueError):
    """门禁配置不合法。"""


def builtin_gate(task: str) -> dict[str, Any]:
    spec = BUILTIN.get(task)
    if spec is None:
        raise GateError("该任务没有默认门禁")
    return {
        "name": spec["name"],
        "task": task,
        "description": spec["description"],
        "checks": [dict(item) for item in spec["checks"]],
    }


def parse_gate(payload: dict[str, Any] | None, task: str) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise GateError("门禁配置格式不正确")
    raw_checks = payload.get("checks")
    if not isinstance(raw_checks, list) or not raw_checks:
        raise GateError("门禁至少要有一条规则")
    if len(raw_checks) > 8:
        raise GateError("门禁最多 8 条规则")
    checks: list[dict[str, Any]] = []
    for item in raw_checks:
        if not isinstance(item, dict):
            raise GateError("门禁规则格式不正确")
        metric = str(item.get("metric", "")).strip()
        op = str(item.get("op", "")).strip()
        if metric not in METRICS:
            raise GateError(f"不支持的指标 {metric}")
        if op not in OPS:
            raise GateError(f"不支持的比较符 {op}")
        try:
            threshold = float(item["threshold"])
        except (KeyError, TypeError, ValueError) as exc:
            raise GateError("阈值必须是数字") from exc
        if not math.isfinite(threshold):
            raise GateError("阈值必须是有限数字")
        checks.append({"metric": metric, "op": op, "threshold": threshold})
    name = str(payload.get("name") or "custom").strip() or "custom"
    description = str(payload.get("description") or "").strip()
    return {"name": name[:80], "task": task, "description": description[:400], "checks": checks}


def evaluate_gate(metrics: list[dict[str, Any]] | None, gate: dict[str, Any]) -> dict[str, Any]:
    """用最后一轮指标判断门禁。没有指标、缺字段或非有限数都算不通过。"""
    history = metrics or []
    latest: dict[str, Any] = {}
    if history and isinstance(history[-1], dict):
        latest = history[-1]
    checks_out: list[dict[str, Any]] = []
    for check in gate.get("checks") or []:
        metric = str(check.get("metric", ""))
        op = str(check.get("op", ""))
        threshold = float(check["threshold"])
        raw = latest.get(metric) if metric else None
        if raw is None or op not in OPS:
            checks_out.append(_check_row(check, None, False, "缺少指标"))
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            checks_out.append(_check_row(check, None, False, "指标不是数字"))
            continue
        if not math.isfinite(value):
            checks_out.append(_check_row(check, value, False, "指标不是有限数"))
            continue
        passed = bool(OPS[op](value, threshold))
        checks_out.append(_check_row(check, value, passed, "" if passed else "未达到阈值"))
    passed = bool(checks_out) and all(item["passed"] for item in checks_out)
    kept = {
        key: latest[key]
        for key in latest
        if key not in {"epoch", "epochs"} and isinstance(latest[key], (int, float))
    }
    return {
        "passed": passed,
        "checks": checks_out,
        "metrics": kept,
        "epoch": latest.get("epoch") if isinstance(latest, dict) else None,
    }


def failure_message(result: dict[str, Any] | None) -> str:
    if not result or result.get("passed"):
        return ""
    parts: list[str] = []
    for check in result.get("checks") or []:
        if check.get("passed"):
            continue
        value = check.get("value")
        shown = "缺失" if value is None else str(value)
        parts.append(f"{check.get('metric')} {shown} 不满足 {check.get('op')} {check.get('threshold')}")
    if not parts:
        return "评估门禁未通过。"
    return "评估门禁未通过：" + "；".join(parts)


def seed_gates(db: Session) -> None:
    from app.models import GateProfile, now_iso

    for task in BUILTIN:
        row = db.scalar(select(GateProfile).where(GateProfile.task == task))
        if row is not None:
            continue
        spec = builtin_gate(task)
        db.add(
            GateProfile(
                task=task,
                name=spec["name"],
                description=spec["description"],
                checks_json=json.dumps(spec["checks"], ensure_ascii=False),
                updated_at=now_iso(),
            )
        )
    db.commit()


def resolve_gate(db: Session, task: str, override: dict[str, Any] | None) -> dict[str, Any]:
    if override is not None:
        return parse_gate(override, task)
    from app.models import GateProfile

    row = db.scalar(select(GateProfile).where(GateProfile.task == task))
    if row is None:
        return builtin_gate(task)
    parsed = parse_gate(
        {"name": row.name, "description": row.description, "checks": json.loads(row.checks_json or "[]")},
        task,
    )
    return parsed


def apply_gate(job: Any) -> dict[str, Any]:
    """把评估结果写回训练记录。调用方负责提交。"""
    try:
        gate = json.loads(job.gate_json or "{}")
    except json.JSONDecodeError:
        gate = {}
    try:
        metrics = json.loads(job.metrics_json or "[]")
    except json.JSONDecodeError:
        metrics = []
    if not isinstance(gate, dict) or not gate.get("checks"):
        result = {"passed": False, "checks": [], "metrics": {}, "epoch": None}
    else:
        result = evaluate_gate(metrics if isinstance(metrics, list) else [], gate)
    job.gate_status = "passed" if result["passed"] else "failed"
    job.gate_result_json = json.dumps(result, ensure_ascii=False)
    return result


def _check_row(check: dict[str, Any], value: float | None, passed: bool, reason: str) -> dict[str, Any]:
    return {
        "metric": check.get("metric"),
        "op": check.get("op"),
        "threshold": check.get("threshold"),
        "value": value,
        "passed": passed,
        "reason": reason,
    }
