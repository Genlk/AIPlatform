from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol


@dataclass
class TrainContext:
    job_id: str
    task: str
    images_dir: Path
    coco: dict
    config: dict
    work_dir: Path
    log: Callable[[str], None]
    report_metrics: Callable[[dict], None]
    should_cancel: Callable[[], bool]
    kind: str = "image"
    document: dict | None = None


@dataclass
class TrainResult:
    onnx_path: Path
    metrics: dict
    meta: dict


class TrainingAdapter(Protocol):
    id: str
    display_name: str
    description: str
    supported_tasks: list[str]
    implemented: bool

    def train(self, ctx: TrainContext) -> TrainResult: ...


class Cancelled(Exception):
    """训练在轮次之间被取消。"""
