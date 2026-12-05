from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol


@dataclass
class ConvertContext:
    job_id: str
    onnx_path: Path
    meta: dict[str, Any]
    calibration_dir: Path | None
    config: dict[str, Any]
    work_dir: Path
    log: Callable[[str], None]


@dataclass
class ConvertResult:
    package_path: Path
    manifest: dict[str, Any]


class SocPlugin(Protocol):
    id: str
    display_name: str
    description: str
    soc_family: str
    config_schema: dict[str, Any]
    implemented: bool

    def convert(self, ctx: ConvertContext) -> ConvertResult: ...
