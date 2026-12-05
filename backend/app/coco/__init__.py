"""COCO 读写、校验与按任务投影。"""

from app.coco.project import project_task
from app.coco.validate import CocoError, validate_coco

__all__ = ["CocoError", "project_task", "validate_coco"]
