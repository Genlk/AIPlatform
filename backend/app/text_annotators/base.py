"""把纯文本交给外部标注工具的接口。

实现一个类，提供 create_task 与 pull，再登记到 registry。
平台只负责把文档送出去、把拉回来的 JSONL 冻结成新版本。
不要在适配器里编造标注。
"""

from __future__ import annotations

from typing import Any, Protocol


class TextAnnotator(Protocol):
    id: str
    display_name: str
    description: str
    implemented: bool

    def create_task(self, documents: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
        """在外部工具里建一个任务，返回至少包含 external_id 的字典。"""

    def pull(self, external_id: str, config: dict[str, Any]) -> list[dict[str, Any]]:
        """取回已标注文档。每条记录使用平台的 JSONL 字段。"""


class ExternalTextAnnotator:
    id = "external"
    display_name = "外部文本标注"
    description = "本阶段不内置文本标注界面。实现 create_task 与 pull，或直接导入 JSONL。"
    implemented = False

    def create_task(self, documents: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError(
            "外部文本标注器尚未接入。请导入已标注的 JSONL，或在 backend/app/text_annotators/ 实现适配器并登记到 registry.py。"
        )

    def pull(self, external_id: str, config: dict[str, Any]) -> list[dict[str, Any]]:
        raise NotImplementedError(
            "外部文本标注器尚未接入，不能拉回标注。请导入 JSONL。"
        )


_ADAPTERS: list[TextAnnotator] = [ExternalTextAnnotator()]


def list_text_annotators() -> list[TextAnnotator]:
    return list(_ADAPTERS)


def get_text_annotator(annotator_id: str) -> TextAnnotator:
    for item in _ADAPTERS:
        if item.id == annotator_id:
            return item
    raise KeyError(annotator_id)
