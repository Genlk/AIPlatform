"""文本标注器登记。external 保持拒绝；label_studio 对接社区版。"""

from __future__ import annotations

from app.text_annotators.base import ExternalTextAnnotator, TextAnnotator
from app.text_annotators.label_studio import LabelStudioAnnotator

_ADAPTERS: list[TextAnnotator] = [LabelStudioAnnotator(), ExternalTextAnnotator()]


def list_text_annotators() -> list[TextAnnotator]:
    return list(_ADAPTERS)


def get_text_annotator(annotator_id: str) -> TextAnnotator:
    for item in _ADAPTERS:
        if item.id == annotator_id:
            return item
    raise KeyError(annotator_id)
