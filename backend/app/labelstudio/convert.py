"""Label Studio 项目配置和导出，与平台 JSONL 字段对齐。

平台不编造标注：拉不回来的文档保持原标签。
"""

from __future__ import annotations

from html import escape
from typing import Any

_COLORS = ("#2f6f4e", "#8c4a2f", "#3d5a80", "#6b4c7a", "#8a6a2f")


def label_config(documents: list[dict[str, Any]]) -> str:
    choices = _unique(label for document in documents for label in document.get("labels") or [])
    spans = _unique(span.get("label") for document in documents for span in document.get("spans") or [])
    if not choices:
        choices = ["label"]
    if not spans:
        spans = ["span"]
    choice_xml = "\n".join(f'    <Choice value="{escape(str(label))}"/>' for label in choices)
    span_xml = "\n".join(
        f'    <Label value="{escape(str(label))}" background="{_COLORS[index % len(_COLORS)]}"/>'
        for index, label in enumerate(spans)
    )
    return (
        "<View>\n"
        '  <Text name="text" value="$text"/>\n'
        '  <Header value="整篇类别"/>\n'
        '  <Choices name="labels" toName="text" choice="multiple">\n'
        f"{choice_xml}\n"
        "  </Choices>\n"
        '  <Header value="片段"/>\n'
        '  <Labels name="spans" toName="text">\n'
        f"{span_xml}\n"
        "  </Labels>\n"
        "</View>"
    )


def tasks_from_documents(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tasks = []
    for document in documents:
        tasks.append(
            {
                "data": {
                    "text": str(document.get("text") or ""),
                    "doc_id": str(document.get("id")),
                }
            }
        )
    return tasks


def documents_from_export(payload: Any) -> list[dict[str, Any]]:
    """把 Label Studio 的 JSON 导出转成平台 JSONL 记录。没有 result 的任务会被跳过。"""
    rows = _export_rows(payload)
    documents: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        data = row.get("data") if isinstance(row.get("data"), dict) else {}
        text = data.get("text")
        if not isinstance(text, str):
            continue
        result = _latest_result(row.get("annotations"))
        if result is None:
            continue
        labels: list[str] = []
        spans: list[dict[str, Any]] = []
        for item in result:
            if not isinstance(item, dict):
                continue
            value = item.get("value") if isinstance(item.get("value"), dict) else {}
            kind = str(item.get("type") or "")
            if kind == "choices":
                labels.extend(str(label) for label in value.get("choices") or [] if str(label))
            elif kind == "labels":
                start, end = value.get("start"), value.get("end")
                names = [str(label) for label in value.get("labels") or [] if str(label)]
                if isinstance(start, int) and isinstance(end, int) and names and 0 <= start <= end <= len(text):
                    spans.append({"start": start, "end": end, "label": names[0]})
        doc_id = data.get("doc_id", row.get("id"))
        documents.append({"id": doc_id, "text": text, "labels": labels, "spans": spans})
    return documents


def merge_documents(source: list[dict[str, Any]], pulled: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """用拉回的标签覆盖同 id 文档。拉不回来的文档保持原样。"""
    by_id = {str(item.get("id")): item for item in pulled}
    merged: list[dict[str, Any]] = []
    for document in source:
        incoming = by_id.get(str(document.get("id")))
        if incoming is None:
            merged.append(dict(document))
            continue
        updated = dict(document)
        updated["labels"] = list(incoming.get("labels") or [])
        updated["spans"] = list(incoming.get("spans") or [])
        merged.append(updated)
    return merged


def _export_rows(payload: Any) -> list[Any]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("tasks", "results", "items"):
            if isinstance(payload.get(key), list):
                return payload[key]
    return []


def _latest_result(annotations: Any) -> list[Any] | None:
    if not isinstance(annotations, list) or not annotations:
        return None
    for annotation in reversed(annotations):
        if isinstance(annotation, dict) and isinstance(annotation.get("result"), list) and annotation["result"]:
            return annotation["result"]
    return None


def _unique(values: Any) -> list[str]:
    found: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if text and text not in found:
            found.append(text)
    return found
