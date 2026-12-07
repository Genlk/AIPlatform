"""把纯文本文档交给 Label Studio 社区版。

create_task 建项目并导入原文，pull 把导出结果转回平台的 JSONL 字段。
图像里的文字不走这里。
"""

from __future__ import annotations

from typing import Any

from app.config import settings
from app.labelstudio.client import HttpLabelStudioClient, LabelStudioError
from app.labelstudio.convert import documents_from_export, label_config, tasks_from_documents


class LabelStudioAnnotator:
    id = "label_studio"
    display_name = "Label Studio"
    description = "把纯文本文档送到 Label Studio 社区版。标注完成后拉回 labels 和 spans，并冻结成新版本。"
    implemented = True

    def create_task(self, documents: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
        if not settings.label_studio_url:
            raise LabelStudioError("未配置 KMLOPS_LABEL_STUDIO_URL")
        title = str(config.get("title") or "KMLOPS 文本")
        client = _client()
        try:
            project = client.create_project(title, label_config(documents), "由 KMLOPS 创建的纯文本标注项目")
            project_id = int(project["id"])
            client.import_tasks(project_id, tasks_from_documents(documents))
            webhook = str(config.get("webhook_url") or "")
            secret = str(config.get("webhook_secret") or "")
            webhook_error = ""
            if webhook and secret:
                try:
                    client.create_webhook(project_id, webhook, secret)
                except LabelStudioError as exc:
                    webhook_error = str(exc)
        finally:
            client.close()
        ui = settings.label_studio_ui_url or settings.label_studio_url
        return {
            "external_id": str(project_id),
            "project_id": project_id,
            "url": f"{ui}/projects/{project_id}/data",
            "webhook_error": webhook_error,
        }

    def pull(self, external_id: str, config: dict[str, Any]) -> list[dict[str, Any]]:
        del config
        if not settings.label_studio_url:
            raise LabelStudioError("未配置 KMLOPS_LABEL_STUDIO_URL")
        client = _client()
        try:
            exported = client.export_project(int(external_id))
        finally:
            client.close()
        return documents_from_export(exported)


def _client() -> HttpLabelStudioClient:
    return HttpLabelStudioClient(
        settings.label_studio_url,
        settings.label_studio_username,
        settings.label_studio_password,
        settings.label_studio_token,
    )
