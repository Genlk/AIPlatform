from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import httpx

COCO_FORMAT = "COCO 1.0"
KEYPOINTS_FORMAT = "COCO Keypoints 1.0"
DATUMARO_FORMAT = "Datumaro 1.0"
XML_FORMAT = "CVAT for images 1.1"


class CvatError(Exception):
    pass


class HttpCvatClient:
    """官方 CVAT REST。登录后使用 Token 头，不改 CVAT 本身。"""

    def __init__(self, base_url: str, username: str, password: str) -> None:
        self.base = base_url.rstrip("/")
        self.http = httpx.Client(base_url=self.base, timeout=60.0)
        try:
            response = self.http.post("/api/auth/login", json={"username": username, "password": password})
        except httpx.HTTPError as exc:
            self.close()
            raise CvatError("无法连接标注服务") from exc
        if response.status_code in {400, 401, 403}:
            self.close()
            raise CvatError("无法登录标注服务，请检查地址、用户名和密码")
        if response.status_code >= 400:
            self.close()
            raise CvatError(f"标注服务登录失败（{response.status_code}）")
        token = response.json().get("key")
        if not token:
            self.close()
            raise CvatError("标注服务没有返回登录令牌")
        self.http.headers["Authorization"] = f"Token {token}"

    def close(self) -> None:
        self.http.close()

    def create_project(self, name: str, labels: list[dict[str, Any]]) -> int:
        response = self._post("/api/projects", json={"name": name, "labels": labels})
        return int(response.json()["id"])

    def create_task(self, name: str, project_id: int) -> int:
        response = self._post("/api/tasks", json={"name": name, "project_id": project_id})
        return int(response.json()["id"])

    def upload_media(self, task_id: int, paths: list[Path]) -> None:
        files = []
        handles = []
        try:
            for path in paths:
                handle = path.open("rb")
                handles.append(handle)
                files.append(("client_files", (path.name, handle, "application/octet-stream")))
            response = self.http.post(
                f"/api/tasks/{task_id}/data",
                data={"image_quality": "70"},
                files=files,
            )
        except httpx.HTTPError as exc:
            raise CvatError("向标注服务上传文件失败") from exc
        finally:
            for handle in handles:
                handle.close()
        if response.status_code >= 400:
            raise CvatError(f"标注服务拒绝了上传的文件（{response.status_code}）")
        self._wait_until_ready(task_id)

    def create_webhook(self, project_id: int, target_url: str, secret: str) -> None:
        self._post(
            "/api/webhooks",
            json={
                "target_url": target_url,
                "content_type": "application/json",
                "secret": secret,
                "is_active": True,
                "enable_ssl": False,
                "events": ["update:job", "update:task"],
                "type": "project",
                "project_id": project_id,
            },
        )

    def get_task(self, task_id: int) -> dict[str, Any]:
        response = self._get(f"/api/tasks/{task_id}")
        return response.json()

    def export_dataset(self, task_id: int, format_name: str) -> bytes:
        response = self.http.post(
            f"/api/tasks/{task_id}/dataset/export",
            params={"format": format_name, "save_images": "false"},
        )
        if response.status_code == 404:
            response = self.http.get(
                f"/api/tasks/{task_id}/annotations",
                params={"format": format_name, "action": "download"},
            )
        if response.status_code >= 400:
            raise CvatError(f"标注服务无法导出 {format_name}（{response.status_code}）")
        return self._finish_export(response)

    def _wait_until_ready(self, task_id: int) -> None:
        for _ in range(40):
            task = self.get_task(task_id)
            if int(task.get("size") or 0) > 0:
                return
            time.sleep(0.5)
        raise CvatError("标注服务还没有完成数据导入")

    def _finish_export(self, response: httpx.Response) -> bytes:
        content_type = response.headers.get("content-type", "")
        if response.status_code == 200 and ("zip" in content_type or response.content[:2] == b"PK"):
            return response.content
        try:
            payload = response.json()
        except ValueError:
            raise CvatError("标注服务返回了无法识别的导出结果") from None
        rq_id = payload.get("rq_id") or payload.get("id")
        if not rq_id:
            raise CvatError("标注服务没有返回导出任务编号")
        for _ in range(90):
            status = self._get(f"/api/requests/{rq_id}")
            body = status.json()
            state = str(body.get("status") or body.get("state") or "").lower()
            if state in {"finished", "completed", "success"}:
                result = body.get("result_url") or f"/api/requests/{rq_id}/result"
                if str(result).startswith("/"):
                    result = self.base + str(result)
                downloaded = self.http.get(str(result))
                if downloaded.status_code >= 400:
                    raise CvatError("标注服务导出文件下载失败")
                return downloaded.content
            if state in {"failed", "failure", "error"}:
                message = body.get("message") or body.get("exc_info") or "标注服务导出失败"
                raise CvatError(str(message)[:500])
            time.sleep(1)
        raise CvatError("等待标注服务导出超时")

    def _post(self, path: str, json: dict[str, Any]) -> httpx.Response:
        try:
            response = self.http.post(path, json=json)
        except httpx.HTTPError as exc:
            raise CvatError("无法连接标注服务") from exc
        if response.status_code >= 400:
            raise CvatError(f"标注服务返回错误（{response.status_code}）")
        return response

    def _get(self, path: str) -> httpx.Response:
        try:
            response = self.http.get(path)
        except httpx.HTTPError as exc:
            raise CvatError("无法连接标注服务") from exc
        if response.status_code >= 400:
            raise CvatError(f"标注服务返回错误（{response.status_code}）")
        return response


def labels_from_categories(categories: list[dict[str, Any]]) -> list[dict[str, Any]]:
    labels = []
    for category in categories:
        name = str(category.get("name") or "").strip()
        if not name:
            continue
        keypoints = category.get("keypoints") if isinstance(category.get("keypoints"), list) else []
        label: dict[str, Any] = {"name": name, "attributes": [_text_attribute()]}
        if keypoints:
            label["type"] = "skeleton"
            label["sublabels"] = [{"name": str(point), "type": "points"} for point in keypoints if str(point).strip()]
        else:
            label["type"] = "any"
        labels.append(label)
    if not labels:
        labels.append({"name": "object", "type": "any", "attributes": [_text_attribute()]})
    return labels


def _text_attribute() -> dict[str, Any]:
    return {
        "name": "text",
        "mutable": True,
        "input_type": "text",
        "default_value": "",
        "values": [],
    }
