"""Label Studio 社区版 REST。只创建项目、导入文本、注册回调和导出。"""

from __future__ import annotations

from typing import Any

import httpx


class LabelStudioError(RuntimeError):
    pass


class HttpLabelStudioClient:
    def __init__(self, base_url: str, username: str, password: str, token: str = "") -> None:
        self.base_url = base_url.rstrip("/")
        self.username = username
        self.password = password
        self._given_token = token.strip()
        self._http = httpx.Client(base_url=self.base_url, timeout=60.0, follow_redirects=True)
        self._token = ""

    def close(self) -> None:
        self._http.close()

    def create_project(self, title: str, label_config: str, description: str) -> dict[str, Any]:
        return self._json("POST", "/api/projects", {"title": title, "label_config": label_config, "description": description})

    def import_tasks(self, project_id: int, tasks: list[dict[str, Any]]) -> None:
        self._json("POST", f"/api/projects/{project_id}/import", tasks)

    def create_webhook(self, project_id: int, url: str, secret: str) -> None:
        self._json(
            "POST",
            "/api/webhooks/",
            {
                "project": project_id,
                "url": url,
                "send_payload": True,
                "send_for_all_actions": False,
                "is_active": True,
                "actions": ["ANNOTATION_CREATED", "ANNOTATION_UPDATED"],
                "headers": {"X-Kmlops-Token": secret},
            },
        )

    def export_project(self, project_id: int) -> Any:
        response = self._request("GET", f"/api/projects/{project_id}/export?exportType=JSON")
        if response.status_code >= 400:
            raise LabelStudioError(f"标注服务导出失败（{response.status_code}）")
        return response.json()

    def get_project(self, project_id: int) -> dict[str, Any]:
        payload = self._json("GET", f"/api/projects/{project_id}")
        return payload if isinstance(payload, dict) else {}

    def _json(self, method: str, path: str, body: Any | None = None) -> Any:
        response = self._request(method, path, body)
        if response.status_code >= 400:
            detail = response.text[:300]
            raise LabelStudioError(f"标注服务返回 {response.status_code}：{detail}")
        if not response.content:
            return {}
        return response.json()

    def _request(self, method: str, path: str, body: Any | None = None) -> httpx.Response:
        self._ensure_token()
        kwargs: dict[str, Any] = {"headers": {"Authorization": f"Token {self._token}"}}
        if body is not None:
            kwargs["json"] = body
        try:
            return self._http.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise LabelStudioError("无法连接文本标注服务") from exc

    def _ensure_token(self) -> None:
        if self._token:
            return
        if self._given_token:
            self._token = self._given_token
            return
        try:
            page = self._http.get("/user/login/")
        except httpx.HTTPError as exc:
            raise LabelStudioError("无法连接文本标注服务") from exc
        if page.status_code >= 500:
            raise LabelStudioError(f"文本标注服务不可用（{page.status_code}）")
        csrf = self._http.cookies.get("csrftoken", "")
        try:
            logged = self._http.post(
                "/user/login/",
                data={"username": self.username, "password": self.password},
                headers={"Referer": f"{self.base_url}/user/login/", "X-CSRFToken": csrf},
            )
        except httpx.HTTPError as exc:
            raise LabelStudioError("无法连接文本标注服务") from exc
        if logged.status_code >= 400:
            raise LabelStudioError("文本标注服务登录失败，请核对账号。")
        try:
            token_response = self._http.get("/api/current-user/token")
        except httpx.HTTPError as exc:
            raise LabelStudioError("无法连接文本标注服务") from exc
        token = ""
        if token_response.status_code < 400:
            try:
                payload = token_response.json()
            except ValueError:
                payload = {}
            if isinstance(payload, dict):
                token = str(payload.get("token") or "")
        if not token:
            raise LabelStudioError("文本标注服务没有返回访问令牌。可以设置 KMLOPS_LABEL_STUDIO_TOKEN。")
        self._token = token
