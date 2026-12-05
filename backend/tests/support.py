from __future__ import annotations

import os

from fastapi.testclient import TestClient


def login(client: TestClient, username: str = "admin", password: str | None = None) -> dict:
    secret = password if password is not None else os.environ.get("KMLOPS_ADMIN_PASSWORD", "changeme-admin")
    response = client.post("/api/auth/login", json={"username": username, "password": secret})
    assert response.status_code == 200, response.text
    return response.json()
