"""身份来源。

本阶段只有本地口令。以后若要接组织目录或单点登录，在这里增加一个
IdentityProvider，并用环境变量 KMLOPS_IDENTITY_PROVIDER 选择。
标注工具的企业登录不在这里，也不要假设它已经打开。
"""

from __future__ import annotations

import os

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth.passwords import verify_password
from app.models import User


class LocalPasswordProvider:
    id = "local"

    def authenticate(self, db: Session, username: str, password: str) -> User | None:
        user = db.scalar(select(User).where(User.username == username.strip()))
        if user is None or user.disabled:
            return None
        if not verify_password(password, user.password_hash):
            return None
        return user


def get_identity_provider() -> LocalPasswordProvider:
    name = os.environ.get("KMLOPS_IDENTITY_PROVIDER", "local").strip() or "local"
    if name != "local":
        raise RuntimeError(f"尚未实现身份来源 {name}。本阶段只提供 local。")
    return LocalPasswordProvider()
