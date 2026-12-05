from __future__ import annotations

from fastapi import HTTPException, Request


def require_writer(request: Request) -> None:
    if getattr(request.state, "role", "") not in {"admin", "member"}:
        raise HTTPException(status_code=403, detail="当前角色不能执行此操作")


def require_admin(request: Request) -> None:
    if getattr(request.state, "role", "") != "admin":
        raise HTTPException(status_code=403, detail="需要管理员")
