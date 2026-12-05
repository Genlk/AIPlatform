from __future__ import annotations

import re

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth.deps import require_admin
from app.auth.passwords import hash_password, verify_password
from app.auth.service import (
    COOKIE,
    ROLES,
    SESSION_DAYS,
    admin_count,
    authenticate,
    create_session,
    default_workspace,
    drop_session,
    record_audit,
    role_for,
)
from app.config import settings
from app.database import get_db
from app.models import AuditLog, Membership, User, Workspace, new_id, now_iso

router = APIRouter(prefix="/api", tags=["auth"])
_USERNAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class LoginBody(BaseModel):
    username: str
    password: str


class PasswordBody(BaseModel):
    current_password: str
    new_password: str = Field(min_length=8, max_length=128)


class UserCreate(BaseModel):
    username: str
    password: str = Field(min_length=8, max_length=128)
    role: str
    display_name: str = ""


class UserPatch(BaseModel):
    role: str | None = None
    disabled: bool | None = None
    password: str | None = Field(default=None, min_length=8, max_length=128)
    display_name: str | None = None


def _public_user(db: Session, user: User) -> dict:
    role, workspace_id = role_for(db, user.id)
    workspace = db.get(Workspace, workspace_id) if workspace_id else None
    return {
        "id": user.id,
        "username": user.username,
        "display_name": user.display_name,
        "disabled": bool(user.disabled),
        "role": role,
        "workspace_id": workspace_id,
        "workspace_name": workspace.name if workspace else "",
        "created_at": user.created_at,
    }


def _set_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        COOKIE,
        token,
        httponly=True,
        samesite="lax",
        max_age=SESSION_DAYS * 24 * 60 * 60,
        path="/",
        secure=settings.cookie_secure,
    )


@router.post("/auth/login")
def login(body: LoginBody, response: Response, db: Session = Depends(get_db)) -> dict:
    user = authenticate(db, body.username, body.password)
    if user is None:
        raise HTTPException(status_code=401, detail="用户名或密码不正确")
    token = create_session(db, user)
    record_audit(db, actor_id=user.id, actor_name=user.username, action="login", target=user.username)
    db.commit()
    _set_cookie(response, token)
    return _public_user(db, user)


@router.post("/auth/logout")
def logout(request: Request, response: Response, db: Session = Depends(get_db)) -> dict:
    token = request.cookies.get(COOKIE, "")
    if token:
        drop_session(db, token)
        db.commit()
    response.delete_cookie(COOKIE, path="/")
    return {"ok": True}


@router.get("/auth/me")
def me(request: Request, db: Session = Depends(get_db)) -> dict:
    user = db.get(User, request.state.user_id)
    if user is None:
        raise HTTPException(status_code=401, detail="请先登录")
    payload = _public_user(db, user)
    payload["identity_provider"] = "local"
    return payload


@router.post("/auth/password")
def change_password(body: PasswordBody, request: Request, db: Session = Depends(get_db)) -> dict:
    user = db.get(User, request.state.user_id)
    if user is None or not verify_password(body.current_password, user.password_hash):
        raise HTTPException(status_code=422, detail="当前密码不正确")
    user.password_hash = hash_password(body.new_password)
    db.commit()
    return {"ok": True}


@router.get("/users")
def list_users(request: Request, db: Session = Depends(get_db)) -> list[dict]:
    require_admin(request)
    rows = db.scalars(select(User).order_by(User.created_at)).all()
    return [_public_user(db, row) for row in rows]


@router.post("/users")
def create_user(body: UserCreate, request: Request, db: Session = Depends(get_db)) -> dict:
    require_admin(request)
    if not _USERNAME.match(body.username):
        raise HTTPException(status_code=422, detail="用户名只能包含字母、数字、点、下划线和短横线")
    if body.role not in ROLES:
        raise HTTPException(status_code=422, detail="角色只能是 admin、member 或 annotator")
    if db.scalar(select(User).where(User.username == body.username)):
        raise HTTPException(status_code=409, detail="用户名已存在")
    workspace = default_workspace(db)
    user = User(
        id=new_id(),
        username=body.username,
        password_hash=hash_password(body.password),
        display_name=body.display_name.strip() or body.username,
        created_at=now_iso(),
    )
    db.add(user)
    db.flush()
    db.add(Membership(user_id=user.id, workspace_id=workspace.id, role=body.role, created_at=now_iso()))
    record_audit(
        db,
        actor_id=request.state.user_id,
        actor_name=request.state.username,
        action="user.create",
        target=user.username,
        detail=body.role,
    )
    db.commit()
    db.refresh(user)
    return _public_user(db, user)


@router.patch("/users/{user_id}")
def patch_user(user_id: str, body: UserPatch, request: Request, db: Session = Depends(get_db)) -> dict:
    require_admin(request)
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="用户不存在")
    membership = db.scalars(select(Membership).where(Membership.user_id == user.id)).first()
    if body.role is not None:
        if body.role not in ROLES:
            raise HTTPException(status_code=422, detail="角色只能是 admin、member 或 annotator")
        if membership and membership.role == "admin" and body.role != "admin" and admin_count(db) <= 1:
            raise HTTPException(status_code=409, detail="至少保留一名管理员")
        if membership is None:
            workspace = default_workspace(db)
            membership = Membership(user_id=user.id, workspace_id=workspace.id, role=body.role, created_at=now_iso())
            db.add(membership)
        else:
            membership.role = body.role
    if body.disabled is not None:
        if body.disabled and membership and membership.role == "admin" and admin_count(db) <= 1:
            raise HTTPException(status_code=409, detail="至少保留一名管理员")
        user.disabled = 1 if body.disabled else 0
    if body.password:
        user.password_hash = hash_password(body.password)
    if body.display_name is not None:
        user.display_name = body.display_name.strip()
    db.commit()
    return _public_user(db, user)


@router.get("/audit")
def list_audit(request: Request, db: Session = Depends(get_db), limit: int = 100) -> list[dict]:
    require_admin(request)
    limit = min(max(limit, 1), 300)
    rows = db.scalars(select(AuditLog).order_by(AuditLog.created_at.desc()).limit(limit)).all()
    return [
        {
            "id": row.id,
            "actor_name": row.actor_name,
            "action": row.action,
            "target": row.target,
            "detail": row.detail,
            "created_at": row.created_at,
        }
        for row in rows
    ]
