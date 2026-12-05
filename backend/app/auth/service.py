from __future__ import annotations

import secrets
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.auth.passwords import hash_password
from app.auth.providers import get_identity_provider
from app.config import settings
from app.models import AuditLog, AuthSession, Dataset, Membership, User, Workspace, new_id, now_iso

ROLES = ("admin", "member", "annotator")
SESSION_DAYS = 7
COOKIE = "kmlops_session"


def record_audit(
    db: Session,
    *,
    actor_id: str,
    actor_name: str,
    action: str,
    target: str = "",
    detail: str = "",
) -> None:
    db.add(
        AuditLog(
            actor_id=actor_id,
            actor_name=actor_name,
            action=action,
            target=target[:200],
            detail=detail[:2000],
            created_at=now_iso(),
        )
    )


def seed_identity(db: Session) -> Workspace:
    workspace = db.scalars(select(Workspace).order_by(Workspace.created_at)).first()
    if workspace is None:
        workspace = Workspace(id=new_id(), name="默认工作区", created_at=now_iso())
        db.add(workspace)
        db.flush()
    username = settings.admin_username
    user = db.scalar(select(User).where(User.username == username))
    if user is None:
        user = User(
            id=new_id(),
            username=username,
            password_hash=hash_password(settings.admin_password),
            display_name="管理员",
            created_at=now_iso(),
        )
        db.add(user)
        db.flush()
    elif settings.admin_reset:
        user.password_hash = hash_password(settings.admin_password)
        user.disabled = 0
    membership = db.scalar(
        select(Membership).where(
            Membership.user_id == user.id,
            Membership.workspace_id == workspace.id,
        )
    )
    if membership is None:
        db.add(
            Membership(
                user_id=user.id,
                workspace_id=workspace.id,
                role="admin",
                created_at=now_iso(),
            )
        )
    for dataset in db.scalars(select(Dataset).where(Dataset.workspace_id == "")).all():
        dataset.workspace_id = workspace.id
        if not dataset.kind:
            dataset.kind = "image"
    db.commit()
    return workspace


def default_workspace(db: Session) -> Workspace:
    workspace = db.scalars(select(Workspace).order_by(Workspace.created_at)).first()
    if workspace is None:
        return seed_identity(db)
    return workspace


def role_for(db: Session, user_id: str) -> tuple[str, str]:
    membership = db.scalars(select(Membership).where(Membership.user_id == user_id)).first()
    if membership is None:
        return "", ""
    return membership.role, membership.workspace_id


def create_session(db: Session, user: User) -> str:
    token = secrets.token_urlsafe(32)
    expires = datetime.now(timezone.utc) + timedelta(days=SESSION_DAYS)
    db.add(
        AuthSession(
            token=token,
            user_id=user.id,
            created_at=now_iso(),
            expires_at=expires.replace(microsecond=0).isoformat(),
        )
    )
    return token


def resolve_session(db: Session, token: str) -> tuple[User, str, str] | None:
    row = db.get(AuthSession, token)
    if row is None:
        return None
    try:
        expires = datetime.fromisoformat(row.expires_at)
    except ValueError:
        db.delete(row)
        db.commit()
        return None
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=timezone.utc)
    if expires < datetime.now(timezone.utc):
        db.delete(row)
        db.commit()
        return None
    user = db.get(User, row.user_id)
    if user is None or user.disabled:
        return None
    role, workspace_id = role_for(db, user.id)
    return user, role, workspace_id


def drop_session(db: Session, token: str) -> None:
    row = db.get(AuthSession, token)
    if row is not None:
        db.delete(row)


def authenticate(db: Session, username: str, password: str) -> User | None:
    return get_identity_provider().authenticate(db, username, password)


def admin_count(db: Session) -> int:
    return int(
        db.scalar(select(func.count()).select_from(Membership).where(Membership.role == "admin")) or 0
    )
