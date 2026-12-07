from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import settings


class Base(DeclarativeBase):
    pass


engine: Engine | None = None
SessionLocal: sessionmaker[Session] | None = None


def init_engine() -> None:
    global engine, SessionLocal
    if engine is not None and SessionLocal is not None:
        return
    settings.ensure_dirs()
    engine = create_engine(
        f"sqlite:///{settings.db_path}",
        connect_args={"check_same_thread": False, "timeout": 30},
    )

    @event.listens_for(engine, "connect")
    def _pragma(dbapi_conn, _connection_record) -> None:  # type: ignore[no-untyped-def]
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA busy_timeout=30000")
        cursor.close()

    SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def init_db() -> None:
    if engine is None:
        init_engine()
    from app import models  # noqa: F401

    assert engine is not None
    Base.metadata.create_all(engine)
    _migrate()


def _migrate() -> None:
    """给已经存在的 SQLite 补上新列。create_all 不会改旧表。"""
    assert engine is not None
    additions = {
        "datasets": {
            "kind": "VARCHAR(20) DEFAULT 'image'",
            "text_kind": "VARCHAR(20) DEFAULT ''",
            "workspace_id": "VARCHAR(32) DEFAULT ''",
        },
        "dataset_versions": {
            "summary_json": "TEXT DEFAULT '{}'",
        },
        "train_jobs": {
            "gate_json": "TEXT DEFAULT ''",
            "gate_status": "VARCHAR(20) DEFAULT ''",
            "gate_result_json": "TEXT DEFAULT ''",
        },
        "artifacts": {
            "released": "INTEGER DEFAULT 0",
            "released_at": "VARCHAR(40) DEFAULT ''",
        },
        "annotation_tasks": {
            "tool": "VARCHAR(32) DEFAULT 'cvat'",
            "external_id": "VARCHAR(40) DEFAULT ''",
        },
    }
    with engine.begin() as conn:
        for table, columns in additions.items():
            rows = conn.execute(text(f"PRAGMA table_info({table})")).fetchall()
            existing = {row[1] for row in rows}
            if not existing:
                continue
            for name, ddl in columns.items():
                if name not in existing:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}"))


init_engine()


def get_db() -> Generator[Session, None, None]:
    if SessionLocal is None:
        init_engine()
    assert SessionLocal is not None
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def claim_queued(table: str) -> str | None:
    """原子领取一条排队任务。table 只能是内部常量。"""
    if table not in {"train_jobs", "convert_jobs"}:
        raise ValueError(table)
    if engine is None:
        init_engine()
    assert engine is not None
    with engine.connect() as conn:
        conn.execute(text("BEGIN IMMEDIATE"))
        row = conn.execute(
            text(f"SELECT id FROM {table} WHERE status = 'queued' ORDER BY created_at LIMIT 1")
        ).first()
        if row is None:
            conn.execute(text("ROLLBACK"))
            return None
        updated = conn.execute(
            text(
                f"UPDATE {table} SET status = 'running', started_at = :now "
                "WHERE id = :id AND status = 'queued'"
            ),
            {"id": row[0], "now": _now()},
        )
        conn.execute(text("COMMIT"))
        if updated.rowcount != 1:
            return None
        return str(row[0])


def _now() -> str:
    from app.models import now_iso

    return now_iso()
