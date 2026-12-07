from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.auth.service import COOKIE, resolve_session, seed_identity
from app.config import settings
from app.database import SessionLocal, init_db
from app.gates import seed_gates
from app.routers import annotations, auth, catalog, datasets, imports, jobs, monitor, registry, tracking
from app.services.storage import seed_sample_if_empty
from app.worker import worker_loop

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    if SessionLocal is not None:
        db = SessionLocal()
        try:
            seed_identity(db)
            seed_gates(db)
            if settings.auto_seed:
                seed_sample_if_empty(db)
        finally:
            db.close()
    stop = threading.Event()
    thread: threading.Thread | None = None
    if settings.embedded_worker:
        thread = threading.Thread(target=worker_loop, args=(stop,), name="kmlops-worker", daemon=True)
        thread.start()
    yield
    stop.set()
    if thread is not None:
        thread.join(timeout=2)


app = FastAPI(title="KMLOPS", version="0.4.0", lifespan=lifespan)

_PUBLIC = {
    ("GET", "/"),
    ("GET", "/api/health"),
    ("POST", "/api/auth/login"),
    ("POST", "/api/cvat/webhook"),
    ("POST", "/api/label-studio/webhook"),
}


def _is_public(request: Request) -> bool:
    path = request.url.path
    if request.method == "OPTIONS":
        return True
    if (request.method, path) in _PUBLIC:
        return True
    return path in {"/docs", "/redoc", "/openapi.json"} or path.startswith("/docs/")


@app.middleware("http")
async def require_login(request: Request, call_next):
    if _is_public(request) or not request.url.path.startswith("/api/"):
        return await call_next(request)
    token = request.cookies.get(COOKIE, "")
    if not token or SessionLocal is None:
        return JSONResponse({"detail": "请先登录"}, status_code=401)
    db = SessionLocal()
    try:
        resolved = resolve_session(db, token)
        if resolved is None:
            identity = None
        else:
            user, role, workspace_id = resolved
            identity = (user.id, user.username, role, workspace_id)
    finally:
        db.close()
    if identity is None:
        return JSONResponse({"detail": "请先登录"}, status_code=401)
    request.state.user_id, request.state.username, request.state.role, request.state.workspace_id = identity
    return await call_next(request)


app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.web_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(catalog.router)
app.include_router(auth.router)
app.include_router(datasets.router)
app.include_router(imports.router)
app.include_router(annotations.router)
app.include_router(jobs.router)
app.include_router(tracking.router)
app.include_router(registry.router)
app.include_router(monitor.router)


@app.get("/")
def root() -> dict[str, str]:
    return {"name": "KMLOPS", "health": "/api/health", "docs": "/docs"}
