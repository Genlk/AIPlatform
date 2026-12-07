from __future__ import annotations

import logging
import threading

from app.auth.service import seed_identity
from app.config import settings
from app.database import SessionLocal, init_db
from app.gates import seed_gates
from app.services.runner import run_pending_once
from app.services.storage import seed_sample_if_empty

logger = logging.getLogger("kmlops.worker")


def worker_loop(stop: threading.Event) -> None:
    while not stop.is_set():
        try:
            did = run_pending_once()
        except Exception:
            logger.exception("执行队列任务失败")
            did = False
        if not did:
            stop.wait(1.0)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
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
    logger.info("KMLOPS 任务执行器已启动")
    worker_loop(threading.Event())


if __name__ == "__main__":
    main()
