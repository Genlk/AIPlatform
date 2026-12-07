from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    """仓库根目录。镜像内可通过 KMLOPS_ROOT 指向 /app。"""
    env_root = os.environ.get("KMLOPS_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parents[2]


class Settings:
    def __init__(self) -> None:
        root = repo_root()
        self.root = root
        self.data_dir = Path(os.environ.get("KMLOPS_DATA_DIR", root / "data")).resolve()
        default_sample = root / "sample_data" / "coco_mini"
        docker_sample = Path("/app/sample_data/coco_mini")
        if not default_sample.exists() and docker_sample.exists():
            default_sample = docker_sample
        self.sample_dir = Path(os.environ.get("KMLOPS_SAMPLE_DIR", default_sample)).resolve()
        self.role = os.environ.get("KMLOPS_ROLE", "all")
        if self.role == "all":
            default_worker = "1"
        else:
            default_worker = "0"
        self.embedded_worker = os.environ.get("KMLOPS_EMBEDDED_WORKER", default_worker) == "1"
        self.auto_seed = os.environ.get("KMLOPS_AUTO_SEED", "1") == "1"
        self.db_path = self.data_dir / "kmlops.db"

    @property
    def admin_username(self) -> str:
        return os.environ.get("KMLOPS_ADMIN_USERNAME", "admin").strip() or "admin"

    @property
    def admin_password(self) -> str:
        return os.environ.get("KMLOPS_ADMIN_PASSWORD", "changeme-admin")

    @property
    def admin_reset(self) -> bool:
        return os.environ.get("KMLOPS_ADMIN_RESET", "0") == "1"

    @property
    def web_origins(self) -> list[str]:
        raw = os.environ.get(
            "KMLOPS_WEB_ORIGINS",
            "http://127.0.0.1:47123,http://localhost:47123",
        )
        return [item.strip() for item in raw.split(",") if item.strip()]

    @property
    def cvat_url(self) -> str:
        return os.environ.get("KMLOPS_CVAT_URL", "").strip().rstrip("/")

    @property
    def cvat_ui_url(self) -> str:
        return os.environ.get("KMLOPS_CVAT_UI_URL", "http://localhost:8080").strip().rstrip("/")

    @property
    def cvat_username(self) -> str:
        return os.environ.get("KMLOPS_CVAT_USERNAME", "cvat")

    @property
    def cvat_password(self) -> str:
        return os.environ.get("KMLOPS_CVAT_PASSWORD", "cvat-local")

    @property
    def cvat_webhook_secret(self) -> str:
        return os.environ.get("KMLOPS_CVAT_WEBHOOK_SECRET", "")

    @property
    def public_api_url(self) -> str:
        return os.environ.get("KMLOPS_PUBLIC_API_URL", "").strip().rstrip("/")

    @property
    def cvat_mode(self) -> str:
        raw = os.environ.get("KMLOPS_CVAT_MODE", "auto").strip().lower()
        if raw in {"live", "simulate"}:
            return raw
        return "live" if self.cvat_url else "simulate"

    @property
    def label_studio_url(self) -> str:
        return os.environ.get("KMLOPS_LABEL_STUDIO_URL", "").strip().rstrip("/")

    @property
    def label_studio_ui_url(self) -> str:
        return os.environ.get("KMLOPS_LABEL_STUDIO_UI_URL", "http://localhost:8081").strip().rstrip("/")

    @property
    def label_studio_username(self) -> str:
        return os.environ.get("KMLOPS_LABEL_STUDIO_USERNAME", "labelstudio")

    @property
    def label_studio_password(self) -> str:
        return os.environ.get("KMLOPS_LABEL_STUDIO_PASSWORD", "labelstudio-local")

    @property
    def label_studio_token(self) -> str:
        return os.environ.get("KMLOPS_LABEL_STUDIO_TOKEN", "").strip()

    @property
    def label_studio_webhook_secret(self) -> str:
        return os.environ.get("KMLOPS_LABEL_STUDIO_WEBHOOK_SECRET", "")

    @property
    def label_studio_mode(self) -> str:
        raw = os.environ.get("KMLOPS_LABEL_STUDIO_MODE", "auto").strip().lower()
        if raw in {"live", "simulate"}:
            return raw
        return "live" if self.label_studio_url else "simulate"

    @property
    def cookie_secure(self) -> bool:
        return os.environ.get("KMLOPS_COOKIE_SECURE", "0") == "1"

    def ensure_dirs(self) -> None:
        for name in ("datasets", "jobs", "artifacts", "packages", "registry", "tmp"):
            (self.data_dir / name).mkdir(parents=True, exist_ok=True)


settings = Settings()
