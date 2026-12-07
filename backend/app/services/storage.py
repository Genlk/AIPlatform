from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.coco.validate import CocoError, assert_coco, validate_coco
from app.config import settings
from app.models import Dataset, DatasetVersion, TrainJob, new_id, now_iso

MAX_FILES = 5000
MAX_UNCOMPRESSED = 512 * 1024 * 1024
SAMPLE_NAME = "示例：常见物体"
SAMPLE_DESCRIPTION = "内置的微型合成数据，类别是人、自行车、汽车、狗和瓶子。标注为 COCO JSON，部分实例带有折线、关键点或多边形。"
VIDEO_SAMPLE_NAME = "示例：短片"
VIDEO_SAMPLE_DESCRIPTION = "内置的微型合成短片，带逐帧框、跟踪编号和动作片段。帧图在 frames 目录，方便直接训练。"
TEXT_SAMPLE_NAME = "示例：短文"
TEXT_SAMPLE_DESCRIPTION = "内置的微型文档，每行有整篇类别和片段标签，可与 JSONL 导入或 Label Studio 对齐。"
PAGE_SAMPLE_NAME = "示例：页面"
PAGE_SAMPLE_DESCRIPTION = "内置的合成页面，包含切边、版面区域、印刷体和手写文本、公式与竖式。字形是程序绘制的色块，不是真实学生材料。"


class ImportFailure(Exception):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("；".join(errors[:8]))


def seed_sample_if_empty(db: Session) -> Dataset | None:
    count = db.scalar(select(func.count()).select_from(Dataset))
    if count:
        return None
    image = None
    if settings.sample_dir.exists():
        image = import_folder(
            db,
            settings.sample_dir,
            name=SAMPLE_NAME,
            description=SAMPLE_DESCRIPTION,
            note="首次启动时导入的内置示例",
        )
    from app.services.modalities import import_text_file, import_video_folder

    video_dir = sample_root() / "video_mini"
    if video_dir.exists():
        import_video_folder(
            db,
            video_dir,
            name=VIDEO_SAMPLE_NAME,
            description=VIDEO_SAMPLE_DESCRIPTION,
            note="首次启动时导入的视频示例",
        )
    text_file = sample_root() / "text_mini" / "documents.jsonl"
    if text_file.is_file():
        import_text_file(
            db,
            text_file.read_text(encoding="utf-8"),
            name=TEXT_SAMPLE_NAME,
            description=TEXT_SAMPLE_DESCRIPTION,
            note="首次启动时导入的文本示例",
            text_kind="document",
        )
    page_dir = sample_root() / "page_mini"
    if (page_dir / "annotations.json").is_file():
        import_page_sample(db)
    return image


def sample_root() -> Path:
    return settings.sample_dir.parent


def import_video_sample(db: Session) -> Dataset:
    from app.services.modalities import import_video_folder

    folder = sample_root() / "video_mini"
    if not folder.exists():
        raise ImportFailure([f"找不到内置视频示例目录 {folder}"])
    return import_video_folder(
        db,
        folder,
        name=VIDEO_SAMPLE_NAME,
        description=VIDEO_SAMPLE_DESCRIPTION,
        note="从内置视频示例导入",
    )


def import_text_sample(db: Session) -> Dataset:
    from app.services.modalities import import_text_file

    path = sample_root() / "text_mini" / "documents.jsonl"
    if not path.is_file():
        raise ImportFailure([f"找不到内置文本示例 {path}"])
    return import_text_file(
        db,
        path.read_text(encoding="utf-8"),
        name=TEXT_SAMPLE_NAME,
        description=TEXT_SAMPLE_DESCRIPTION,
        note="从内置文本示例导入",
        text_kind="document",
    )


def import_page_sample(db: Session) -> Dataset:
    from app.pages.io import import_page_folder

    folder = sample_root() / "page_mini"
    if not (folder / "annotations.json").is_file():
        raise ImportFailure([f"找不到内置页面示例目录 {folder}"])
    return import_page_folder(
        db,
        folder,
        name=PAGE_SAMPLE_NAME,
        description=PAGE_SAMPLE_DESCRIPTION,
        note="从内置页面示例导入",
    )


def import_sample(db: Session) -> Dataset:
    if not settings.sample_dir.exists():
        raise ImportFailure([f"找不到内置示例目录 {settings.sample_dir}"])
    return import_folder(
        db,
        settings.sample_dir,
        name=SAMPLE_NAME,
        description=SAMPLE_DESCRIPTION,
        note="从内置示例重新导入",
    )


def import_folder(
    db: Session,
    folder: Path,
    name: str,
    description: str,
    note: str,
    dataset_id: str | None = None,
    kind: str = "image",
) -> Dataset:
    source, doc = _load_coco(folder)
    if doc.get("schema") == "kmlops.page.v1":
        raise ImportFailure(["这是页面标注。请使用页面导入，不要按普通图像数据集导入。"])
    try:
        assert_coco(doc)
    except CocoError as exc:
        raise ImportFailure(exc.errors) from exc
    resolved, missing = _resolve_images(folder, doc)
    if missing:
        preview = "、".join(missing[:8])
        raise ImportFailure([f"以下图片不在导入目录中：{preview}"])
    dataset = _dataset_for(db, dataset_id, name, description, kind=kind)
    version_no = _next_version(db, dataset.id)
    rel = Path("datasets") / dataset.id / f"v{version_no}"
    dest = settings.data_dir / rel
    if dest.exists():
        shutil.rmtree(dest)
    image_root = dest / "images"
    image_root.mkdir(parents=True, exist_ok=True)
    used_names: set[str] = set()
    for image, source_path in resolved:
        stored = _store_image(image_root, source_path, str(image["id"]), used_names)
        image["file_name"] = f"images/{stored}"
        image.pop("_resolved", None)
    ann_path = dest / "annotations.json"
    ann_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    record = DatasetVersion(
        dataset_id=dataset.id,
        version=version_no,
        note=note,
        image_count=len(doc["images"]),
        annotation_count=len(doc["annotations"]),
        category_count=len(doc["categories"]),
        storage_path=rel.as_posix(),
        summary_json=json.dumps(
            {"images": len(doc["images"]), "annotations": len(doc["annotations"])},
            ensure_ascii=False,
        ),
        created_at=now_iso(),
    )
    db.add(record)
    db.commit()
    db.refresh(dataset)
    _ = source
    return dataset


def import_upload(
    db: Session,
    work: Path,
    name: str,
    description: str,
    note: str,
    dataset_id: str | None = None,
) -> Dataset:
    return import_folder(db, work, name=name, description=description, note=note, dataset_id=dataset_id)


def extract_archive(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(archive) as handle:
            infos = [info for info in handle.infolist() if not info.is_dir()]
            if len(infos) > MAX_FILES:
                raise ImportFailure([f"压缩包文件数量超过 {MAX_FILES}"])
            total = sum(info.file_size for info in infos)
            if total > MAX_UNCOMPRESSED:
                raise ImportFailure(["压缩包解压后超过 512MB"])
            for info in infos:
                target = _safe_member(dest, info.filename)
                target.parent.mkdir(parents=True, exist_ok=True)
                with handle.open(info) as src, target.open("wb") as out:
                    shutil.copyfileobj(src, out)
    except zipfile.BadZipFile as exc:
        raise ImportFailure(["上传的文件不是有效的 ZIP"]) from exc


def version_dir(record: DatasetVersion) -> Path:
    return settings.data_dir / record.storage_path


def read_coco(record: DatasetVersion) -> dict[str, Any]:
    path = version_dir(record) / "annotations.json"
    return json.loads(path.read_text(encoding="utf-8"))


def latest_version(db: Session, dataset_id: str) -> DatasetVersion | None:
    return db.scalars(
        select(DatasetVersion)
        .where(DatasetVersion.dataset_id == dataset_id)
        .order_by(DatasetVersion.version.desc())
    ).first()


def get_version(db: Session, dataset_id: str, version: int) -> DatasetVersion | None:
    return db.scalars(
        select(DatasetVersion).where(
            DatasetVersion.dataset_id == dataset_id,
            DatasetVersion.version == version,
        )
    ).first()


def delete_dataset(db: Session, dataset: Dataset) -> None:
    running = db.scalars(
        select(TrainJob).where(
            TrainJob.dataset_id == dataset.id,
            TrainJob.status.in_(("queued", "running")),
        )
    ).first()
    if running is not None:
        raise ImportFailure(["该数据集仍有排队或运行中的训练任务"])
    root = settings.data_dir / "datasets" / dataset.id
    versions = db.scalars(select(DatasetVersion).where(DatasetVersion.dataset_id == dataset.id)).all()
    for record in versions:
        db.delete(record)
    db.delete(dataset)
    db.commit()
    if root.exists():
        shutil.rmtree(root)


def _dataset_for(
    db: Session,
    dataset_id: str | None,
    name: str,
    description: str,
    kind: str = "image",
    text_kind: str = "",
) -> Dataset:
    if dataset_id:
        dataset = db.get(Dataset, dataset_id)
        if dataset is None:
            raise ImportFailure(["数据集不存在"])
        if dataset.kind != kind:
            raise ImportFailure(["不能把不同模态追加到同一个数据集"])
        if text_kind and dataset.text_kind and dataset.text_kind != text_kind:
            raise ImportFailure(["不能把不同文本类型追加到同一个数据集"])
        if name.strip():
            dataset.name = name.strip()
        if description.strip():
            dataset.description = description.strip()
        return dataset
    if not name.strip():
        raise ImportFailure(["请填写数据集名称"])
    dataset = Dataset(
        id=new_id(),
        name=name.strip(),
        description=description.strip(),
        kind=kind,
        text_kind=text_kind,
        workspace_id=_default_workspace_id(db),
        created_at=now_iso(),
    )
    db.add(dataset)
    db.flush()
    return dataset


def _default_workspace_id(db: Session) -> str:
    from app.models import Workspace

    workspace = db.scalars(select(Workspace).order_by(Workspace.created_at)).first()
    if workspace is None:
        raise ImportFailure(["工作区尚未初始化，请先完成登录初始化"])
    return workspace.id


def _next_version(db: Session, dataset_id: str) -> int:
    current = db.scalar(select(func.max(DatasetVersion.version)).where(DatasetVersion.dataset_id == dataset_id))
    return int(current or 0) + 1


def _load_coco(folder: Path) -> tuple[Path, dict[str, Any]]:
    candidates = sorted(path for path in folder.rglob("*.json") if path.is_file())
    parsed: list[tuple[Path, dict[str, Any]]] = []
    first_errors: list[str] | None = None
    for path in candidates:
        try:
            doc = json.loads(path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError:
            continue
        if not isinstance(doc, dict):
            continue
        if not all(key in doc for key in ("images", "annotations", "categories")):
            continue
        errors = validate_coco(doc)
        if errors and first_errors is None:
            first_errors = errors
            continue
        if not errors:
            parsed.append((path, doc))
    if not parsed:
        if first_errors:
            raise ImportFailure(first_errors)
        raise ImportFailure(["目录中没有包含 images、annotations、categories 的 COCO JSON"])
    parsed.sort(key=lambda item: len(item[1].get("annotations", [])), reverse=True)
    return parsed[0]


def _resolve_images(folder: Path, doc: dict[str, Any]) -> tuple[list[tuple[dict[str, Any], Path]], list[str]]:
    resolved: list[tuple[dict[str, Any], Path]] = []
    missing: list[str] = []
    for image in doc["images"]:
        found = _find_image(folder, str(image["file_name"]))
        if found is None:
            missing.append(str(image["file_name"]))
        else:
            resolved.append((image, found))
    return resolved, missing


def _find_image(folder: Path, file_name: str) -> Path | None:
    direct = _safe_member(folder, file_name)
    if direct.is_file():
        return direct
    name = Path(file_name).name
    matches = [path for path in folder.rglob(name) if path.is_file()]
    return matches[0] if matches else None


def _store_image(image_root: Path, source: Path, image_id: str, used: set[str]) -> str:
    stem = source.name
    candidate = stem
    if candidate in used:
        candidate = f"{image_id}_{stem}"
    used.add(candidate)
    shutil.copyfile(source, image_root / candidate)
    return candidate


def media_index(record: DatasetVersion, names: list[str]) -> dict[str, Path]:
    root = version_dir(record)
    found: dict[str, Path] = {}
    for name in names:
        path = (root / name).resolve()
        root_resolved = root.resolve()
        if path != root_resolved and root_resolved not in path.parents:
            continue
        if path.is_file():
            found[Path(name).name] = path
    return found


def save_coco_version(
    db: Session,
    dataset: Dataset,
    doc: dict[str, Any],
    note: str,
    image_sources: dict[str, Path],
) -> DatasetVersion:
    assert_coco(doc)
    version_no = _next_version(db, dataset.id)
    rel = Path("datasets") / dataset.id / f"v{version_no}"
    dest = settings.data_dir / rel
    if dest.exists():
        shutil.rmtree(dest)
    image_root = dest / "images"
    image_root.mkdir(parents=True, exist_ok=True)
    used: set[str] = set()
    for image in doc["images"]:
        base = Path(str(image["file_name"])).name
        source = image_sources.get(base)
        if source is None or not source.is_file():
            raise ImportFailure([f"冻结时找不到图片 {base}"])
        stored = _store_image(image_root, source, str(image["id"]), used)
        image["file_name"] = f"images/{stored}"
    (dest / "annotations.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    record = DatasetVersion(
        dataset_id=dataset.id,
        version=version_no,
        note=note,
        image_count=len(doc["images"]),
        annotation_count=len(doc["annotations"]),
        category_count=len(doc["categories"]),
        storage_path=rel.as_posix(),
        summary_json=json.dumps(
            {"images": len(doc["images"]), "annotations": len(doc["annotations"])},
            ensure_ascii=False,
        ),
        created_at=now_iso(),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def save_document_version(
    db: Session,
    dataset: Dataset,
    relative_files: dict[str, Path],
    document: dict[str, Any],
    note: str,
    *,
    primary_count: int,
    annotation_count: int,
    category_count: int,
    summary: dict[str, Any],
) -> DatasetVersion:
    version_no = _next_version(db, dataset.id)
    rel = Path("datasets") / dataset.id / f"v{version_no}"
    dest = settings.data_dir / rel
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for relative, source in relative_files.items():
        target = _safe_member(dest, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    (dest / "annotations.json").write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
    record = DatasetVersion(
        dataset_id=dataset.id,
        version=version_no,
        note=note,
        image_count=primary_count,
        annotation_count=annotation_count,
        category_count=category_count,
        storage_path=rel.as_posix(),
        summary_json=json.dumps(summary, ensure_ascii=False),
        created_at=now_iso(),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def _safe_member(root: Path, relative: str) -> Path:
    cleaned = relative.replace("\\", "/").lstrip("/")
    parts = []
    for part in Path(cleaned).parts:
        if part in {"", ".", ".."} or part.endswith(":"):
            continue
        parts.append(part)
    target = root.joinpath(*parts).resolve()
    root_resolved = root.resolve()
    if target != root_resolved and root_resolved not in target.parents:
        raise ImportFailure(["压缩包包含越界路径"])
    return target
