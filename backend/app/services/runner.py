from __future__ import annotations

import json
import shutil
import traceback
from pathlib import Path

import onnx

from app.config import settings
from app.coco.project import project_task
from app.pages.schema import project_page
from app.database import SessionLocal, claim_queued
from app.gates import apply_gate
from app.models import Artifact, ConvertJob, Dataset, DatasetVersion, TrainJob, new_id, now_iso
from app.plugins.base import ConvertContext
from app.plugins.registry import get_plugin
from app.services.storage import get_version, read_coco, version_dir
from app.training.base import Cancelled, TrainContext
from app.training.registry import get_adapter


class JobLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, message: str) -> None:
        line = f"[{now_iso()}] {message}\n"
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line)


def run_pending_once() -> bool:
    did = False
    train_id = claim_queued("train_jobs")
    if train_id:
        execute_train(train_id)
        did = True
    convert_id = claim_queued("convert_jobs")
    if convert_id:
        execute_convert(convert_id)
        did = True
    return did


def execute_train(job_id: str) -> None:
    assert SessionLocal is not None
    db = SessionLocal()
    log: JobLog | None = None
    try:
        job = db.get(TrainJob, job_id)
        if job is None or job.status == "cancelled":
            return
        record = get_version(db, job.dataset_id, job.version)
        if record is None:
            raise RuntimeError("数据集版本不存在")
        log_path = settings.data_dir / "jobs" / job_id / "train.log"
        log = JobLog(log_path)
        job.log_path = log_path.relative_to(settings.data_dir).as_posix()
        db.commit()
        log(f"开始训练，任务 {job.task}，框架 {job.framework}")
        dataset = db.get(Dataset, job.dataset_id)
        kind = dataset.kind if dataset else "image"
        work_dir = settings.data_dir / "jobs" / job_id
        if kind == "page":
            document = json.loads((version_dir(record) / "annotations.json").read_text(encoding="utf-8"))
            projected = project_page(document, job.task)
            summary = projected["summary"]
            log(
                "页面投影完成："
                f"保留 {summary['annotations_out']} 条，丢弃 {summary['dropped']}"
            )
            train_coco = projected["coco"]
            document = train_coco
            projection_path = work_dir / "projection.json"
            projection_path.parent.mkdir(parents=True, exist_ok=True)
            projection_path.write_text(json.dumps(train_coco, ensure_ascii=False, indent=2), encoding="utf-8")
        elif kind == "image":
            coco = read_coco(record)
            projected = project_task(coco, job.task)
            summary = projected["summary"]
            log(
                "投影完成："
                f"保留 {summary['annotations_out']} 条，派生框 {summary['derived_bbox']}，丢弃 {summary['dropped']}"
            )
            document = None
            train_coco = projected["coco"]
            projection_path = work_dir / "projection.json"
            projection_path.parent.mkdir(parents=True, exist_ok=True)
            projection_path.write_text(json.dumps(train_coco, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            document = json.loads((version_dir(record) / "annotations.json").read_text(encoding="utf-8"))
            train_coco = {}
            if kind == "video":
                log(
                    f"视频 {len(document.get('videos') or [])} 个，"
                    f"跟踪 {len(document.get('tracks') or [])} 条，片段 {len(document.get('segments') or [])} 个。"
                )
            else:
                log(f"文档 {len(document.get('documents') or [])} 篇。")
        try:
            adapter = get_adapter(job.framework)
        except KeyError as exc:
            raise RuntimeError("未知训练框架") from exc
        if job.task not in adapter.supported_tasks:
            raise RuntimeError(f"{adapter.display_name} 不支持任务 {job.task}")
        config = json.loads(job.config_json or "{}")

        def should_cancel() -> bool:
            assert SessionLocal is not None
            with SessionLocal() as probe:
                current = probe.get(TrainJob, job_id)
                return current is None or current.status == "cancelled"

        def report(metrics: dict) -> None:
            assert SessionLocal is not None
            with SessionLocal() as probe:
                current = probe.get(TrainJob, job_id)
                if current is None:
                    return
                history = json.loads(current.metrics_json or "[]")
                history.append(metrics)
                current.metrics_json = json.dumps(history, ensure_ascii=False)
                probe.commit()

        ctx = TrainContext(
            job_id=job.id,
            task=job.task,
            images_dir=version_dir(record),
            coco=train_coco,
            config=config,
            work_dir=work_dir,
            log=log,
            report_metrics=report,
            should_cancel=should_cancel,
            kind=kind,
            document=document,
        )
        try:
            result = adapter.train(ctx)
        except Cancelled:
            log("任务已取消")
            return
        model = onnx.load(str(result.onnx_path))
        onnx.checker.check_model(model)
        artifact = _store_artifact(db, job, record, result.onnx_path, result.meta, result.metrics)
        db.expire_all()
        job = db.get(TrainJob, job_id)
        assert job is not None
        if job.status == "cancelled":
            log("导出完成前任务被取消，不登记为成功")
            return
        gate_result = apply_gate(job)
        job.status = "succeeded"
        job.artifact_id = artifact.id
        job.finished_at = now_iso()
        job.error = ""
        db.commit()
        outcome = "通过" if gate_result["passed"] else "未通过"
        log(f"ONNX 已通过检查，产物 {artifact.id}。评估门禁{outcome}，尚未发布。")
    except Exception as exc:  # noqa: BLE001 - 任务失败需要落库
        db.rollback()
        if log:
            log(f"失败：{exc}")
            log(traceback.format_exc())
        job = db.get(TrainJob, job_id)
        if job is not None and job.status != "cancelled":
            job.status = "failed"
            job.error = str(exc)
            job.finished_at = now_iso()
            db.commit()
    finally:
        db.close()


def execute_convert(job_id: str) -> None:
    assert SessionLocal is not None
    db = SessionLocal()
    log: JobLog | None = None
    try:
        job = db.get(ConvertJob, job_id)
        if job is None or job.status == "cancelled":
            return
        artifact = db.get(Artifact, job.artifact_id)
        if artifact is None:
            raise RuntimeError("模型产物不存在")
        record = get_version(db, artifact.dataset_id, artifact.version)
        log_path = settings.data_dir / "packages" / job_id / "convert.log"
        log = JobLog(log_path)
        job.log_path = log_path.relative_to(settings.data_dir).as_posix()
        db.commit()
        try:
            plugin = get_plugin(job.plugin_id)
        except KeyError as exc:
            raise RuntimeError("未知转换插件") from exc
        log(f"插件 {plugin.display_name}")
        onnx_path = settings.data_dir / artifact.storage_path
        meta_path = onnx_path.parent / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        work_dir = log_path.parent
        ctx = ConvertContext(
            job_id=job.id,
            onnx_path=onnx_path,
            meta=meta,
            calibration_dir=version_dir(record) if record else None,
            config=json.loads(job.config_json or "{}"),
            work_dir=work_dir,
            log=log,
        )
        result = plugin.convert(ctx)
        stored = settings.data_dir / "packages" / job_id / "package.zip"
        if result.package_path.resolve() != stored.resolve():
            shutil.copyfile(result.package_path, stored)
        db.expire_all()
        job = db.get(ConvertJob, job_id)
        assert job is not None
        if job.status == "cancelled":
            log("完成前任务被取消")
            return
        job.status = "succeeded"
        job.package_path = stored.relative_to(settings.data_dir).as_posix()
        job.finished_at = now_iso()
        job.error = ""
        db.commit()
        log("转换包已生成")
    except Exception as exc:  # noqa: BLE001
        db.rollback()
        if log:
            log(f"失败：{exc}")
            log(traceback.format_exc())
        job = db.get(ConvertJob, job_id)
        if job is not None and job.status != "cancelled":
            job.status = "failed"
            job.error = str(exc)
            job.finished_at = now_iso()
            db.commit()
    finally:
        db.close()


def _store_artifact(db, job: TrainJob, record: DatasetVersion, onnx_path: Path, meta: dict, metrics: dict) -> Artifact:
    artifact_id = new_id()
    rel_dir = Path("artifacts") / artifact_id
    dest_dir = settings.data_dir / rel_dir
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / "model.onnx"
    shutil.copyfile(onnx_path, target)
    payload = {**meta, "metrics": metrics, "dataset_id": job.dataset_id, "version": job.version}
    (dest_dir / "meta.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    artifact = Artifact(
        id=artifact_id,
        job_id=job.id,
        dataset_id=job.dataset_id,
        version=record.version,
        task=job.task,
        framework=job.framework,
        file_name="model.onnx",
        storage_path=(rel_dir / "model.onnx").as_posix(),
        size_bytes=target.stat().st_size,
        meta_json=json.dumps(payload, ensure_ascii=False),
        created_at=now_iso(),
    )
    db.add(artifact)
    db.commit()
    return artifact


def read_log_tail(relative: str, limit: int = 20000) -> str:
    if not relative:
        return ""
    path = settings.data_dir / relative
    if not path.is_file():
        return ""
    data = path.read_text(encoding="utf-8", errors="replace")
    if len(data) <= limit:
        return data
    return data[-limit:]
