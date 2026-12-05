from __future__ import annotations

from app.tasks.catalog import task_ids
from app.training.base import TrainContext, TrainResult


class ExternalStubAdapter:
    """与 PyTorch 适配器相同的接口，不产出伪造的训练结果。"""

    id = "external"
    display_name = "外部框架（占位）"
    description = "用来对照的适配器骨架。它会检查任务并明确失败，不会写入假的 ONNX。"
    supported_tasks = task_ids()
    implemented = False

    def train(self, ctx: TrainContext) -> TrainResult:
        ctx.log("外部框架适配器没有接入具体训练入口。")
        ctx.log("实现方式：继承同一 TrainContext / TrainResult 约定，在 work_dir 写出可通过检查的 model.onnx。")
        ctx.log(f"本次请求的任务是 {ctx.task}，配置键为 {', '.join(sorted(ctx.config)) or '（空）'}。")
        raise NotImplementedError("外部框架适配器是占位实现。请在 train() 中接入实际训练入口并导出 ONNX。")
