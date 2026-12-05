from __future__ import annotations

from app.training.base import TrainingAdapter
from app.training.external_stub import ExternalStubAdapter
from app.training.pytorch_adapter import PyTorchAdapter

_ADAPTERS: list[TrainingAdapter] = [PyTorchAdapter(), ExternalStubAdapter()]


def list_adapters() -> list[TrainingAdapter]:
    return list(_ADAPTERS)


def get_adapter(adapter_id: str) -> TrainingAdapter:
    for adapter in _ADAPTERS:
        if adapter.id == adapter_id:
            return adapter
    raise KeyError(adapter_id)


def adapter_payload(adapter: TrainingAdapter) -> dict[str, object]:
    return {
        "id": adapter.id,
        "name": adapter.display_name,
        "description": adapter.description,
        "supported_tasks": adapter.supported_tasks,
        "implemented": adapter.implemented,
    }
