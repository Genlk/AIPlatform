from __future__ import annotations

import importlib
import os

from app.plugins.base import SocPlugin
from app.plugins.dynamic_int8 import DynamicInt8Plugin
from app.plugins.fp16 import Fp16Plugin
from app.plugins.generic_ort import GenericOrtPlugin
from app.plugins.static_int8 import StaticInt8Plugin

# 内置的都是通用路径。厂商芯片等业主指定后再加，不要在这里编造。
_BUILTIN: list[SocPlugin] = [
    GenericOrtPlugin(),
    DynamicInt8Plugin(),
    Fp16Plugin(),
    StaticInt8Plugin(),
]


def list_plugins() -> list[SocPlugin]:
    plugins = list(_BUILTIN)
    seen = {plugin.id for plugin in plugins}
    for plugin in _extra_plugins():
        if plugin.id in seen:
            continue
        seen.add(plugin.id)
        plugins.append(plugin)
    return plugins


def get_plugin(plugin_id: str) -> SocPlugin:
    for plugin in list_plugins():
        if plugin.id == plugin_id:
            return plugin
    raise KeyError(plugin_id)


def plugin_payload(plugin: SocPlugin) -> dict[str, object]:
    return {
        "id": plugin.id,
        "name": plugin.display_name,
        "description": plugin.description,
        "soc_family": plugin.soc_family,
        "kind": getattr(plugin, "kind", "generic"),
        "config_schema": plugin.config_schema,
        "implemented": plugin.implemented,
    }


def _extra_plugins() -> list[SocPlugin]:
    """KMLOPS_PLUGINS=模块:类名，逗号分隔。类需要能无参构造，并实现 convert。"""
    raw = os.environ.get("KMLOPS_PLUGINS", "")
    found: list[SocPlugin] = []
    for item in raw.split(","):
        spec = item.strip()
        if not spec:
            continue
        if ":" not in spec:
            raise RuntimeError(f"插件配置格式应为模块:类名，收到 {spec}")
        module_name, class_name = spec.split(":", 1)
        module = importlib.import_module(module_name)
        cls = getattr(module, class_name)
        plugin = cls() if isinstance(cls, type) else cls
        found.append(plugin)
    return found
