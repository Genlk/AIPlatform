from __future__ import annotations

import importlib
import os

from app.plugins.amlogic_acuity import AmlogicAcuityPlugin
from app.plugins.amlogic_amlnn import AmlogicAmlnnPlugin
from app.plugins.base import SocPlugin
from app.plugins.dynamic_int8 import DynamicInt8Plugin
from app.plugins.fp16 import Fp16Plugin
from app.plugins.generic_ort import GenericOrtPlugin
from app.plugins.horizon_mapper import HorizonMapperPlugin
from app.plugins.nvidia_jetson import NvidiaJetsonPlugin
from app.plugins.rockchip_rknn1 import RockchipRknn1Plugin
from app.plugins.rockchip_rknn2 import RockchipRknn2Plugin
from app.plugins.static_int8 import StaticInt8Plugin

# 前面四项是不依赖厂商工具链的通用路径。后面是厂商插件：目录里始终可见，
# 本机没有官方工具链时 convert 会失败，仓库里不放置 SDK 或专有安装包。
_BUILTIN: list[SocPlugin] = [
    GenericOrtPlugin(),
    DynamicInt8Plugin(),
    Fp16Plugin(),
    StaticInt8Plugin(),
    RockchipRknn2Plugin(),
    RockchipRknn1Plugin(),
    AmlogicAmlnnPlugin(),
    AmlogicAcuityPlugin(),
    NvidiaJetsonPlugin(),
    HorizonMapperPlugin(),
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
        "vendor": getattr(plugin, "vendor", ""),
        "docs_url": getattr(plugin, "docs_url", ""),
        "install_hint": getattr(plugin, "install_hint", ""),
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
