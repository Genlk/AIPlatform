from __future__ import annotations

from app.plugins.base import SocPlugin
from app.plugins.dynamic_int8 import DynamicInt8Plugin
from app.plugins.generic_ort import GenericOrtPlugin

_PLUGINS: list[SocPlugin] = [GenericOrtPlugin(), DynamicInt8Plugin()]


def list_plugins() -> list[SocPlugin]:
    return list(_PLUGINS)


def get_plugin(plugin_id: str) -> SocPlugin:
    for plugin in _PLUGINS:
        if plugin.id == plugin_id:
            return plugin
    raise KeyError(plugin_id)


def plugin_payload(plugin: SocPlugin) -> dict[str, object]:
    return {
        "id": plugin.id,
        "name": plugin.display_name,
        "description": plugin.description,
        "soc_family": plugin.soc_family,
        "config_schema": plugin.config_schema,
        "implemented": plugin.implemented,
    }
