"""Resolve external service addresses and construct caller-selected clients."""
from collections.abc import Callable, Mapping
from dataclasses import dataclass
import json
import os
from typing import Any


PROVIDER_ENV = "PHYSICAL_RSI_PROVIDERS"


@dataclass(frozen=True)
class Provider:
    default_url: str | None
    variable: str | None


_providers: dict[str, Provider] = {}


def register_provider(name: str, *, default_url: str | None = None,
                      variable: str | None = None) -> None:
    """Register connection defaults once; client instances belong to each runtime."""
    if name in _providers:
        raise ValueError(f"provider already registered: {name}")
    _providers[name] = Provider(default_url, variable)


def provider_config(*sources: Mapping | None) -> dict[str, dict[str, str]]:
    """Merge runtime, deployment and experiment URLs, retaining no other fields."""
    result = {}
    inherited = json.loads(os.environ.get(PROVIDER_ENV, "{}"))
    for source in (inherited, *sources):
        if source is None:
            continue
        if not isinstance(source, Mapping):
            raise ValueError("provider configuration must be a mapping")
        for name, section in source.items():
            if not isinstance(name, str) or not isinstance(section, Mapping):
                raise ValueError("each provider requires a name and URL mapping")
            url = section.get("url", result.get(name, {}).get("url"))
            if not isinstance(url, str) or not url.strip():
                raise ValueError(f"provider {name!r} requires a nonempty URL")
            result[name] = {"url": url}
    return result


def build_services(clients: Mapping[str, Callable[[str], Any]], config: Mapping | None = None, *,
                   names: tuple[str, ...] | None = None) -> dict[str, Any]:
    """Resolve all requested URLs before constructing any clients."""
    selected = tuple(clients) if names is None else names
    settings = provider_config(config)
    urls = {}
    for name in selected:
        provider = _providers[name]
        url = settings.get(name, {}).get("url")
        if url is None and provider.variable:
            url = os.environ.get(provider.variable)
        url = url or provider.default_url
        if not url:
            raise ValueError(f"provider {name!r} requires a configured URL")
        urls[name] = url
    return {name: clients[name](urls[name]) for name in selected}


register_provider("sam3", default_url="http://127.0.0.1:8114", variable="CAP_HARNESS_SAM3_URL")
register_provider("graspnet", default_url="http://127.0.0.1:8115", variable="CAP_HARNESS_GRASPNET_URL")
register_provider("pyroki", default_url="http://127.0.0.1:8116", variable="CAP_HARNESS_PYROKI_URL")
register_provider("curobo", default_url="http://127.0.0.1:8118", variable="CAP_HARNESS_CUROBO_URL")
register_provider("vla")
