"""Assemble Episode tools from the executor and benchmark registrations."""
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from importlib import import_module
from typing import Any

from services.robot_server.backends import BENCHMARKS


def _factory(reference: str | Callable) -> Callable[..., Any]:
    if callable(reference):
        return reference
    module, attribute = reference.split(":", 1)
    return getattr(import_module(module), attribute)


def benchmark_config(benchmark: str, executor: str, **context: Any) -> dict[str, Any]:
    """Resolve optional benchmark overrides for the executor's tools."""
    try:
        binding = BENCHMARKS[benchmark].bindings.get(executor)
    except KeyError as exc:
        raise ValueError(f"unknown benchmark: {benchmark}") from exc
    if binding is None or binding.configure is None:
        return {}
    return _factory(binding.configure)(**context)


@contextmanager
def build_tools(executor: str, *, benchmark: str, **context: Any) -> Iterator[Any]:
    """Register the current Episode's tools and release their source on exit."""
    from services.robot_server.executors import EXECUTORS

    factory = EXECUTORS[executor].tool_factory
    settings = benchmark_config(benchmark, executor, **context)
    with ExitStack() as resources:
        source, create_registry = _factory(factory)(**context, **settings)
        if close := getattr(source, "close", None):
            resources.callback(close)
        registry = create_registry()
        source.register_tools(registry)
        yield registry
