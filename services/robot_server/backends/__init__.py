"""Native benchmarks; loading tool bindings does not load simulator packages."""
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import import_module


@dataclass(frozen=True)
class BenchmarkBinding:
    configure: str | Callable | None = None
    control_mode: str = "joint_position"


@dataclass(frozen=True)
class BenchmarkRegistration:
    wrapper: str
    bindings: Mapping[str, BenchmarkBinding]


BENCHMARKS: dict[str, BenchmarkRegistration] = {}


def register_benchmark(name: str, wrapper: str, *, bindings: Mapping[str, BenchmarkBinding]) -> None:
    """Register the native wrapper and its execution-tool bindings together."""
    if name in BENCHMARKS:
        raise ValueError(f"benchmark already registered: {name}")
    BENCHMARKS[name] = BenchmarkRegistration(wrapper, dict(bindings))


register_benchmark("libero-pro", "libero:LiberoProWrapper", bindings={
    "cap": BenchmarkBinding(configure="services.robot_server.backends.libero.tools:cap"),
})
register_benchmark("robodojo", "robodojo:RoboDojoWrapper", bindings={
    "cap": BenchmarkBinding(configure="services.robot_server.backends.robodojo.tools:cap"),
    "asp": BenchmarkBinding(configure="services.robot_server.backends.robodojo.tools:asp"),
})
register_benchmark("robosuite", "robosuite:RobosuiteWrapper", bindings={
    "cap": BenchmarkBinding(configure="services.robot_server.backends.robosuite.tools:cap"),
})

__all__ = ["BenchmarkWrapper", "LiberoProWrapper", "RoboDojoWrapper", "RobosuiteWrapper", "build_wrapper"]


def __getattr__(name):
    if name == "BenchmarkWrapper":
        return import_module(".base", __name__).BenchmarkWrapper
    for registration in BENCHMARKS.values():
        module, attribute = registration.wrapper.split(":", 1)
        if name == attribute:
            return getattr(import_module("." + module, __name__), attribute)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def build_wrapper(config):
    """Apply the selected benchmark's runtime settings without changing the service environment."""
    name = config.get("backend")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("benchmark must be a nonempty name")
    if name not in BENCHMARKS:
        raise ValueError(f"unknown benchmark: {name}")
    module, attribute = BENCHMARKS[name].wrapper.split(":", 1)
    wrapper = getattr(import_module("." + module, __name__), attribute)
    runtime = config.get("benchmarks", {}).get(name, {})
    variables = {**(config.get("variables") or {}), **(runtime.get("variables") or {})}
    return wrapper(benchmark=name, python_executable=runtime.get("python") or config.get("python"),
                   variables=variables, gpu=runtime.get("gpu"),
                   execution_backend=runtime.get("execution", {}).get("backend"))
