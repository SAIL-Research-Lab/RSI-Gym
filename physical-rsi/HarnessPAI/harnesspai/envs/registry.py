"""Benchmark profiles (configs/benchmarks/*.yaml) -> how to launch a rollout.

The control process (``core`` env) never imports a simulator. A rollout runs as a
subprocess with the benchmark env's python and the profile's ``runtime.vars``;
activation hooks are not relied on, so the vars are injected explicitly.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

from harnesspai import config
from harnesspai.layout import bench_of


@dataclass(frozen=True)
class Runtime:
    bench: str
    python: str
    vars: dict[str, str] = field(default_factory=dict)
    services: tuple[str, ...] = ()


def _fmt(value: str) -> str:
    return str(value).format(root=config.ROOT)


def runtime(bench: str | None = None, *, suite: str | None = None) -> Runtime:
    """Resolve the rollout python + env vars for ``bench`` (or the suite's bench).

    Falls back to the current interpreter when the bench env is not built yet, so
    dry runs and unit tests work in the ``core`` env.
    """
    name = (bench or (bench_of(suite) if suite else "libero")).lower()
    profile = config.benchmark(name)
    spec = config.env_spec(profile["runtime"]["env"])
    python = str(spec.python) if spec.python.exists() else sys.executable
    return Runtime(
        bench=profile["name"],
        python=python,
        vars={k: _fmt(v) for k, v in (profile["runtime"].get("vars") or {}).items()},
        services=tuple(profile.get("services") or ()),
    )
