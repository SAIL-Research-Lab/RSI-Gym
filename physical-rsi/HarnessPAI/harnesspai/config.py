"""Single source of truth for paths and configs.

Replaces the hard-coded ``"capx/eva/..."`` strings and ``parents[N] / "harness_process"``
lookups of the old code. Override the repo root with ``HARNESSPAI_HOME`` and the
run-artifact root with ``HARNESSPAI_RUNS_DIR``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PKG_DIR = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("HARNESSPAI_HOME", PKG_DIR.parent)).resolve()

CONFIGS_DIR = ROOT / "configs"
ENVIRONMENTS_DIR = ROOT / "environments"
THIRD_PARTY_DIR = ROOT / "third_party"
CAPX_ROOT = THIRD_PARTY_DIR / "cap-x"
OPENPI_ROOT = THIRD_PARTY_DIR / "openpi"
RUNS_DIR = Path(os.environ.get("HARNESSPAI_RUNS_DIR", ROOT / "runs")).resolve()
LOGS_DIR = ROOT / "logs"
# LIBERO-PRO bddl/init/datasets owned by HarnessPAI (configs/libero/config.yaml points here)
LIBERO_DATA_DIR = ROOT / "data" / "libero"
LIBERO_DATASETS = LIBERO_DATA_DIR / "datasets"

# Libraries. Data lives next to the code that reads it.
MEMORY_DIR = PKG_DIR / "memory"
TASK_MEMORY_DIR = MEMORY_DIR / "task" / "data"
GRAPH_LIBRARY_DIR = MEMORY_DIR / "graph" / "data"
SKILL_LIBRARY_DIR = MEMORY_DIR / "skill" / "data"
CODE_LIBRARY_DIR = PKG_DIR / "code_library"


@lru_cache(maxsize=None)
def load_yaml(name: str) -> dict[str, Any]:
    """Load ``configs/<name>.yaml`` (``name`` may contain a subdir, e.g. ``benchmarks/libero``).

    A sibling ``<name>.yaml.bk`` (gitignored, real values) wins over the published
    placeholder version.
    """
    path = CONFIGS_DIR / f"{name}.yaml"
    if path.with_name(path.name + ".bk").exists():
        path = path.with_name(path.name + ".bk")
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@dataclass(frozen=True)
class EnvSpec:
    key: str
    name: str
    spec: str | None
    checks: tuple[str, ...]
    mamba_root: Path

    @property
    def prefix(self) -> Path:
        return self.mamba_root / "envs" / self.name

    @property
    def python(self) -> Path:
        return self.prefix / "bin" / "python"


def env_spec(key: str) -> EnvSpec:
    cfg = load_yaml("envs")
    entry = cfg["envs"][key]
    return EnvSpec(
        key=key,
        name=entry["name"],
        spec=entry.get("spec"),
        checks=tuple(entry.get("checks", ())),
        mamba_root=Path(cfg["mamba_root"]),
    )


def env_keys() -> list[str]:
    return list(load_yaml("envs")["envs"])


def benchmark(name: str) -> dict[str, Any]:
    return load_yaml(f"benchmarks/{name.lower()}")


def benchmark_names() -> list[str]:
    return sorted(p.stem for p in (CONFIGS_DIR / "benchmarks").glob("*.yaml"))


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


@lru_cache(maxsize=None)
def local() -> dict[str, Any]:
    """Machine-local overrides from ``configs/local.yaml`` (gitignored; holds keys)."""
    path = CONFIGS_DIR / "local.yaml"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def models() -> dict[str, Any]:
    """Model roles from ``configs/models.yaml`` (``coder`` = Codex, ``vlm`` = Gemini),
    with ``configs/local.yaml``'s ``models:`` section merged over it."""
    return _deep_merge(load_yaml("models"), local().get("models") or {})
