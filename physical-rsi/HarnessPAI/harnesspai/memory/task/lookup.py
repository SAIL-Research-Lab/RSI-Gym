"""Task Memory: the instructions already evolved, and where their code lives.

A new task searches here first: on a hit the stored program in the code library is
run as-is; on a miss the task enters closed-loop evolution. Data:
``memory/task/data/<bench>/<suite>/task_prompts.json`` (instruction per task id).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from harnesspai import config, layout


@lru_cache(maxsize=None)
def _prompts(bench: str, suite: str) -> dict:
    name = "spatial_task_prompts.json" if suite == "libero_spatial" else "task_prompts.json"
    p = config.TASK_MEMORY_DIR / bench.lower() / suite / name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def instruction(suite: str, task_id: int, *, perturbation: str = "original") -> str | None:
    """Instruction for a task. ``perturbation``: ``original`` / ``task_perturbed``."""
    entries = _prompts(layout.bench_of(suite), layout.base_suite(suite))
    if isinstance(entries, list):
        entry = entries[task_id] if 0 <= task_id < len(entries) else None
    else:
        entry = entries.get(str(task_id)) or entries.get(f"task{task_id}")
    if isinstance(entry, str):
        return entry
    if isinstance(entry, dict):
        return entry.get(perturbation) or entry.get("original")
    return None


@dataclass(frozen=True)
class CodeEntry:
    suite: str
    task_pkg: str
    module: str
    path: Path


def code_entry(suite: str, task_pkg: str, *, bench: str | None = None) -> CodeEntry | None:
    """The promoted program for a task (None on a Task Memory miss).

    Hit = the task package exists in the code library with an ``__init__.py``."""
    from harnesspai.code_library import package_dir, task_module
    from harnesspai.memory.skill.graph_skill import _code_suite_dirname

    b = bench or layout.bench_of(suite)
    path = package_dir(b, _code_suite_dirname(suite), task_pkg)
    if not (path / "__init__.py").is_file():
        return None
    return CodeEntry(suite=suite, task_pkg=task_pkg,
                     module=task_module(b, _code_suite_dirname(suite), task_pkg),
                     path=path)
