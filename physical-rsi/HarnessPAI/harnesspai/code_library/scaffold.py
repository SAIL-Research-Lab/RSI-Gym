"""Deterministic, task-local scaffolding for new evolution packages."""

from __future__ import annotations

import json
from pathlib import Path


def _module_doc(task_pkg: str, filename: str, graph_name: str) -> str:
    stem = Path(filename).stem.replace("_", " ")
    return (
        f'"""Independent {task_pkg} {stem} module generated from {graph_name}."""\n'
    )


def _config_source(task_pkg: str, task_id: int, graph_name: str) -> str:
    return f'''"""Framework-owned identity scaffold for {task_pkg}."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TaskConfig:
    task_id: int
    name: str


TASK_ID = {task_id}
TASK_NAME = "{task_pkg}"
TASK_CONFIGS = {{TASK_ID: TaskConfig(TASK_ID, TASK_NAME)}}
TASK = TASK_CONFIGS[TASK_ID]
_GRAPH_FILES = {{"task": "{graph_name}"}}
_FALLBACK_GRAPH = _GRAPH_FILES["task"]


__all__ = [
    "TaskConfig",
    "TASK_ID",
    "TASK_NAME",
    "TASK_CONFIGS",
    "TASK",
    "_GRAPH_FILES",
    "_FALLBACK_GRAPH",
]
'''


def _task_source(task_pkg: str) -> str:
    return f'''"""Independent runtime entrypoint for {task_pkg}."""

from __future__ import annotations

import argparse
from typing import Sequence

from .config import TASK_ID


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LIBERO {task_pkg}")
    parser.add_argument("--suite", required=True)
    parser.add_argument("--episode-start", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--video-out", default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def run_task(argv: Sequence[str] | None = None) -> int:
    build_parser().parse_args(argv)
    raise RuntimeError(
        f"{task_pkg} task{{TASK_ID}} scaffold is incomplete; implement target files before rollout"
    )


__all__ = ["build_parser", "run_task"]
'''


def scaffold_missing_targets(
    targets: list[str],
    *,
    task_pkg: str,
    task_id: int,
    graph_path: str | Path,
) -> list[str]:
    """Create missing target files without copying or importing another task package."""
    graph_path = Path(graph_path)
    graph_name = graph_path.name
    created: list[str] = []
    graph_task_id = None
    try:
        graph_task_id = json.loads(graph_path.read_text(encoding="utf-8")).get("task_id")
    except (OSError, ValueError):
        pass
    if graph_task_id != task_id:
        raise ValueError(
            f"cannot scaffold {task_pkg}: graph task_id={graph_task_id!r}, "
            f"expected {task_id}"
        )

    for target in targets:
        path = Path(target)
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.name == "__init__.py":
            source = f'"""Independent {task_pkg} package."""\n\nfrom .{task_pkg} import run_task\n\n__all__ = ["run_task"]\n'
        elif path.name == "__main__.py":
            source = f'"""Run {task_pkg} as a module."""\n\nfrom .{task_pkg} import run_task\n\nraise SystemExit(run_task())\n'
        elif path.name == "config.py":
            source = _config_source(task_pkg, task_id, graph_name)
        elif path.name == f"{task_pkg}.py":
            source = _task_source(task_pkg)
        else:
            source = _module_doc(task_pkg, path.name, graph_name)
        path.write_text(source, encoding="utf-8")
        created.append(str(path))
    return created


__all__ = ["scaffold_missing_targets"]
