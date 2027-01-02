"""Graph library (L1): one workflow graph per task.

Data layout: ``data/<bench>/<suite>/task<N>.json``, all lower case, e.g.
``data/libero/libero_goal/task0.json`` or ``data/robosuite/lift/task0.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from harnesspai import config, layout


def graph_dir(suite: str) -> Path:
    """``data/<bench>/<base_suite>``; perturbation suites share the base suite's graphs."""
    return config.GRAPH_LIBRARY_DIR / layout.bench_of(suite) / layout.base_suite(suite).lower()


def graph_path(suite: str, task_id: int) -> Path:
    return graph_dir(suite) / f"task{task_id}.json"


def load(suite: str, task_id: int) -> dict[str, Any]:
    p = graph_path(suite, task_id)
    if not p.is_file():
        raise FileNotFoundError(f"graph not found: {p} (build it first)")
    return json.loads(p.read_text(encoding="utf-8"))
