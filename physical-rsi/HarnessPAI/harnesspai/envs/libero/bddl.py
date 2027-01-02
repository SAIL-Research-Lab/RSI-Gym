"""Sim-free LIBERO task metadata: task order, BDDL path, language, expert demo.

Mirrors ``libero.benchmark`` (task order 0 = the task-map order; language from the
BDDL filename) without importing ``libero``, so the control process can resolve a
task without the simulator. Suite files come from HarnessPAI's own
``data/libero/bddl_files`` (which include the LIBERO-PRO ``*_swap`` / ``*_task``
suites); the task map is read from the pinned LIBERO-PRO checkout.
"""

from __future__ import annotations

import ast
import re
from functools import lru_cache
from pathlib import Path

from harnesspai import config

_TASK_MAP = (config.CAPX_ROOT / "capx/third_party/LIBERO-PRO/libero/libero/benchmark"
             / "libero_suite_task_map.py")


@lru_cache(maxsize=1)
def _task_map() -> dict[str, list[str]]:
    """``libero_task_map`` parsed as a literal (the file is pure data)."""
    tree = ast.parse(_TASK_MAP.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "libero_task_map" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"libero_task_map not found in {_TASK_MAP}")


def task_names(suite: str) -> list[str]:
    """Task (BDDL stem) names of ``suite`` in benchmark order.

    Suites missing from the task map (LIBERO-PRO perturbation suites) share the
    base suite's order, which is how their BDDL files are named."""
    tmap = _task_map()
    if suite in tmap:
        return list(tmap[suite])
    from harnesspai.layout import base_suite
    base = base_suite(suite)
    if base in tmap:
        return list(tmap[base])
    raise KeyError(f"unknown LIBERO suite {suite!r}")


def language_from_filename(name: str) -> str:
    """Same rule as ``libero.benchmark.grab_language_from_filename``."""
    if name[0].isupper():  # LIBERO-100
        start = name.find("SCENE") + (8 if "SCENE10" in name else 7)
        language = " ".join(name[start:].split("_"))
    else:
        language = " ".join(name.split("_"))
    return language.split(".bddl")[0]


def bddl_path(suite: str, task_id: int) -> Path:
    return config.LIBERO_DATA_DIR / "bddl_files" / suite / f"{task_names(suite)[task_id]}.bddl"


def bddl_language(path: str | Path) -> str:
    """The ``(:language ...)`` field of a BDDL file (authoritative for perturbed suites)."""
    text = Path(path).read_text(encoding="utf-8")
    m = re.search(r"\(:language\s*(?:\"([^\"]*)\"|([^)]*?))\s*\)", text,
                  flags=re.IGNORECASE | re.DOTALL)
    if m is None:
        raise ValueError(f"BDDL has no :language field: {path}")
    return (m.group(1) or m.group(2) or "").strip()


def task_language(suite: str, task_id: int) -> str:
    return language_from_filename(task_names(suite)[task_id] + ".bddl")


def demo_hdf5(suite: str, task_id: int) -> Path:
    """Expert demo ``<suite>/<task>_demo.hdf5`` under the LIBERO datasets dir."""
    return config.LIBERO_DATASETS / suite / f"{task_names(suite)[task_id]}_demo.hdf5"
