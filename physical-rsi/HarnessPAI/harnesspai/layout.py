"""Run-artifact layout: ``runs/<bench>/<base_suite>/<stage>/``.

Replaces the old ``harness_process/LIBERO/<SUITE>/<N_STAGE>`` tree and its quirks
(``2_PRECEPTION`` typo, ``1_ VLA_ Evaluation`` with spaces, ``LIBERO_OBJ`` vs
``LIBERO_OBJECT``). Every stage writes and reads through :func:`stage_dir`.

Perturbation suites (``libero_object_swap`` / ``libero_object_task``) share their base
suite's directory; stages keep per-variant subdirs themselves.
"""

from __future__ import annotations

from pathlib import Path

from harnesspai import config

# stage key -> directory name (numbered in pipeline order)
STAGES: dict[str, str] = {
    "expert": "0_expert",              # graph-guided expert-demo understanding (optional step 1)
    "capability": "1_capability",      # VLA/WAM capability assessment (optional step 2)
    "perception": "2_perception",      # perception-module initialization (optional step 3)
    "scene_label": "2_perception/scene_label",
    "evolution": "3_evolution",        # main closed-loop evolution
    "eval": "4_eval",                  # batch evaluation of a promoted code package
}

_PERTURBATIONS = ("_swap", "_task")


def base_suite(suite: str) -> str:
    """``libero_object_swap`` -> ``libero_object``."""
    for suffix in _PERTURBATIONS:
        if suite.endswith(suffix):
            return suite[: -len(suffix)]
    return suite


def variant(suite: str) -> str:
    """``base`` / ``swap`` / ``task``."""
    for suffix in _PERTURBATIONS:
        if suite.endswith(suffix):
            return suffix[1:]
    return "base"


def bench_of(suite: str) -> str:
    """Lower-case benchmark key (the dir name under ``runs/`` and every library)."""
    if suite.startswith("libero"):
        return "libero"
    if suite.startswith("robocasa"):
        return "robocasa"
    return "robosuite"


def suite_dir(suite: str, bench: str | None = None) -> Path:
    return config.RUNS_DIR / (bench or bench_of(suite)).lower() / base_suite(suite)


def stage_dir(suite: str, stage: str, bench: str | None = None) -> Path:
    """``runs/<bench>/<base_suite>/<stage>``; ``stage`` is a key of :data:`STAGES`."""
    return suite_dir(suite, bench) / STAGES[stage]
