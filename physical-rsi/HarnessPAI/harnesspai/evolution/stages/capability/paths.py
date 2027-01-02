"""On-disk layout helpers for VLA-evaluation rollout artifacts.

One self-contained tree per (suite, variant)::

    <delivery>/base_test/task<N>/results.jsonl
    <delivery>/base_test/task<N>/ep<M>/run.log + success.mp4|failure.mp4
    <delivery>/<pert>_test/task<N>/results.jsonl
    <delivery>/<pert>_test/task<N>/ep<M>/run.log + success.mp4|failure.mp4

``base_test`` is the unperturbed base suite (formerly ``rollout_logs``);
``swap_test`` / ``task_test`` are the LIBERO-PRO perturbation suites. All three
share the same ``task<N>/ep<M>`` layout — no ``rollout_logs`` intermediate level.

``<delivery>`` = ``runs/<bench>/<suite>/1_capability`` (:func:`harnesspai.layout.stage_dir`).

These helpers are the single source of truth for the layout — writers
(:mod:`harness`, :mod:`eval_rollout`, :mod:`aggregate`, :mod:`perturb`) and
readers (perceive / scene_label / annotate_video / evolution) all go through
them so the tree can never drift between producer and consumer.
"""

from __future__ import annotations

from pathlib import Path

BASE_TEST = "base_test"


def variant_dir(delivery_dir: str | Path, variant: str = "base") -> Path:
    """Top-level results dir for a variant.

    ``variant`` is ``"base"`` (→ ``<delivery>/base_test``) or a perturbation
    suffix such as ``"swap"`` / ``"task"`` (→ ``<delivery>/<variant>_test``).
    """
    name = BASE_TEST if variant in ("base", "") else f"{variant}_test"
    return Path(delivery_dir) / name


def task_dir(results_dir: str | Path, task_id: int) -> Path:
    """Per-task folder ``<results>/task<N>`` holding ``results.jsonl`` + ``ep<M>/``."""
    return Path(results_dir) / f"task{task_id}"


def results_jsonl(results_dir: str | Path, task_id: int) -> Path:
    """Per-task JSONL of episode records: ``<results>/task<N>/results.jsonl``."""
    return task_dir(results_dir, task_id) / "results.jsonl"


def episode_dir(results_dir: str | Path, task_id: int, episode: int) -> Path:
    """Per-episode folder ``<results>/task<N>/ep<M>`` (run.log + outcome mp4)."""
    return task_dir(results_dir, task_id) / f"ep{episode}"
