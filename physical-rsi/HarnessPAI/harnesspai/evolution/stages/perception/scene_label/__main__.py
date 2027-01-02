"""CLI for two-round, action-grounded scene labeling.

Round 1: each task's BASE nouns labeled via its success-rollout video (grasp
grounding). Round 2: each task's task-perturbed nouns labeled using cross-task
references (the perturbed object is another task's base object). One
``labeled.png`` per task.

Examples::

    python -m harnesspai.evolution.stages.perception.scene_label --suite libero_object
    python -m harnesspai.evolution.stages.perception.scene_label --suite libero_goal
    python -m harnesspai.evolution.stages.perception.scene_label --suite libero_10 --task-id 0

Reads rollout mp4s from
``runs/<bench>/<suite>/1_capability/base_test`` and writes
``runs/<bench>/<suite>/2_perception/scene_label/taskN/labeled.png``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from harnesspai.evolution.stages.perception.scene_label.label import label_task, label_suite, _SUITE_DIRS


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m harnesspai.evolution.stages.perception.scene_label",
        description="Two-round action-grounded scene labeling (one labeled.png per task).")
    p.add_argument("--suite", required=True,
                   help="libero suite: libero_10 / libero_object / libero_goal / libero_spatial")
    p.add_argument("--task-id", type=int, default=None,
                   help="single task id (omit = whole suite). NOTE: single-task round 2 "
                        "uses appearance fallback; cross-task reference needs the full suite.")
    p.add_argument("--out-dir", default=None,
                   help="output root (default runs/<bench>/<suite>/2_perception/scene_label)")
    p.add_argument("--rollouts-dir", default=None,
                   help="override the base_test rollout dir (else derived from --suite)")
    p.add_argument("--n-candidates", type=int, default=10,
                   help="number of opening frames to read for ready-frame selection")
    p.add_argument("--frame-size", type=int, default=512,
                   help="edge size (px) to upscale each frame to before labeling")
    p.add_argument("--n-tasks", type=int, default=10)
    p.add_argument("--force", action="store_true",
                   help="re-label even if labeled.png already exists")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    verbose = not args.quiet
    out_dir = Path(args.out_dir) if args.out_dir else None
    rollouts_dir = Path(args.rollouts_dir) if args.rollouts_dir else None
    if args.suite not in _SUITE_DIRS:
        raise SystemExit(f"unknown suite {args.suite!r}; expected one of {list(_SUITE_DIRS)}")
    if args.task_id is not None:
        label_task(
            args.suite, args.task_id, n_candidates=args.n_candidates,
            image_size=args.frame_size, rollouts_dir=rollouts_dir, out_dir=out_dir,
            force=args.force, verbose=verbose)
    else:
        label_suite(
            args.suite, n_tasks=args.n_tasks, n_candidates=args.n_candidates,
            image_size=args.frame_size, rollouts_dir=rollouts_dir, out_dir=out_dir,
            force=args.force, verbose=verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
