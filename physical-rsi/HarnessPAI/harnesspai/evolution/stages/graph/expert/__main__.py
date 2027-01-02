"""CLI for graph-guided expert understanding.

Examples::

    python -m harnesspai.evolution.stages.graph.expert --suite libero_10
    python -m harnesspai.evolution.stages.graph.expert --suite libero_10 --task-id 3
    python -m harnesspai.evolution.stages.graph.expert --suite libero_10 --view eye_in_hand

Reads graphs from ``harnesspai/memory/graph/data`` and writes per-task markdown to
``runs/<bench>/<suite>/0_expert/taskN.md`` by default
(override with --out-dir).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from harnesspai import layout
from harnesspai.evolution.stages.graph.expert.understand import (
    understand_expert, understand_suite, load_graph,
)
from harnesspai.evolution.stages.graph.trajectory import LiberoHDF5Trajectory


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m harnesspai.evolution.stages.graph.expert",
        description="Understand expert videos with Gemini, guided by the graph.")
    p.add_argument("--suite", required=True,
                   help="libero suite: libero_10 / libero_object / libero_goal / libero_spatial")
    p.add_argument("--task-id", type=int, default=None,
                   help="single task id (omit = whole suite)")
    p.add_argument("--out-dir", default=None,
                   help="output dir (default runs/<bench>/<suite>/0_expert)")
    p.add_argument("--view", default="agentview", choices=["agentview", "eye_in_hand"])
    p.add_argument("--max-frames", type=int, default=48)
    p.add_argument("--n-tasks", type=int, default=10)
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    verbose = not args.quiet
    if args.task_id is not None:
        graph = load_graph(args.suite, args.task_id)
        provider = LiberoHDF5Trajectory(suite=args.suite, task_id=args.task_id)
        if args.out_dir:
            out_dir = Path(args.out_dir)
        else:
            out_dir = layout.stage_dir(args.suite, "expert")
        understand_expert(
            provider, graph,
            out_path=out_dir / f"task{args.task_id}.md",
            view=args.view, max_frames=args.max_frames, verbose=verbose)
    else:
        understand_suite(args.suite, n_tasks=args.n_tasks,
                         out_dir=Path(args.out_dir) if args.out_dir else None,
                         view=args.view, max_frames=args.max_frames, verbose=verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
