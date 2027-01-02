"""CLI for the VLM graph builder.

Three modes:

  1. LIBERO suite (one task) ::
        python -m harnesspai.evolution.stages.graph --suite libero_object --task-id 0

  2. LIBERO suite (all tasks) ::
        python -m harnesspai.evolution.stages.graph --suite libero_goal

  3. Generic mp4 (any benchmark) ::
        python -m harnesspai.evolution.stages.graph \\
            --video /path/expert.mp4 --task "pick the bowl onto the plate" \\
            --benchmark robosuite --suite lift --task-id 0
        # -> harnesspai/memory/graph/data/robosuite/lift/task0.json

Run in the ``libero`` env (LIBERO HDF5 rendering needs libero + h5py + imageio).
Gemini routes through the VLM gateway (needs ``API_KEY``); Codex reads
``~/.codex/config.toml``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from harnesspai.evolution.stages.graph.builder import (
    GRAPH_LIBRARY_ROOT,
    build_graph,
    build_suite,
)
from harnesspai.memory import graph as graph_lib
from harnesspai.evolution.stages.graph.trajectory import (
    LiberoHDF5Trajectory,
    VideoFileTrajectory,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m harnesspai.evolution.stages.graph",
        description="Build action-orchestration graphs from expert videos "
                    "using Gemini (watch) + Codex (synthesize).",
    )
    src = p.add_argument_group("source (pick one)")
    src.add_argument("--suite", help="suite name, e.g. libero_object / libero_goal "
                     "(with --video: the suite/task dir under --benchmark, default 'default')")
    src.add_argument("--task-id", type=int, default=None,
                     help="single task id within the suite (omit = all tasks)")
    src.add_argument("--video", help="generic expert mp4 path (any benchmark)")
    src.add_argument("--benchmark", default="custom",
                     help="benchmark dir for --video graphs (default: custom)")
    p.add_argument("--task", default="", help="task language (required with --video)")
    p.add_argument("--out", default=None, help="explicit output json path (single-task)")
    p.add_argument("--view", default="agentview",
                   help="view: agentview | eye_in_hand")
    p.add_argument("--max-frames", type=int, default=40)
    p.add_argument("--n-keyframes", type=int, default=6)
    p.add_argument("--builder", default="codex", choices=["codex"],
                   help="graph-synthesis agent (Codex only)")
    p.add_argument("--model", default=None,
                   help="override Codex model (default: ~/.codex/config.toml)")
    p.add_argument("--n-tasks", type=int, default=10,
                   help="number of tasks when building a whole suite")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    verbose = not args.quiet

    if args.video:
        if not args.task:
            print("--task is required with --video", file=sys.stderr)
            return 2
        provider = VideoFileTrajectory(
            video_path=Path(args.video),
            task_language=args.task,
            benchmark=args.benchmark,
            task_id=args.task_id if args.task_id is not None else 0,
        )
        out = (Path(args.out) if args.out
               else GRAPH_LIBRARY_ROOT / args.benchmark.lower()
               / (args.suite or "default").lower() / f"task{provider.task_id}.json")
        build_graph(
            provider, out_path=out, view=args.view,
            max_frames=args.max_frames, n_keyframes=args.n_keyframes,
            builder=args.builder, model=args.model, verbose=verbose)
        return 0

    if args.suite:
        if args.task_id is not None:
            provider = LiberoHDF5Trajectory(suite=args.suite, task_id=args.task_id)
            out = (Path(args.out) if args.out
                   else graph_lib.graph_path(args.suite, args.task_id))
            build_graph(
                provider, out_path=out, view=args.view,
                max_frames=args.max_frames, n_keyframes=args.n_keyframes,
                builder=args.builder, model=args.model, verbose=verbose)
        else:
            build_suite(args.suite, n_tasks=args.n_tasks,
                        builder=args.builder, model=args.model, verbose=verbose)
        return 0

    print("provide --suite or --video (see --help)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
