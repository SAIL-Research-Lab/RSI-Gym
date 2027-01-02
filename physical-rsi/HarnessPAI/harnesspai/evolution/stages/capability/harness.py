"""Meta-harness orchestrator. One launch runs the whole pipeline in order and
SKIPS any stage whose output already exists (idempotent / resumable).

The pipeline is a list of STEPS. Step 1 is ``VLA_Evaluation`` — the three stages
built in this package:

    classify   -> node_policy.json                 (skip if the policy exists)
    rollout    -> base_test/task<id>/results.jsonl  (skip episodes already recorded)
    aggregate  -> <delivery>/_summary.json          (skip if the summary exists)

Later harness steps append to ``STEPS`` and run after step 1 — nothing about this
launcher is LIBERO/pi0.5-specific; benchmark + VLA come from the adapters registry
(see :mod:`harnesspai.envs.adapters`) and are passed straight through.

Launch (LIBERO-10 / pi0.5 defaults) in the ``libero`` env, MUJOCO_GL=egl, server up::

    python -m harnesspai.evolution.stages.capability.harness              # run all steps, skip done
    python -m harnesspai.evolution.stages.capability.harness --force       # rerun everything
    python -m harnesspai.evolution.stages.capability.harness --only rollout

Each stage can be forced individually (``--force-classify`` / ``--force-rollout``
/ ``--force-aggregate``); ``--force`` forces all three.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from harnesspai import config, layout
from harnesspai.envs import adapters
from harnesspai.infra import services
from harnesspai.evolution.stages.capability import paths
from harnesspai.evolution.stages.capability.node_policy import (GRAPH_DIR, graph_dir_for,
                                             policy_path_for)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("capability.harness")

_REPO_ROOT = config.ROOT


def delivery_dir_for(benchmark: str) -> str:
    """Capability-stage output dir for a suite: ``runs/<bench>/<suite>/1_capability``."""
    return str(layout.stage_dir(benchmark, "capability"))


def _graph_suite_for(benchmark: str) -> str:
    """Graph-library suite dir name: the base suite (perturbations share its graphs)."""
    return layout.base_suite(benchmark)


# --------------------------------------------------------------------------- #
# run config (all benchmark/VLA choices live here, nothing hard-coded downstream)
# --------------------------------------------------------------------------- #
@dataclass
class HarnessConfig:
    benchmark: str = "libero_10"
    policy: str = "pi05"
    # graph library: graph_dir_for(graph_benchmark, graph_suite)
    graph_benchmark: str = "libero"
    graph_suite: str | None = None     # None -> auto: base suite of benchmark
    tasks: list[int] = field(default_factory=lambda: list(range(10)))
    ep_start: int = 50
    ep_end: int = 70          # exclusive
    host: str = field(default_factory=services.host)            # configs/services.yaml
    port: int = field(default_factory=lambda: services.get("pi05").port(0))
    seed: int = 7
    max_parallel: int = 5
    # Where per-episode rollout artifacts (JSONL, per-episode run.log, mp4) land.
    # Default: a subdir of the delivery dir, so EVERYTHING for step 1 lives under
    # `runs/<bench>/<suite>/1_capability`. Set explicitly to override.
    results_dir: str | None = None
    delivery_dir: str | None = None    # None -> auto: runs/<bench>/<suite>/1_capability
    split_backend: str = "sdk"
    model: str | None = None
    save_video: bool = True

    def __post_init__(self):
        # Auto-derive graph suite + delivery dir from the benchmark when not set
        # explicitly, so `--benchmark libero_object` is enough.
        if self.graph_suite is None:
            self.graph_suite = _graph_suite_for(self.benchmark)
        if self.delivery_dir is None:
            self.delivery_dir = delivery_dir_for(self.benchmark)

    @property
    def results_path(self) -> Path:
        if self.results_dir:
            return Path(self.results_dir)
        return paths.variant_dir(self.delivery_dir, "base")

    @property
    def graph_dir(self) -> Path:
        gd = graph_dir_for(self.graph_benchmark, self.graph_suite)
        return gd if gd.exists() else GRAPH_DIR


# --------------------------------------------------------------------------- #
# stage: classify  (skip if node_policy.json exists)
# --------------------------------------------------------------------------- #
def stage_classify(cfg: HarnessConfig, force: bool) -> str:
    from harnesspai.evolution.stages.capability.node_policy import classify_via_sdk
    out = policy_path_for(cfg.graph_dir)
    if out.is_file() and not force:
        log.info("[classify] SKIP — %s already exists", out)
        return "skipped"
    log.info("[classify] running Codex node classification -> %s", out)
    asyncio.run(classify_via_sdk(model=cfg.model, graph_dir=cfg.graph_dir))
    return "done"


# --------------------------------------------------------------------------- #
# stage: rollout  (skip episodes already recorded; run the rest, bounded fan-out)
# --------------------------------------------------------------------------- #
def _recorded_episodes(results_dir: Path, task_id: int) -> set[int]:
    path = paths.results_jsonl(results_dir, task_id)
    if not path.is_file():
        return set()
    done: set[int] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                done.add(int(json.loads(line)["episode"]))
            except (ValueError, KeyError):
                pass
    return done


def _episode_logdir(results_dir: Path, task_id: int, episode: int) -> Path:
    return paths.episode_dir(results_dir, task_id, episode)


def _rollout_one(cfg: HarnessConfig, results_dir: Path, task_id: int,
                 episode: int) -> subprocess.Popen:
    logdir = _episode_logdir(results_dir, task_id, episode)
    logdir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "harnesspai.evolution.stages.capability.cli", "rollout",
           "--task-id", str(task_id), "--episode", str(episode),
           "--benchmark", cfg.benchmark, "--policy", cfg.policy,
           "--host", cfg.host, "--port", str(cfg.port), "--seed", str(cfg.seed),
           "--out-dir", str(results_dir)]
    if not cfg.save_video:
        cmd.append("--no-video")
    logf = (logdir / "run.log").open("w")
    return subprocess.Popen(cmd, cwd=str(_REPO_ROOT), stdout=logf,
                            stderr=subprocess.STDOUT)


def _episode_outcome(results_dir: Path, task_id: int, episode: int, rc: int) -> str:
    """Read the episode's own run.log tail to report success/failure/crash."""
    if rc != 0:
        return "crash"
    logf = _episode_logdir(results_dir, task_id, episode) / "run.log"
    try:
        tail = logf.read_text(encoding="utf-8", errors="ignore")[-2000:]
    except OSError:
        return "unknown"
    if "-> success" in tail:
        return "success"
    if "-> failure" in tail:
        return "failure"
    return "unknown"


def stage_rollout(cfg: HarnessConfig, force: bool) -> str:
    results_dir = cfg.results_path
    results_dir.mkdir(parents=True, exist_ok=True)
    log.info("[rollout] per-episode artifacts -> %s", results_dir)

    # Build the work-list: (task, ep) not already recorded (unless forcing).
    todo: list[tuple[int, int]] = []
    for task_id in cfg.tasks:
        done = set() if force else _recorded_episodes(results_dir, task_id)
        if force:
            paths.results_jsonl(results_dir, task_id).unlink(missing_ok=True)
        for ep in range(cfg.ep_start, cfg.ep_end):
            if ep not in done:
                todo.append((task_id, ep))

    total = len(cfg.tasks) * (cfg.ep_end - cfg.ep_start)
    already = total - len(todo)
    if not todo:
        log.info("[rollout] SKIP — all %d (task,episode) already recorded", total)
        return "skipped"
    log.info("[rollout] %d/%d (task,episode) to run (%d already recorded), "
             "max_parallel=%d", len(todo), total, already, cfg.max_parallel)

    running: list[tuple[subprocess.Popen, int, int]] = []
    failures = 0
    completed = 0  # completed THIS run
    _sym = {"success": "✓", "failure": "✗", "crash": "‼", "unknown": "?"}

    def _reap(block: bool):
        nonlocal failures, completed
        still = []
        for proc, t, e in running:
            rc = proc.wait() if block else proc.poll()
            if rc is None:
                still.append((proc, t, e))
                continue
            completed += 1
            outcome = _episode_outcome(results_dir, t, e, rc)
            if outcome in ("crash", "unknown", "failure"):
                if outcome == "crash":
                    failures += 1
            done_total = already + completed
            # Per-episode notification to the FRONT terminal — flushes immediately so
            # progress is visible while episodes finish (one line per completed ep).
            log.info("[rollout] %s task %d ep %d -> %-8s  %d/%d (%.0f%%)  this-run %d/%d",
                     _sym.get(outcome, "?"), t, e, outcome,
                     done_total, total, done_total / total * 100,
                     completed, len(todo))
        running[:] = still

    for task_id, ep in todo:
        running.append((_rollout_one(cfg, results_dir, task_id, ep), task_id, ep))
        while len(running) >= cfg.max_parallel:
            _reap(block=False)
            if len(running) >= cfg.max_parallel:
                running[0][0].wait()
                _reap(block=False)
    while running:
        running[0][0].wait()
        _reap(block=False)

    if failures:
        log.warning("[rollout] %d episode(s) crashed; rerun to fill gaps (missing "
                    "episodes are picked up automatically)", failures)
    return "done" if not failures else "partial"


# --------------------------------------------------------------------------- #
# stage: aggregate  (skip if _summary.json exists)
# --------------------------------------------------------------------------- #
def stage_aggregate(cfg: HarnessConfig, force: bool) -> str:
    from harnesspai.evolution.stages.capability.aggregate import run as aggregate_run
    delivery = Path(cfg.delivery_dir)
    summary = delivery / "_summary.json"
    if summary.is_file() and not force:
        log.info("[aggregate] SKIP — %s already exists", summary)
        return "skipped"
    log.info("[aggregate] aggregating + splitting (backend=%s) -> %s",
             cfg.split_backend, delivery)
    asyncio.run(aggregate_run(cfg.results_path, delivery,
                              suite=cfg.benchmark, graph_dir=cfg.graph_dir,
                              backend=cfg.split_backend, model=cfg.model))
    return "done"


# --------------------------------------------------------------------------- #
# step 1 = VLA_Evaluation (classify -> rollout -> aggregate)
# --------------------------------------------------------------------------- #
def step_vla_evaluation(cfg: HarnessConfig, forces: dict, only: str | None) -> dict:
    stages = {
        "classify": stage_classify,
        "rollout": stage_rollout,
        "aggregate": stage_aggregate,
    }
    out: dict[str, str] = {}
    for name, fn in stages.items():
        if only and name != only:
            out[name] = "not-selected"
            continue
        out[name] = fn(cfg, forces.get(name, False))
    return out


# Ordered pipeline. Append future steps here; each is (label, callable(cfg,forces,only)).
STEPS = [("1_capability", step_vla_evaluation)]


def run_harness(cfg: HarnessConfig, *, forces: dict | None = None,
                only: str | None = None) -> dict:
    forces = forces or {}
    log.info("=== meta-harness: benchmark=%s policy=%s tasks=%s ep[%d,%d) ===",
             cfg.benchmark, cfg.policy, cfg.tasks, cfg.ep_start, cfg.ep_end)
    report: dict[str, dict] = {}
    for label, step_fn in STEPS:
        log.info("--- STEP %s ---", label)
        report[label] = step_fn(cfg, forces, only)
        log.info("--- STEP %s: %s ---", label, report[label])
    return report


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="harnesspai.evolution.stages.capability.harness",
        description="Meta-harness: run the VLA_Evaluation pipeline, skip done stages")
    ap.add_argument("--benchmark", default="libero_10",
                    help=f"one of {adapters.available_benchmarks()}")
    ap.add_argument("--policy", default="pi05",
                    help=f"one of {adapters.available_policies()}")
    ap.add_argument("--graph-benchmark", default="libero")
    ap.add_argument("--graph-suite", default=None,
                    help="graph library suite dir (default: base suite of --benchmark)")
    ap.add_argument("--tasks", default="0-9",
                    help="task ids, e.g. '0-9' or '0,2,5'")
    ap.add_argument("--ep-start", type=int, default=50)
    ap.add_argument("--ep-end", type=int, default=70)
    ap.add_argument("--host", default=services.host())
    ap.add_argument("--port", type=int, default=services.get("pi05").port(0))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-parallel", type=int, default=5)
    ap.add_argument("--results-dir", default=None,
                    help="per-episode artifact dir (default: <delivery>/base_test)")
    ap.add_argument("--delivery-dir", default=None,
                    help="delivery dir (default: auto runs/<bench>/<suite>/1_capability)")
    ap.add_argument("--split-backend", choices=("sdk", "rule"), default="sdk")
    ap.add_argument("--model", default=None)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--only", choices=("classify", "rollout", "aggregate"),
                    default=None, help="run only this stage of step 1")
    ap.add_argument("--force", action="store_true", help="rerun every stage")
    ap.add_argument("--force-classify", action="store_true")
    ap.add_argument("--force-rollout", action="store_true")
    ap.add_argument("--force-aggregate", action="store_true")
    args = ap.parse_args(argv)

    # parse tasks
    tasks: list[int] = []
    for part in args.tasks.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            tasks.extend(range(int(a), int(b) + 1))
        elif part:
            tasks.append(int(part))

    cfg = HarnessConfig(
        benchmark=args.benchmark, policy=args.policy,
        graph_benchmark=args.graph_benchmark, graph_suite=args.graph_suite,
        tasks=tasks, ep_start=args.ep_start, ep_end=args.ep_end,
        host=args.host, port=args.port, seed=args.seed,
        max_parallel=args.max_parallel, results_dir=args.results_dir,
        delivery_dir=args.delivery_dir, split_backend=args.split_backend,
        model=args.model, save_video=not args.no_video)

    forces = {
        "classify": args.force or args.force_classify,
        "rollout": args.force or args.force_rollout,
        "aggregate": args.force or args.force_aggregate,
    }
    report = run_harness(cfg, forces=forces, only=args.only)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
