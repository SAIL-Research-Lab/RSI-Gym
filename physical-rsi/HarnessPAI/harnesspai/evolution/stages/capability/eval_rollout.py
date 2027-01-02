"""Stage A: roll out a base VLA on one (task, episode) of a benchmark and record
ONLY whole-task success. No vision, no per-phase gate — success is the benchmark's
own signal (LIBERO: the env ``done`` flag).

The loop is generic: it drives a :class:`~.adapters.BenchmarkAdapter` and a
:class:`~.adapters.VLAPolicy`, so it is NOT welded to LIBERO or pi0.5. To evaluate
a different benchmark or a different VLA, register an adapter in
:mod:`harnesspai.envs.adapters` and pass ``--benchmark`` / ``--policy`` — this
file does not change. Defaults are ``libero_10`` + ``pi05``.

One process = one (task, episode). Fan out over ep 50..69 with the shell script.

Run (LIBERO/pi0.5 defaults) in the ``libero`` env, MUJOCO_GL=egl, server up::

    python -m harnesspai.evolution.stages.capability.cli rollout --task-id 8 --episode 50 \
        --out-dir logs/capability
"""

from __future__ import annotations

import collections
import json
import logging
import pathlib

import numpy as np

from harnesspai.envs import adapters
from harnesspai.evolution.stages.capability import paths

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("capability.eval_rollout")


def _append_result(out_dir: pathlib.Path, rec: dict) -> dict:
    path = paths.results_jsonl(out_dir, rec["task_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec


def rollout_episode(*, task_id: int, episode: int, out_dir: str | pathlib.Path,
                    benchmark: str = "libero_10", policy: str = "pi05",
                    host: str | None = None, port: int | None = None,
                    replan: int | None = None, seed: int = 7,
                    prompt: str | None = None, save_video: bool = True) -> dict:
    """Run one (task, episode); return + persist ``{task_id, episode, success}``.

    ``prompt`` overrides the benchmark's task language (else the task's own text).
    """
    import imageio

    out_dir = pathlib.Path(out_dir)
    bench = adapters.get_benchmark(benchmark)
    pol = adapters.get_policy(policy, host=host, port=port)
    replan = replan if replan is not None else pol.default_replan

    lang = prompt if prompt is not None else bench.task_language(task_id)
    log.info("benchmark=%s task %d ep %d: %r (max_steps=%d)",
             benchmark, task_id, episode, lang, bench.max_steps)

    np.random.seed(seed)
    env = bench.make_env(task_id, seed)
    pol.connect()
    dummy = bench.dummy_action()
    num_wait = bench.num_wait
    max_steps = bench.max_steps

    raw = bench.reset_episode(env, task_id, episode)
    plan: collections.deque = collections.deque()
    replay: list[np.ndarray] = []
    done = False
    success = False
    t = 0
    try:
        while t < max_steps + num_wait:
            if t < num_wait:
                raw, done = bench.step(env, dummy)
                t += 1
                continue
            obs = bench.normalize_obs(raw)
            replay.append(np.asarray(obs.render_frame))

            if not plan:
                chunk = pol.infer(obs, lang)
                assert len(chunk) >= replan, f"policy returned {len(chunk)} < {replan}"
                plan.extend(chunk[:replan])

            action = plan.popleft()
            raw, done = bench.step(env, action)
            if done:
                success = bench.is_success(env, raw, done)
                break
            t += 1
    finally:
        pol.close()
        bench.close(env)

    tag = "success" if success else "failure"
    if save_video and replay:
        # Video lives INSIDE the per-episode folder (task<id>/ep<M>/), beside the
        # run.log written by the harness — one self-contained dir per episode.
        # Named {tag}.mp4 (success.mp4 / failure.mp4); the folder carries task/ep
        # identity. Clear any stale outcome video first so a re-run with a different
        # outcome does not leave the old one behind.
        ep_dir = paths.episode_dir(out_dir, task_id, episode)
        ep_dir.mkdir(parents=True, exist_ok=True)
        for old in ep_dir.glob("*.mp4"):
            old.unlink(missing_ok=True)
        vid = ep_dir / f"{tag}.mp4"
        imageio.mimwrite(vid, replay, fps=10)
        log.info("ep %d: %s -> %s", episode, tag, vid)

    rec = _append_result(out_dir, {
        "task_id": task_id, "episode": episode, "success": bool(success),
        "benchmark": benchmark, "policy": policy, "task": lang, "steps": t,
    })
    log.info("result: task %d ep %d -> %s", task_id, episode, tag)
    return rec


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="harnesspai.evolution.stages.capability.rollout",
                                 description="Roll out one (task, episode) of a benchmark, record success")
    ap.add_argument("--task-id", type=int, required=True)
    ap.add_argument("--episode", type=int, required=True, help="episode / init-state index")
    ap.add_argument("--out-dir", default="logs/capability")
    ap.add_argument("--benchmark", default="libero_10",
                    help=f"one of {adapters.available_benchmarks()}")
    ap.add_argument("--policy", default="pi05",
                    help=f"one of {adapters.available_policies()}")
    ap.add_argument("--host", default=None, help="default: configs/services.yaml")
    ap.add_argument("--port", type=int, default=None, help="default: pi05 in configs/services.yaml")
    ap.add_argument("--replan", type=int, default=None)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--prompt", default=None, help="override the task instruction")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args(argv)

    rollout_episode(task_id=args.task_id, episode=args.episode, out_dir=args.out_dir,
                    benchmark=args.benchmark, policy=args.policy,
                    host=args.host, port=args.port, replan=args.replan, seed=args.seed,
                    prompt=args.prompt, save_video=not args.no_video)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
