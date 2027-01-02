"""Generate 100-state ``.init`` files for libero suites that only ship a
50-state ``.pruned_init`` (e.g. ``libero_object``, ``libero_goal``).

For each task the ``.init`` is built as **existing ``.pruned_init`` (50) + N
newly sampled states (deduped)** so that ep 0–49 stay byte-identical to the
current pruned set (evaluation results stay comparable) while ep 50–99 become
addressable. This mirrors ``libero_spatial``, whose ``.init[0:50]`` equals its
``.pruned_init[0:50]`` and whose ``.init`` is the superset.

States come from ``env.reset()`` → ``env.get_sim_state()`` (==
``sim.get_state().flatten()``); ``reset()`` already retries
``RandomizationError`` internally, so every returned state is a legal placement.

    python -m harnesspai.envs.libero.init_states --suite libero_object
    python -m harnesspai.envs.libero.init_states --suite libero_goal
"""

from __future__ import annotations

import argparse
import logging
import os
import pathlib

import numpy as np

log = logging.getLogger(__name__)

# Camera resolution: any valid size works (see note below).
# The state vector is pure physics (sim.get_state().flatten()), so the chosen
# resolution has no effect on the stored state — it only needs to be valid.
_CAM_H = _CAM_W = 256


def _generate_task(task, num_new: int, seed: int,
                   skip_if_complete: bool = False) -> int:
    """Append ``num_new`` deduped states to this task's pruned set; save ``.init``.

    Returns the number of *new* states actually written (may be < num_new if
    the sampler could not produce enough distinct placements).
    """
    import torch
    from libero import get_libero_path
    from libero.envs import OffScreenRenderEnv

    init_root = pathlib.Path(get_libero_path("init_states")) / task.problem_folder
    pruned_path = init_root / f"{task.name}.pruned_init"
    init_path = init_root / f"{task.name}.init"

    existing = [np.asarray(x, dtype=np.float64).flatten()
                for x in torch.load(pruned_path, weights_only=False)]

    if skip_if_complete and init_path.is_file():
        cur = torch.load(init_path, weights_only=False)
        target = len(existing) + num_new
        if len(np.asarray(cur)) >= target:
            log.info("  %s: already %d states (>= %d), skip",
                     task.name, len(np.asarray(cur)), target)
            return 0

    seen = {hash(x.tobytes()) for x in existing}

    bddl = (pathlib.Path(get_libero_path("bddl_files"))
            / task.problem_folder / task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=str(bddl),
                             camera_heights=_CAM_H, camera_widths=_CAM_W)
    env.seed(seed)

    new: list[np.ndarray] = []
    tries = 0
    max_tries = num_new * 5
    while len(new) < num_new and tries < max_tries:
        env.reset()
        st = np.asarray(env.get_sim_state(), dtype=np.float64).flatten()
        tries += 1
        h = hash(st.tobytes())
        if h in seen:
            continue
        seen.add(h)
        new.append(st)
    env.close()

    if len(new) < num_new:
        log.warning("  %s: only %d/%d unique new states (tries=%d) — "
                    "consider re-running with a different --seed",
                    task.name, len(new), num_new, tries)

    all_states = np.array(existing + new, dtype=np.float64)
    torch.save(all_states, init_path)

    # inline verify: reload and check prefix preserved + length
    chk = torch.load(init_path, weights_only=False)
    assert len(chk) == len(existing) + len(new), "reload length mismatch"
    same_prefix = all(
        np.array_equal(np.asarray(chk[i]), np.asarray(existing[i]))
        for i in range(len(existing)))
    assert same_prefix, "first-N (pruned) prefix not preserved"
    log.info("  %s: %d pruned + %d new = %d states -> %s",
             task.name, len(existing), len(new), len(chk), init_path.name)
    return len(new)


def generate(suite: str, num_new: int, seed: int,
             skip_if_complete: bool = False) -> None:
    # Must be set before libero/robosuite import MuJoCo offscreen.
    os.environ.setdefault("MUJOCO_GL", "egl")
    from libero import benchmark

    b = benchmark.get_benchmark_dict()[suite]()
    log.info("[%s] %d tasks, %d new states each (seed=%d, skip_if_complete=%s)",
             suite, b.n_tasks, num_new, seed, skip_if_complete)
    for tid in range(b.n_tasks):
        task = b.get_task(tid)
        log.info("task %d: %s", tid, task.language)
        _generate_task(task, num_new, seed, skip_if_complete)
    log.info("[%s] done", suite)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s INFO %(message)s")
    ap = argparse.ArgumentParser(
        prog="harnesspai.envs.libero.init_states",
        description="Generate a 100-state .init for a libero suite "
                    "(existing .pruned_init 50 + N new deduped states).")
    ap.add_argument("--suite", required=True,
                    help="suite to (re)generate .init for — any registered libero "
                         "suite, including LIBERO-PRO perturbation suites "
                         "(libero_10_swap, libero_10_task, libero_object_swap, ...)")
    ap.add_argument("--num-new", type=int, default=50,
                    help="new states to append after the 50 pruned "
                         "(default 50 -> 100 total)")
    ap.add_argument("--seed", type=int, default=7,
                    help="env seed (matches the pi0.5 eval "
                         "seed in openpi examples/libero)")
    ap.add_argument("--skip-if-complete", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="skip tasks whose .init already has >= 50+num_new "
                         "states (default True; pass --no-skip-if-complete to "
                         "force regenerate)")
    args = ap.parse_args(argv)
    generate(args.suite, args.num_new, args.seed, args.skip_if_complete)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
