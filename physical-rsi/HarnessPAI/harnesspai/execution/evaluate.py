"""Evaluate a promoted (evolved) code package: many GPUs × several sim envs per GPU.

Each episode is one ``python -m <task package>`` process in the benchmark env
(``configs/benchmarks/<bench>.yaml``), so ``--per-gpu 5`` means five LIBERO
simulators running concurrently on every selected GPU. Workers on GPU *g* talk to
the SAM3/Molmo instance on GPU *g* (``base + 100·g``); π0.5 is the single
instance (``pi05`` in configs/services.yaml).

    python -m harnesspai.execution.evaluate --suite libero_object --task-pkg task0 \\
        --suites libero_object,libero_object_swap,libero_object_task \\
        --episodes 0-50 --gpus 0,1,2,3 --per-gpu 5

Output: ``runs/<bench>/<suite>/4_eval/<task_pkg>__<ts>/`` with one dir per suite
(per-episode ``ep<NNN>/`` video + diagnostics.jsonl), ``summary.json`` and
``summary.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from harnesspai import config, layout
from harnesspai.code_library import package_dir, task_module
from harnesspai.envs.registry import runtime as bench_runtime
from harnesspai.execution.rollout import run_rollout_batch
from harnesspai.infra import gpu as gpu_info
from harnesspai.infra import services
from harnesspai.memory.skill.graph_skill import _code_suite_dirname

# Code-library roots a runnable package may live under. The local library is the
# only place evolution writes; ``capx/eva/code_library`` is the pre-P2 checkout,
# still evaluable so an existing package can be compared against a migrated one.
_LIBRARY_ROOTS = (
    (config.CODE_LIBRARY_DIR, "harnesspai.code_library"),
    (config.CAPX_ROOT / "capx" / "eva" / "code_library", "capx.eva.code_library"),
)


def module_for(pkg: Path) -> str | None:
    """``python -m`` module for a package directory, or None if it is not in a library."""
    for root, prefix in _LIBRARY_ROOTS:
        if pkg.resolve().is_relative_to(root.resolve()):
            return ".".join([prefix, *pkg.resolve().relative_to(root.resolve()).parts])
    return None


def parse_episodes(text: str) -> list[int]:
    """``0-50`` (end exclusive), ``3,7,9`` or a mix like ``0-10,20``."""
    out: list[int] = []
    for part in (p.strip() for p in text.split(",") if p.strip()):
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b)))
        else:
            out.append(int(part))
    return list(dict.fromkeys(out))


def check_services(bench: str, gpus: list[int]) -> list[str]:
    """Names of required services that are not healthy for the chosen GPUs."""
    missing = []
    for name in bench_runtime(bench).services:
        if name not in services.names():
            continue
        if services.get(name).gpu_stride == 0:
            if not services.healthy(name, 0):
                missing.append(f"{name} (port {services.get(name).port(0)})")
            continue
        for g in gpus:
            if not services.healthy(name, g):
                missing.append(f"{name}@gpu{g} (port {services.get(name).port(g)})")
    return missing


def evaluate(
    *,
    suite: str,
    task_pkg: str,
    suites: list[str],
    episodes: list[int],
    gpus: list[int],
    per_gpu: int,
    seed: int = 7,
    timeout: float = 900.0,
    module: str | None = None,
    package: Path | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    bench = layout.bench_of(suite)
    rt = bench_runtime(bench)
    suite_dir = _code_suite_dirname(suite)
    pkg = package or package_dir(bench, suite_dir, task_pkg)
    if module is None:
        module = (module_for(pkg) if package is not None
                  else task_module(bench, suite_dir, task_pkg))
    run_dir = out_dir or (layout.stage_dir(suite, "eval")
                          / f"{task_pkg}__{time.strftime('%Y%m%d_%H%M%S')}")
    run_dir.mkdir(parents=True, exist_ok=True)

    if module is None:
        print(f"[eval] {pkg} is not inside a code library "
              f"({' or '.join(str(r) for r, _ in _LIBRARY_ROOTS)}); "
              f"pass --module explicitly", file=sys.stderr)
        return {"error": "unresolvable_package", "package_dir": str(pkg)}
    if not (pkg / "__main__.py").is_file():
        print(f"[eval] no task package at {pkg} "
              f"(expected __main__.py); nothing to evaluate", file=sys.stderr)
        return {"error": "missing_package", "package_dir": str(pkg), "module": module}

    plan = {
        "bench": bench, "task_pkg": task_pkg, "module": module, "package_dir": str(pkg),
        "python": rt.python, "suites": suites, "episodes": episodes,
        "gpus": gpus, "per_gpu": per_gpu, "workers": len(gpus) * per_gpu, "seed": seed,
    }
    (run_dir / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(f"[eval] {module}  ({pkg})")
    print(f"[eval] {len(suites)} suite(s) × {len(episodes)} episode(s) on GPUs {gpus} "
          f"× {per_gpu} env(s) = {len(gpus) * per_gpu} concurrent workers")
    print(f"[eval] output: {run_dir}", flush=True)

    per_suite: dict[str, Any] = {}
    # Runtime probe: `--help` (the batch's smoke check) exits at argparse and cannot
    # see an import that only happens inside run_task. Run one real episode on one
    # worker first; if the process cannot even start the sim, stop before fan-out.
    probe = run_rollout_batch(
        module, seed=seed, episodes=[episodes[0]], suite=suites[0],
        video_out_dir=run_dir / "_probe", python_exe=rt.python, env=dict(rt.vars),
        eval_gpus=gpus[:1], eval_parallel=1, timeout=timeout,
        cwd=config.ROOT, require_diagnostics=True,
    )
    if not probe.get("process_ok") and probe.get("diagnostics") is None:
        print(f"[eval] runtime probe crashed (ep{episodes[0]} on gpu{gpus[0]}); "
              f"not starting {len(gpus) * per_gpu} workers. stderr tail:\n"
              f"{(probe.get('stderr') or '')[-2000:]}\n"
              f"(logs: {run_dir / '_probe'})", file=sys.stderr, flush=True)
        summary = {**plan, "per_suite": {}, "probe_failed": True,
                   "overall": {"success_count": 0, "episode_count": 0, "success_rate": 0.0}}
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    print(f"[eval] runtime probe ok (process ran, task_success={probe.get('task_success')})",
          flush=True)

    for s in suites:
        t0 = time.time()
        res = run_rollout_batch(
            module, seed=seed, episodes=episodes, suite=s,
            video_out_dir=run_dir / s, python_exe=rt.python, env=dict(rt.vars),
            eval_gpus=gpus, eval_parallel=per_gpu, timeout=timeout,
            cwd=config.ROOT, require_diagnostics=True,
        )
        per_suite[s] = {
            "success_count": res.get("success_count", 0),
            "episode_count": res.get("episode_count", len(episodes)),
            "success_rate": res.get("success_rate", 0.0),
            "failed_episodes": res.get("failed_episodes", []),
            "termination": res.get("termination"),
            "seconds": round(time.time() - t0, 1),
        }
        if res.get("smoke_failed") or res.get("termination") in (
                "entrypoint_smoke_failed", "task_identity_preflight_failed"):
            print(f"[eval] {s}: preflight failed, no episode ran:\n"
                  f"{(res.get('stderr') or '')[-1500:]}", file=sys.stderr, flush=True)
        else:
            crashed = [r for r in res.get("episode_results", [])
                       if not r.get("process_ok") and r.get("diagnostics") is None]
            if crashed:
                first = crashed[0]
                print(f"[eval] {s}: {len(crashed)} episode(s) crashed before writing "
                      f"diagnostics; first (ep{first['episode']}) stderr tail:\n"
                      f"{(first.get('stderr') or '')[-1500:]}\n"
                      f"(full logs: <episode dir>/stderr.log)", file=sys.stderr, flush=True)
        print(f"[eval] {s}: {per_suite[s]['success_count']}/{per_suite[s]['episode_count']} "
              f"({per_suite[s]['success_rate']:.1%}) in {per_suite[s]['seconds']}s", flush=True)

    total_ok = sum(v["success_count"] for v in per_suite.values())
    total_n = sum(v["episode_count"] for v in per_suite.values())
    summary = {**plan, "per_suite": per_suite,
               "overall": {"success_count": total_ok, "episode_count": total_n,
                           "success_rate": total_ok / total_n if total_n else 0.0}}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    rows = [f"# Eval {task_pkg} ({module})", "",
            "| suite | success | rate | failed episodes | time (s) |", "|---|---|---|---|---|"]
    for s, v in per_suite.items():
        failed = ", ".join(map(str, v["failed_episodes"])) or "-"
        rows.append(f"| {s} | {v['success_count']}/{v['episode_count']} | "
                    f"{v['success_rate']:.1%} | {failed} | {v['seconds']} |")
    rows.append(f"| **all** | {total_ok}/{total_n} | "
                f"{summary['overall']['success_rate']:.1%} | | |")
    (run_dir / "summary.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows))
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m harnesspai.execution.evaluate",
        description="Evaluate an evolved code package on many GPUs × N sim envs per GPU.")
    ap.add_argument("--suite", required=True,
                    help="base suite of the task package, e.g. libero_object")
    ap.add_argument("--task-pkg", required=True, help="task package name, e.g. task0")
    ap.add_argument("--suites", default=None,
                    help="comma-separated suites to evaluate (default: --suite)")
    ap.add_argument("--episodes", default="0-50",
                    help="episode ids: '0-50' (end exclusive), '3,7' or a mix (default 0-50)")
    ap.add_argument("--gpus", default=None,
                    help="comma-separated GPUs (default: pick --num-gpus idlest)")
    ap.add_argument("--num-gpus", type=int, default=7, help="GPUs to auto-pick (default 7)")
    ap.add_argument("--per-gpu", type=int, default=5,
                    help="concurrent sim envs per GPU (default 5)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--timeout", type=float, default=900.0, help="per-episode timeout (s)")
    ap.add_argument("--module", default=None,
                    help="explicit task module (default: resolved from the code library)")
    ap.add_argument("--package", default=None,
                    help="explicit task package directory (default: the one in the "
                         "local code library, e.g. a pre-P2 package still under "
                         "third_party/cap-x/capx/eva/code_library)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--skip-service-check", action="store_true",
                    help="start even if SAM3/Molmo/pi0.5 are not healthy for the chosen GPUs")
    args = ap.parse_args(argv)

    if args.gpus:
        gpus = [int(g) for g in args.gpus.split(",") if g.strip()]
    else:
        gpus = [g.index for g in gpu_info.pick(args.num_gpus)]
    suites = [s.strip() for s in (args.suites or args.suite).split(",") if s.strip()]
    episodes = parse_episodes(args.episodes)

    if not args.skip_service_check:
        missing = check_services(layout.bench_of(args.suite), gpus)
        if missing:
            print("[eval] services not healthy: " + ", ".join(missing), file=sys.stderr)
            print("[eval] start them (scripts/start_sam.sh, start_molmo.sh, start_pi05.sh, "
                  "start_pyroki.sh) with the same GPUs, or pass --skip-service-check",
                  file=sys.stderr)
            return 2

    summary = evaluate(
        suite=args.suite, task_pkg=args.task_pkg, suites=suites, episodes=episodes,
        gpus=gpus, per_gpu=args.per_gpu, seed=args.seed, timeout=args.timeout,
        module=args.module, package=Path(args.package) if args.package else None,
        out_dir=Path(args.out_dir) if args.out_dir else None,
    )
    if "error" in summary:
        return 3
    return 0 if summary["overall"]["episode_count"] else 1


if __name__ == "__main__":
    sys.exit(main())
