"""Pure VLA evaluation under LIBERO-PRO SWAP / TASK perturbations.

Rolls out a VLA on the perturbed suites (``<base>_swap`` / ``<base>_task``) and
records ONLY whole-task success + video — no prompt extraction, no graph split, no
node-policy classify. This is the robustness counterpart to the base capability
eval (step 1): the SAME rollout machinery (reuses :func:`harness.stage_rollout`),
with a slimmer aggregate that just reports success rates plus a base-vs-perturbed
comparison over the same episode window.

Output mirrors the base layout under ``<delivery>/<pert>_test/``::

    task<id>/results.jsonl
    task<id>/ep<M>/run.log + success.mp4|failure.mp4   # one dir per episode
    _summary.json   — per-task success rate + mean
    REPORT.md       — per-task table + overall mean + base comparison + prompt source

Prerequisite (once per perturbed suite): perturbed suites ship only a 50-state
``.pruned_init`` (ep 0–49); the default ep window 50–65 needs a generated 100-state
``.init``. :func:`run` pre-checks this and fails fast with the command to run.

Run (LIBERO-10 / pi0.5 defaults) in the ``libero`` env, server up::

    python -m harnesspai.envs.libero.init_states --suite libero_10_swap
    python -m harnesspai.envs.libero.init_states --suite libero_10_task
    python -m harnesspai.evolution.stages.capability.cli perturb --benchmark libero_10
"""

from __future__ import annotations

import os

# MuJoCo offscreen GL — must precede any libero/robosuite import (harnesspai.envs.libero.init_states
# sets the same). Harmless if the env already exports MUJOCO_GL.
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from harnesspai.i18n import t
from harnesspai.envs import adapters
from harnesspai.infra import services
from harnesspai.evolution.stages.capability import harness, paths

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("capability.perturb")

# Episode window for perturbation eval. NOTE: intentionally decoupled from
# aggregate.EP_START/EP_END (50/70) — perturbed eval uses 15 eps (50–65). The base
# comparison column is recomputed over THIS same window from the base suite's
# base_test dir so the comparison is apples-to-apples (base _summary.json uses 50–70, 20 eps).
EP_START, EP_END = 50, 65


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
@dataclass
class PerturbConfig:
    benchmark: str = "libero_10"          # BASE suite (libero_10/object/goal/spatial)
    perturbations: list[str] = field(default_factory=lambda: ["swap", "task"])
    tasks: list[int] = field(default_factory=lambda: list(range(10)))
    ep_start: int = EP_START
    ep_end: int = EP_END                  # exclusive -> 15 eps
    policy: str = "pi05"
    host: str = field(default_factory=services.host)            # configs/services.yaml
    port: int = field(default_factory=lambda: services.get("pi05").port(0))
    seed: int = 7
    max_parallel: int = 5
    save_video: bool = True
    delivery_dir: str | None = None       # auto: runs/<bench>/<suite>/1_capability
    force: bool = False


# --------------------------------------------------------------------------- #
# rollout — reuse harness.stage_rollout (benchmark-agnostic fan-out, idempotent)
# --------------------------------------------------------------------------- #
def _rollout_perturbation(cfg: PerturbConfig, pert: str) -> Path:
    suite = f"{cfg.benchmark}_{pert}"
    out_dir = paths.variant_dir(cfg.delivery_dir, pert)  # <delivery>/<pert>_test
    # Pass delivery_dir explicitly so results land under the BASE suite's
    # 1_capability/<pert>_test/ rather than a per-perturbation suite dir.
    # results_dir=out_dir -> results_path = out_dir directly, so episodes land in
    # <pert>_test/task<N>/ep<M>/ (no extra rollout_logs level). stage_rollout
    # ignores the bogus auto graph_suite (e.g. "LIBERO-10_swap") — it never calls
    # classify/aggregate, so graph_dir is never touched.
    hcfg = harness.HarnessConfig(
        benchmark=suite, policy=cfg.policy,
        tasks=list(cfg.tasks), ep_start=cfg.ep_start, ep_end=cfg.ep_end,
        host=cfg.host, port=cfg.port, seed=cfg.seed,
        max_parallel=cfg.max_parallel, save_video=cfg.save_video,
        delivery_dir=str(out_dir), results_dir=str(out_dir))
    harness.stage_rollout(hcfg, cfg.force)
    return out_dir


# --------------------------------------------------------------------------- #
# slim aggregate — success rate only, NO graph split (does NOT import aggregate,
# to stay decoupled from the graph_split -> node_policy -> codex chain)
# --------------------------------------------------------------------------- #
def _read_results(results_dir: Path, task_id: int) -> list[dict]:
    """Read + de-dup a task's jsonl (last record per episode wins)."""
    path = paths.results_jsonl(results_dir, task_id)
    if not path.is_file():
        return []
    by_ep: dict[int, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        by_ep[int(rec["episode"])] = rec
    return [by_ep[e] for e in sorted(by_ep)]


def _rate(records: list[dict], ep_start: int, ep_end: int) -> tuple[float, int, int]:
    window = [r for r in records if ep_start <= int(r["episode"]) < ep_end]
    n = len(window)
    s = sum(1 for r in window if r.get("success"))
    return (s / n if n else 0.0), s, n


def _reliability(rate: float) -> str:
    """Reliability as shown in REPORT.md (follows the output language)."""
    if rate >= 0.9:
        return t("高", "high")
    if rate >= 0.7:
        return t("中", "medium")
    return t("低", "low")


def _fmt_row(r: dict, b: dict | None) -> str:
    rel = _reliability(r["rate"])
    prompt = r["prompt"] or "—"
    if b is None or b.get("n", 0) == 0:
        return (f"| task{r['task_id']} | {prompt} | {r['successes']}/{r['n']} | "
                f"{r['rate']*100:.0f}% | — | — | {rel} |")
    d = r["rate"] - b["rate"]
    return (f"| task{r['task_id']} | {prompt} | {r['successes']}/{r['n']} | "
            f"{r['rate']*100:.0f}% | {b['rate']*100:.0f}% | {d*100:+.0f}% | {rel} |")


def _write_report(out_dir: Path, suite: str, pert: str, rows: list[dict],
                  overall: dict, base_rows: list[dict] | None) -> Path:
    has_base = bool(base_rows)
    lines: list[str] = []
    ep0, ep1 = overall['ep_start'], overall['ep_end']
    mean = overall['mean_success_rate'] * 100
    n_res = overall['n_tasks_with_results']
    lines.append(t(f"# VLA 扰动评测 — {suite}\n", f"# VLA perturbation evaluation — {suite}\n"))
    lines.append(t(f"- 扰动类型: **{pert}**", f"- perturbation: **{pert}**"))
    lines.append(t(f"- 场景窗口: episode [{ep0}, {ep1}) (每任务 {ep1 - ep0} 个)",
                   f"- scene window: episodes [{ep0}, {ep1}) ({ep1 - ep0} per task)"))
    lines.append(t(f"- 任务平均成功率: **{mean:.1f}%** ({n_res} 个任务有结果)",
                   f"- mean task success rate: **{mean:.1f}%** ({n_res} tasks with results)"))
    prompt_note = (
        t("`*_task` 扰动: prompt 从 bddl `:language` 读取(重定向指令,如 moka pot→pan)。",
          "`*_task` perturbation: the prompt is read from the bddl `:language` "
          "(a redirected instruction, e.g. moka pot → pan).")
        if pert == "task"
        else t("`*_swap` 扰动: prompt 同 base(只换物体初始位置,指令不变)。",
               "`*_swap` perturbation: same prompt as base (only the objects' initial "
               "positions change)."))
    lines.append(t(f"- prompt 来源: {prompt_note}\n", f"- prompt source: {prompt_note}\n"))

    lines.append(t("## 各任务成功率\n", "## Success rate per task\n"))
    base_by_id = {r["task_id"]: r for r in base_rows} if has_base else {}
    if has_base:
        lines.append(t("| 任务 | 扰动 prompt | 扰动 成功/总数 | 扰动率 | base率(同窗) | Δ | 可靠度 |",
                       "| task | perturbed prompt | perturbed successes/total | perturbed rate | "
                       "base rate (same window) | Δ | reliability |"))
        lines.append("|---|---|---|---|---|---|---|")
    else:
        lines.append(t("| 任务 | 扰动 prompt | 成功/总数 | 成功率 | 可靠度 |",
                       "| task | perturbed prompt | successes/total | success rate | reliability |"))
        lines.append("|---|---|---|---|---|")
    for r in sorted(rows, key=lambda x: x["task_id"]):
        lines.append(_fmt_row(r, base_by_id.get(r["task_id"])))

    if not has_base:
        lines.append(t("\n_(无 base_test 基线,未生成对比列；跑一次 "
                       "`python -m harnesspai.evolution.stages.capability.harness --only rollout` "
                       "可补齐 base 基线。)_",
                       "\n_(no base_test baseline, so no comparison columns; run "
                       "`python -m harnesspai.evolution.stages.capability.harness --only rollout` "
                       "once to add it.)_"))

    path = out_dir / "REPORT.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _aggregate_perturbation(results_dir: Path, out_dir: Path, suite: str, pert: str,
                            cfg: PerturbConfig, base_results_dir: Path | None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    base_rows: list[dict] | None = [] if (base_results_dir and base_results_dir.is_dir()) else None

    rows: list[dict] = []
    for tid in cfg.tasks:
        recs = _read_results(results_dir, tid)
        rate, s, n = _rate(recs, cfg.ep_start, cfg.ep_end)
        prompt = next((r.get("task") for r in recs if r.get("task")), None)
        br: float | None = None
        if base_rows is not None:
            brecs = _read_results(base_results_dir, tid)
            br, bs, bn = _rate(brecs, cfg.ep_start, cfg.ep_end)
            base_rows.append({"task_id": tid, "rate": round(br, 4),
                              "successes": bs, "n": bn})
        rows.append({"task_id": tid, "prompt": prompt, "rate": round(rate, 4),
                     "successes": s, "n": n})
        log.info("%s task %d: %.1f%% (%d/%d)%s", pert, tid, rate * 100, s, n,
                 f"  base {br*100:.0f}%" if br is not None else "")

    rates = [r["rate"] for r in rows if r["n"] > 0]
    overall = {
        "suite": suite,
        "perturbation": pert,
        "ep_start": cfg.ep_start,
        "ep_end": cfg.ep_end,
        "per_task": {str(r["task_id"]): {k: v for k, v in r.items() if k != "task_id"}
                     for r in rows},
        "mean_success_rate": round(sum(rates) / len(rates), 4) if rates else 0.0,
        "n_tasks_with_results": len(rates),
    }
    if base_rows is not None:
        brates = [r["rate"] for r in base_rows if r["n"] > 0]
        overall["base_mean_success_rate"] = (
            round(sum(brates) / len(brates), 4) if brates else 0.0)
        overall["base_per_task"] = {str(r["task_id"]): r for r in base_rows}

    (out_dir / "_summary.json").write_text(
        json.dumps(overall, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_report(out_dir, suite, pert, rows, overall, base_rows)
    log.info("[%s] wrote _summary.json + REPORT.md to %s (mean %.1f%%)",
             pert, out_dir, overall["mean_success_rate"] * 100)
    return overall


# --------------------------------------------------------------------------- #
# orchestrator
# --------------------------------------------------------------------------- #
def run(cfg: PerturbConfig) -> dict:
    if cfg.delivery_dir is None:
        cfg.delivery_dir = harness.delivery_dir_for(cfg.benchmark)
    base_results = paths.variant_dir(cfg.delivery_dir, "base")

    # Pre-check: each perturbed suite must have enough init states for ep_end.
    # Perturbed suites ship only 50-state .pruned_init (ep 0–49); ep 50+ needs a
    # generated 100-state .init. Fail fast with the command to run rather than a
    # confusing per-episode ValueError deep in stage_rollout.
    for pert in cfg.perturbations:
        suite = f"{cfg.benchmark}_{pert}"
        if suite not in adapters.available_benchmarks():
            raise KeyError(f"{suite!r} not registered in adapters — add it to "
                           f"LiberoAdapter's @register_benchmark in adapters.py")
        bench = adapters.get_benchmark(suite)
        for tid in cfg.tasks:
            n_ep = bench.num_episodes(tid)
            if n_ep < cfg.ep_end:
                raise RuntimeError(
                    f"{suite} task {tid} has only {n_ep} init states but ep_end="
                    f"{cfg.ep_end}. Generate the 100-state .init first:\n"
                    f"  MUJOCO_GL=egl python -m harnesspai.evolution.stages.capability."
                    f"python -m harnesspai.envs.libero.init_states --suite {suite}")

    log.info("=== perturb: benchmark=%s perturbations=%s tasks=%s ep[%d,%d) ===",
             cfg.benchmark, cfg.perturbations, cfg.tasks, cfg.ep_start, cfg.ep_end)
    report: dict[str, dict] = {}
    for pert in cfg.perturbations:
        suite = f"{cfg.benchmark}_{pert}"
        log.info("--- perturbation: %s (%s) ---", pert, suite)
        results_dir = _rollout_perturbation(cfg, pert)
        out_dir = Path(cfg.delivery_dir) / f"{pert}_test"
        report[pert] = _aggregate_perturbation(
            results_dir, out_dir, suite, pert, cfg,
            base_results if base_results.is_dir() else None)
        log.info("--- %s: mean %.1f%% ---", pert,
                 report[pert]["mean_success_rate"] * 100)
    return report


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _parse_tasks(s: str) -> list[int]:
    tasks: list[int] = []
    for part in s.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            tasks.extend(range(int(a), int(b) + 1))
        elif part:
            tasks.append(int(part))
    return tasks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="harnesspai.evolution.stages.capability.perturb",
        description="Pure VLA eval under LIBERO-PRO SWAP/TASK perturbations "
                    "(no prompt extraction / graph split). Prerequisite: run "
                    "`python -m harnesspai.envs.libero.init_states --suite <base>_swap|_task` first.")
    ap.add_argument("--benchmark", default="libero_10",
                    help="BASE libero suite (libero_10/object/goal/spatial); "
                         "perturbed suite is formed as <base>_<pert>")
    ap.add_argument("--perturbations", default="swap,task",
                    help="comma list of perturbation suffixes (default 'swap,task')")
    ap.add_argument("--tasks", default="0-9", help="task ids, e.g. '0-9' or '0,2,5'")
    ap.add_argument("--ep-start", type=int, default=EP_START)
    ap.add_argument("--ep-end", type=int, default=EP_END, help="exclusive")
    ap.add_argument("--policy", default="pi05",
                    help=f"one of {adapters.available_policies()}")
    ap.add_argument("--host", default=services.host())
    ap.add_argument("--port", type=int, default=services.get("pi05").port(0))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-parallel", type=int, default=5)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--delivery-dir", default=None,
                    help="default: auto runs/<bench>/<suite>/1_capability")
    ap.add_argument("--force", action="store_true", help="rerun every episode")
    args = ap.parse_args(argv)

    cfg = PerturbConfig(
        benchmark=args.benchmark,
        perturbations=[p.strip() for p in args.perturbations.split(",") if p.strip()],
        tasks=_parse_tasks(args.tasks),
        ep_start=args.ep_start, ep_end=args.ep_end,
        policy=args.policy, host=args.host, port=args.port, seed=args.seed,
        max_parallel=args.max_parallel, save_video=not args.no_video,
        delivery_dir=args.delivery_dir, force=args.force)
    report = run(cfg)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
