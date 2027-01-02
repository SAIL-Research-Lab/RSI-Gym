"""Stage B: read the per-task rollout JSONL, compute each task's success rate,
and split EVERY task's instruction into scoped sub-prompts via the node policy +
graph. Each sub-prompt carries a reliability = its parent task's success rate
(the sub-prompts are not rolled out individually; they inherit the whole-task
rate as a "is this prompt reliable?" signal).

Reads ``<results-dir>/task<id>/results.jsonl`` (written by ``eval_rollout``),
computes success over ep 50–70, splits the instruction (Codex by default,
deterministic rule fallback), and writes into the delivery directory:
  * ``task<id>_eval.json``  — per task: rate + split_prompts (each with reliability)
  * ``_summary.json``       — machine-readable roll-up
  * ``REPORT.md``           — human-readable markdown: every extracted prompt with
                              its success rate, sorted high→low. THIS is where you
                              read the prompts.

No threshold, no skipping: every task is split.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

from harnesspai.i18n import t
from harnesspai.evolution.stages.capability import graph_split, paths
from harnesspai.evolution.stages.capability.node_policy import GRAPH_DIR, load_policy

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("capability.aggregate")

EP_START, EP_END = 50, 70
# Reliability buckets for the markdown report (a prompt inherits its task's rate).
RELIABLE_HI = 0.9   # ≥ this → high (reliable)
RELIABLE_MID = 0.7  # ≥ this → medium; below → low


def _read_results(results_dir: Path, task_id: int) -> list[dict]:
    """Read + de-dup a task's JSONL (last record per episode wins)."""
    path = paths.results_jsonl(results_dir, task_id)
    if not path.is_file():
        return []
    by_ep: dict[int, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        by_ep[int(rec["episode"])] = rec
    return [by_ep[e] for e in sorted(by_ep)]


def aggregate_task(task_id: int, records: list[dict], suite: str) -> dict:
    """Success rate over the ep-50–70 window (records outside it are ignored)."""
    window = [r for r in records if EP_START <= int(r["episode"]) < EP_END]
    n = len(window)
    successes = sum(1 for r in window if r.get("success"))
    rate = successes / n if n else 0.0
    task_lang = next((r.get("task") for r in window if r.get("task")), None)
    return {
        "task_id": task_id,
        "task": task_lang,
        "suite": suite,
        "episodes": {"start": EP_START, "end": EP_END, "n": n},
        "success_rate": round(rate, 4),
        "successes": successes,
    }


async def _split_for(task_id: int, task_lang: str, policy: dict,
                     backend: str, model: str | None, graph_dir: Path) -> list[str]:
    graph = graph_split.load_graph(task_id, graph_dir)
    lang = task_lang or graph.get("task", "")
    if backend == "rule":
        return graph_split.split_rule_based(graph, policy)
    try:
        return await graph_split.split_via_sdk(lang, graph, policy, model=model)
    except Exception as exc:  # SDK hiccup → fall back to the rule baseline
        log.warning("task %d SDK split failed (%s); using rule fallback", task_id, exc)
        return graph_split.split_rule_based(graph, policy)


def _reliability(rate: float) -> str:
    """Stored value (JSON, and the writer prompt) — always English."""
    if rate >= RELIABLE_HI:
        return "high"
    if rate >= RELIABLE_MID:
        return "medium"
    return "low"


_RELIABILITY_ZH = {"high": "高", "medium": "中", "low": "低"}


def _reliability_label(rate: float) -> str:
    """Reliability as shown in REPORT.md (follows the output language)."""
    r = _reliability(rate)
    return t(_RELIABILITY_ZH[r], r)


def _write_report_md(out_dir: Path, suite: str, evals: list[dict],
                     overall: dict) -> Path:
    """Human-readable markdown: every extracted prompt + its reliability, plus a
    flat prompt table sorted high→low success rate. This is the file to read."""
    lines: list[str] = []
    n_ep = EP_END - EP_START
    mean = overall['mean_success_rate'] * 100
    n_res = overall['n_tasks_with_results']
    hi, mid = int(RELIABLE_HI * 100), int(RELIABLE_MID * 100)
    lines.append(t(f"# VLA 能力评测 — {suite}\n", f"# VLA capability evaluation — {suite}\n"))
    lines.append(t(f"- 场景窗口: episode [{EP_START}, {EP_END}) (每任务 {n_ep} 个)",
                   f"- scene window: episodes [{EP_START}, {EP_END}) ({n_ep} per task)"))
    lines.append(t(f"- 任务平均成功率: **{mean:.1f}%** ({n_res} 个任务有结果)",
                   f"- mean task success rate: **{mean:.1f}%** ({n_res} tasks with results)"))
    lines.append(t(f"- 可靠度分档: 高 ≥ {hi}% · 中 ≥ {mid}% · 低 < {mid}%\n",
                   f"- reliability bands: high ≥ {hi}% · medium ≥ {mid}% · low < {mid}%\n"))

    # --- table 1: whole-task success rate per task ---
    lines.append(t("## 一、各任务整任务成功率\n", "## 1. Whole-task success rate per task\n"))
    lines.append(t("| 任务 | 原始指令 | 成功/总数 | 成功率 | 可靠度 |",
                   "| task | original instruction | successes/total | success rate | reliability |"))
    lines.append("|---|---|---|---|---|")
    for ev in sorted(evals, key=lambda e: e["success_rate"], reverse=True):
        r = ev["success_rate"]
        lines.append(f"| task{ev['task_id']} | {ev['task'] or '—'} | "
                     f"{ev['successes']}/{ev['episodes']['n']} | "
                     f"{r*100:.0f}% | {_reliability_label(r)} |")

    # --- table 2: every extracted sub-prompt (inherits its task's rate), high → low ---
    lines.append(t("\n## 二、提取出的子 prompt(按成功率高→低)\n",
                   "\n## 2. Extracted sub-prompts (by success rate, high → low)\n"))
    lines.append(t("> 子 prompt 继承所属任务的整任务成功率,作为该 prompt 是否可靠的信号"
                   "(未单独 rollout)。\n",
                   "> Each sub-prompt inherits its task's whole-task success rate as its "
                   "reliability signal (not rolled out on its own).\n"))
    lines.append(t("| 子 prompt | 来自任务 | 任务成功率 | 可靠度 |",
                   "| sub-prompt | from task | task success rate | reliability |"))
    lines.append("|---|---|---|---|")
    flat: list[tuple[str, int, float]] = []
    for ev in evals:
        for p in (ev.get("split_prompts") or []):
            flat.append((p, ev["task_id"], ev["success_rate"]))
    for prompt, tid, rate in sorted(flat, key=lambda x: x[2], reverse=True):
        lines.append(f"| {prompt} | task{tid} | {rate*100:.0f}% | "
                     f"{_reliability_label(rate)} |")

    # --- per-task split detail (graph order) ---
    lines.append(t("\n## 三、各任务切分明细(graph 自然顺序)\n",
                   "\n## 3. Per-task split (graph order)\n"))
    for ev in sorted(evals, key=lambda e: e["task_id"]):
        r = ev["success_rate"]
        lines.append(f"### task{ev['task_id']} — {ev['task'] or '—'}  "
                     f"({r*100:.0f}%, {_reliability_label(r)})")
        prompts = ev.get("split_prompts") or []
        if prompts:
            for i, p in enumerate(prompts, 1):
                lines.append(f"{i}. {p}")
        else:
            lines.append(t("_(无切分结果)_", "_(no split result)_"))
        lines.append("")

    path = out_dir / "REPORT.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


async def run(results_dir: Path, out_dir: Path, *, suite: str = "libero_10",
              graph_dir: Path | None = None, backend: str = "sdk",
              model: str | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    graph_dir = graph_dir or GRAPH_DIR
    policy = load_policy(graph_dir)
    # Number of tasks = number of graphs in the library (not hard-coded to 10).
    num_tasks = len(sorted(graph_dir.glob("task*.json")))

    summary: dict[int, dict] = {}
    evals: list[dict] = []
    for task_id in range(num_tasks):
        records = _read_results(results_dir, task_id)
        ev = aggregate_task(task_id, records, suite)

        # No threshold: split EVERY task that has a graph. Each prompt carries the
        # task's success rate as its reliability signal.
        if ev["episodes"]["n"] == 0:
            ev["split_status"] = "no_results"
        else:
            ev["split_status"] = "split"
        prompts = await _split_for(task_id, ev["task"], policy, backend, model, graph_dir)
        rate = ev["success_rate"]
        ev["split_prompts"] = prompts
        ev["prompt_reliability"] = [
            {"prompt": p, "success_rate": rate, "reliability": _reliability(rate)}
            for p in prompts
        ]

        (out_dir / f"task{task_id}_eval.json").write_text(
            json.dumps(ev, indent=2, ensure_ascii=False), encoding="utf-8")
        evals.append(ev)
        summary[task_id] = {
            "task": ev["task"],
            "success_rate": ev["success_rate"],
            "successes": ev["successes"],
            "n": ev["episodes"]["n"],
            "reliability": _reliability(ev["success_rate"]),
            "n_split_prompts": len(prompts),
        }
        log.info("task %d: %.1f%% (%d/%d) split=%d prompts",
                 task_id, ev["success_rate"] * 100, ev["successes"],
                 ev["episodes"]["n"], len(prompts))

    rates = [s["success_rate"] for s in summary.values() if s["n"] > 0]
    overall = {
        "suite": suite,
        "episodes": {"start": EP_START, "end": EP_END},
        "per_task": summary,
        "mean_success_rate": round(sum(rates) / len(rates), 4) if rates else 0.0,
        "n_tasks_with_results": len(rates),
    }
    (out_dir / "_summary.json").write_text(
        json.dumps(overall, indent=2, ensure_ascii=False), encoding="utf-8")
    report = _write_report_md(out_dir, suite, evals, overall)
    log.info("wrote %d task_eval.json + _summary.json + %s to %s",
             num_tasks, report.name, out_dir)
    return overall


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="harnesspai.evolution.stages.capability.aggregate",
                                 description="Aggregate rollout success + split EVERY task's "
                                             "prompt (each sub-prompt inherits its task's "
                                             "success rate as a reliability signal); writes REPORT.md")
    ap.add_argument("--results-dir", default="logs/capability")
    ap.add_argument("--out-dir",
                    default=None,
                    help="default: runs/libero/<benchmark>/1_capability")
    ap.add_argument("--suite", default="libero_10", help="benchmark suite label")
    ap.add_argument("--graph-dir", default=None,
                    help="graph library dir (default: libero/libero_10)")
    ap.add_argument("--split-backend", choices=("sdk", "rule"), default="sdk")
    ap.add_argument("--model", default=None, help="override Codex model for split")
    args = ap.parse_args(argv)

    graph_dir = Path(args.graph_dir) if args.graph_dir else None
    from harnesspai import layout
    out_dir = Path(args.out_dir) if args.out_dir else layout.stage_dir(args.suite, "capability")
    asyncio.run(run(Path(args.results_dir), out_dir,
                    suite=args.suite, graph_dir=graph_dir,
                    backend=args.split_backend, model=args.model))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
