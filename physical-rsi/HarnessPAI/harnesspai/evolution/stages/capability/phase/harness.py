"""Orchestrator for the VLA capability phase evaluation.

Per task, this picks the best environment (highest-success scene_slot), samples
success + failure rollout videos, traces each video onto the task's graph
phases (Gemini, via codex or directly), and aggregates the traces into a
per-phase verdict — ``good`` (VLA handles it, no code) / ``needs_code`` (VLA
poor, code should take over) / ``mixed``. Writes a per-task JSON and a
``phase_report.md`` + ``phase_summary.json`` that highlight the poor phases.

Discovery is self-contained: it parses each task's ``base_test/taskN/results.jsonl``
and computes the best env itself, so it reproduces
``composite_seen_best_env.md`` without depending on it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from harnesspai.i18n import t
from harnesspai.agents.codex import run_codex
from harnesspai.evolution.stages.capability.phase.prompts import ORCH_PROMPT, TOOL_GUIDE, VERDICT_SCHEMA

from harnesspai.agents.vlm import ensure_api_key


# --------------------------------------------------------------------------- #
# discovery
# --------------------------------------------------------------------------- #
def _read_results(task_dir: Path) -> list[dict[str, Any]]:
    """Read base_test/taskN/results.jsonl into a list of row dicts."""
    rl = task_dir / "results.jsonl"
    if not rl.is_file():
        return []
    rows = []
    for line in rl.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _pick_best_env(rows: list[dict[str, Any]]) -> tuple[int, float]:
    """Return (env_idx, success_rate) for the best scene_slot.

    Best = highest success rate; tie → lowest env_idx. scene_slot == env_idx in
    this data, so we key by env_idx.
    """
    by_env: dict[int, list[bool]] = {}
    for r in rows:
        env = int(r.get("env_idx", r.get("scene_slot", 0)))
        by_env.setdefault(env, []).append(bool(r.get("success", False)))
    best_env, best_rate = -1, -1.0
    for env in sorted(by_env):
        wins = sum(1 for x in by_env[env] if x)
        rate = wins / len(by_env[env])
        if rate > best_rate:
            best_env, best_rate = env, rate
    return best_env, best_rate


def _videos_for_env(rows: list[dict[str, Any]], env: int, task_dir: Path,
                    task_name: str) -> tuple[list[Path], list[Path]]:
    """Return (success_videos, failure_videos) for one env_idx."""
    succ: list[Path] = []
    fail: list[Path] = []
    for r in rows:
        if int(r.get("env_idx", r.get("scene_slot", -1))) != env:
            continue
        vid = r.get("video")
        if not vid:
            continue
        p = task_dir / vid
        if not p.is_file():
            continue
        (succ if r.get("success") else fail).append(p)
    succ.sort(); fail.sort()
    return succ, fail


def _sample(paths: list[Path], n: int) -> list[Path]:
    """Evenly-spaced n paths (or all if fewer). Deterministic."""
    if n <= 0 or not paths:
        return []
    if len(paths) <= n:
        return list(paths)
    if n == 1:
        return [paths[len(paths) // 2]]
    idx = [round(i * (len(paths) - 1) / (n - 1)) for i in range(n)]
    # de-dup adjacent duplicates from rounding
    seen: set[int] = set()
    out: list[Path] = []
    for i in idx:
        if i in seen:
            i = min(len(paths) - 1, i + 1)
        seen.add(i)
        out.append(paths[i])
    return out


def discover_tasks(
    eval_dir: str | Path,
    graph_dir: str | Path,
    *,
    group: str | None = None,
    tasks: list[int] | None = None,
    n_success: int = 3,
    n_failure: int = 3,
) -> list[dict[str, Any]]:
    """Return [{task_id, task_name, group, best_env, best_env_rate, graph_path,
    phases, success_videos, failure_videos}] for each task in ``group``."""
    eval_dir = Path(eval_dir)
    graph_dir = Path(graph_dir)
    base = eval_dir / "base_test"
    out: list[dict[str, Any]] = []
    if not base.is_dir():
        print(f"[warn] no base_test under {eval_dir}", flush=True)
        return out
    # discover task ids from results.jsonl dirs (not just dir names — filter by group)
    task_ids: list[int] = []
    for d in sorted(base.glob("task*")):
        m = re.match(r"task(\d+)$", d.name)
        if m:
            task_ids.append(int(m.group(1)))
    if tasks is not None:
        task_ids = [t for t in task_ids if t in tasks]
    for tid in task_ids:
        rows = _read_results(base / f"task{tid}")
        if not rows:
            continue
        if group is not None and rows[0].get("group") != group:
            continue
        task_name = rows[0].get("task") or rows[0].get("task_name") or ""
        # graph keyed by task name (named-task benchmarks) or by task<N>.json (LIBERO)
        graph_path = graph_dir / f"{task_name}.json"
        if not graph_path.is_file():
            graph_path = graph_dir / f"task{tid}.json"
        if not graph_path.is_file():
            print(f"[warn] task{tid} ({task_name}): graph not found {graph_path}",
                  flush=True)
            continue
        best_env, best_rate = _pick_best_env(rows)
        succ, fail = _videos_for_env(rows, best_env, base / f"task{tid}", task_name)
        graph = json.loads(graph_path.read_text(encoding="utf-8"))
        from harnesspai.evolution.stages.capability.phase.tools import load_action_phases
        phases = load_action_phases(graph)
        out.append({
            "task_id": tid, "task_name": task_name, "group": group,
            "best_env": best_env, "best_env_rate": best_rate,
            "graph_path": str(graph_path), "phases": phases,
            "success_videos": _sample(succ, n_success),
            "failure_videos": _sample(fail, n_failure),
            "n_success_total": len(succ), "n_failure_total": len(fail),
        })
    out.sort(key=lambda t: t["task_id"])
    return out


# --------------------------------------------------------------------------- #
# deterministic aggregation (shared by direct mode + codex fallback)
# --------------------------------------------------------------------------- #
def _status_of(trace: dict[str, Any], node: str) -> str:
    for p in trace.get("phase_status", []):
        if str(p.get("node")) == node:
            return str(p.get("status", "not_reached")).lower()
    return "not_reached"


def _evidence_for(traces: list[dict[str, Any]], node: str) -> str:
    evs: list[str] = []
    for t in traces:
        for p in t.get("phase_status", []):
            if str(p.get("node")) == node and p.get("evidence"):
                ev = str(p["evidence"]).strip()
                if ev not in evs:
                    evs.append(ev)
    if not evs:
        return ""
    return "; ".join(evs)[: 220]


def aggregate_verdicts(
    traces: list[dict[str, Any]],
    phases: list[dict[str, str]],
) -> list[dict[str, Any]]:
    """Aggregate per-phase status across traces into verdict dicts.

    verdict: "needs_code" if fail_point_rate>=0.5 (dominant blocker) OR the
    VLA actually attempted-and-failed here while rarely completing it
    (n_failed>0 and completion_rate<0.3); "good" if fail_point_rate==0 and
    completion_rate>=0.7; else "mixed". A purely "not_reached" phase (blocked
    upstream, never attempted — n_failed==0) is "mixed"/indeterminate, NOT
    needs_code — the VLA never got the chance to fail it.
    """
    n_total = len(traces)
    n_failure = sum(1 for t in traces if t.get("outcome") == "failure")
    out: list[dict[str, Any]] = []
    for ph in phases:
        node = ph["node"]
        tally = {"done": 0, "partial": 0, "failed": 0, "not_reached": 0}
        n_fail_point = 0
        for t in traces:
            tally[_status_of(t, node)] = tally.get(_status_of(t, node), 0) + 1
            if str(t.get("failed_at")) == node:
                n_fail_point += 1
        comp = tally["done"] / n_total if n_total else 0.0
        fpr = (n_fail_point / n_failure) if n_failure else 0.0
        if fpr >= 0.5 or (tally["failed"] > 0 and n_total and comp < 0.3):
            verdict = "needs_code"
        elif fpr == 0.0 and comp >= 0.7:
            verdict = "good"
        else:
            verdict = "mixed"
        out.append({
            "node": node, "label": ph["label"],
            "verdict": verdict, "needs_code": verdict == "needs_code",
            "n_done": tally["done"], "n_partial": tally["partial"],
            "n_failed": tally["failed"], "n_not_reached": tally["not_reached"],
            "n_total": n_total,
            "completion_rate": round(comp, 3),
            "fail_point_rate": round(fpr, 3),
            "evidence": _evidence_for(traces, node),
        })
    return out


# --------------------------------------------------------------------------- #
# direct mode: call phase_trace in-process (no codex)
# --------------------------------------------------------------------------- #
def _trace_one(video: Path, graph_path: str, outcome: str,
               max_frames: int) -> dict[str, Any] | None:
    from harnesspai.evolution.stages.capability.phase.tools import phase_trace
    try:
        return phase_trace(video, graph_path, outcome, max_frames=max_frames)
    except Exception as e:  # noqa: BLE001
        print(f"  [trace] FAILED {video.name}: {e}", flush=True)
        return None


def run_task_direct(task: dict[str, Any], *, max_frames: int = 48,
                    verbose: bool = True, call_delay: float = 3.0) -> dict[str, Any]:
    """Direct (no-codex) mode: call Gemini phase_trace per video, aggregate.

    A small ``call_delay`` spaces calls to dodge the VLM gateway's burst-401
    throttling (the tool also retries transient 401s internally).
    """
    import time
    traces: list[dict[str, Any]] = []
    first = True
    for v in task["success_videos"] + task["failure_videos"]:
        if not first and call_delay > 0:
            time.sleep(call_delay)
        first = False
        outcome = "failure" if "failure" in v.name else "success"
        if verbose:
            print(f"  [trace] task{task['task_id']} {outcome} {v.name}",
                  flush=True)
        t = _trace_one(v, task["graph_path"], outcome, max_frames)
        if t:
            t["video"] = v.name
            traces.append(t)
    pv = aggregate_verdicts(traces, task["phases"])
    return _finalize_verdict(task, traces, pv)


# --------------------------------------------------------------------------- #
# codex mode: launch codex orchestrator
# --------------------------------------------------------------------------- #
def _parse_json_from_text(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    cand = fenced.group(1) if fenced else None
    if not cand:
        s, e = text.find("{"), text.rfind("}")
        if 0 <= s < e:
            cand = text[s:e + 1]
    if not cand:
        return None
    try:
        obj = json.loads(cand)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def run_task_codex(task: dict[str, Any], *, out_dir: Path,
                   codex_sandbox: str = "danger-full-access",
                   codex_model: str | None = None,
                   timeout_s: float = 1500.0,
                   verbose: bool = True) -> dict[str, Any] | None:
    """Codex-orchestrated mode: codex calls phase-trace, writes phase_verdict.json."""
    ensure_api_key()
    python = sys.executable
    work_dir = out_dir / f"task{task['task_id']}" / "work"
    work_dir.mkdir(parents=True, exist_ok=True)

    succ = "\n".join(f"  - {Path(v).resolve()}" for v in task["success_videos"]) or "  (none)"
    fail = "\n".join(f"  - {Path(v).resolve()}" for v in task["failure_videos"]) or "  (none)"
    tool_guide = TOOL_GUIDE.format(python=python)
    prompt = ORCH_PROMPT.format(
        task=task.get("task_name", ""), task_id=task["task_id"],
        task_name=task["task_name"], best_env=task["best_env"],
        best_env_rate=task["best_env_rate"],
        graph_path=str(Path(task["graph_path"]).resolve()),
        success_videos=succ, failure_videos=fail,
        tool_guide=tool_guide, schema=VERDICT_SCHEMA,
    )

    print(f"[task{task['task_id']}] launching codex "
          f"({len(task['success_videos'])}s + {len(task['failure_videos'])}f)...",
          flush=True)
    res = asyncio.run(run_codex(
        prompt, cwd=work_dir, model=codex_model, sandbox=codex_sandbox,
        ephemeral=False, prompt_first=False, timeout_s=timeout_s,
        verbose=verbose,
        add_dirs=[str(Path(task["graph_path"]).resolve().parent)],
    ))

    if not res.get("ok"):
        print(f"[task{task['task_id']}] codex did not complete ok "
              f"(exit={res.get('returncode')}); stderr tail: "
              f"{(res.get('stderr') or '')[-400:]}", flush=True)
        # fall back to parsing last_text, else None
    verdict_path = work_dir / "phase_verdict.json"
    obj: dict[str, Any] | None = None
    if verdict_path.is_file():
        try:
            obj = json.loads(verdict_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            print(f"[task{task['task_id']}] phase_verdict.json unparseable: {e}",
                  flush=True)
    if obj is None:
        obj = _parse_json_from_text(res.get("last_text", ""))
    if obj is None:
        print(f"[task{task['task_id']}] no phase_verdict.json and no JSON in reply",
              flush=True)
        return None

    traces = obj.get("traces", [])
    pv = obj.get("phase_verdicts")
    # canonicalize: if codex omitted/malformed verdicts, re-aggregate from traces
    if not pv or not isinstance(pv, list) or len(pv) != len(task["phases"]):
        pv = aggregate_verdicts(traces, task["phases"])
        obj["phase_verdicts"] = pv
    needs = [p["node"] for p in pv if p.get("verdict") == "needs_code"]
    good = [p["node"] for p in pv if p.get("verdict") == "good"]
    obj.setdefault("needs_code_phases", needs)
    obj.setdefault("good_phases", good)
    return _finalize_verdict(task, traces, pv, obj)


def _finalize_verdict(task: dict[str, Any], traces: list[dict[str, Any]],
                      phase_verdicts: list[dict[str, Any]],
                      base: dict[str, Any] | None = None) -> dict[str, Any]:
    """Stamp task metadata + write the per-task JSON."""
    obj = dict(base) if base else {}
    obj.update({
        "task_id": task["task_id"], "task_name": task["task_name"],
        "group": task["group"], "best_env": task["best_env"],
        "best_env_rate": round(task["best_env_rate"], 3),
        "n_sampled": {"success": len(task["success_videos"]),
                      "failure": len(task["failure_videos"])},
        "n_total_best_env": {"success": task["n_success_total"],
                             "failure": task["n_failure_total"]},
        "traces": traces, "phase_verdicts": phase_verdicts,
        "needs_code_phases": [p["node"] for p in phase_verdicts
                              if p.get("verdict") == "needs_code"],
        "good_phases": [p["node"] for p in phase_verdicts
                        if p.get("verdict") == "good"],
    })
    return obj


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def _write_report(results: list[dict[str, Any]], out_dir: Path,
                  eval_dir: Path) -> None:
    """Write phase_summary.json + phase_report.md highlighting poor phases."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "phase_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        t("# VLA 能力分环节评测", "# VLA capability per phase"), "",
        t(f"> 输入: `{eval_dir}`  ·  每任务取最佳环境(scene_slot)的成功+失败 rollout 视频",
          f"> input: `{eval_dir}`  ·  per task, success + failure rollout videos from the best "
          "environment (scene_slot)"),
        t("> 方法: Gemini 逐视频 trace 到任务 graph 的动作环节, 聚合得 per-phase 判定",
          "> method: Gemini traces each video onto the task graph's action phases; aggregated "
          "into a per-phase verdict"),
        t("> 判定: **needs_code**=VLA做不好需代码接管 · **good**=VLA做得好不需代码 · **mixed**=介于其间",
          "> verdict: **needs_code** = VLA does poorly, code takes over · **good** = VLA does "
          "well, no code · **mixed** = in between"),
        t(f"> 评测任务数: {len(results)}", f"> tasks evaluated: {len(results)}"), "",
    ]
    # lead with the poor phases (the user's question: where does the VLA do poorly)
    needs_all = []
    for r in results:
        pv = {p["node"]: p for p in r.get("phase_verdicts", [])}
        for p in r.get("phase_verdicts", []):
            if p.get("verdict") == "needs_code":
                needs_all.append((r["task_id"], r["task_name"], p))
    lines += [
        t("## 一、VLA 做不好的环节(需要代码接管)", "## 1. Phases the VLA does poorly (code takes over)"), "",
        t("| task | 任务 | 环节 | label | fail_point_rate | completion | 证据 |",
          "| task | task name | phase | label | fail_point_rate | completion | evidence |"),
        "|---:|---|---|---|---:|---:|---|",
    ]
    if needs_all:
        for tid, name, p in needs_all:
            lines.append(
                f"| {tid} | {name} | {p['node']} | {p['label']} | "
                f"{p.get('fail_point_rate', 0):.0%} | "
                f"{p.get('completion_rate', 0):.0%} | {p.get('evidence','')} |")
    else:
        lines.append(t("| — | (无) | | | | | |", "| — | (none) | | | | | |"))
    lines += ["", t("## 二、VLA 做得好的环节(不需代码)", "## 2. Phases the VLA does well (no code)"), "",
              t("| task | 任务 | 环节 | label | completion | 证据 |",
                "| task | task name | phase | label | completion | evidence |"),
              "|---:|---|---|---|---:|---|"]
    good_rows = [(r["task_id"], r["task_name"], p)
                 for r in results for p in r.get("phase_verdicts", [])
                 if p.get("verdict") == "good"]
    if good_rows:
        for tid, name, p in good_rows:
            lines.append(f"| {tid} | {name} | {p['node']} | {p['label']} | "
                         f"{p.get('completion_rate',0):.0%} | {p.get('evidence','')} |")
    else:
        lines.append(t("| — | (无) | | | | |", "| — | (none) | | | | |"))

    lines += ["", t("## 三、逐任务全环节明细", "## 3. All phases per task"), "",
              t("| task | 任务 | 最佳env | env率 | 环节链 (✓good / ✗needs_code / ~mixed) |",
                "| task | task name | best env | env rate | phase chain (✓good / ✗needs_code / ~mixed) |"),
              "|---:|---|---|---:|---|"]
    for r in results:
        chain = []
        for p in r.get("phase_verdicts", []):
            mark = {"good": "✓", "needs_code": "✗", "mixed": "~"}.get(
                p.get("verdict"), "?")
            chain.append(f"{p['node']}({p['label']}){mark}")
        lines.append(f"| {r['task_id']} | {r['task_name']} | env{r['best_env']:02d} | "
                     f"{r.get('best_env_rate',0):.0%} | {' '.join(chain)} |")
    lines.append("")
    (out_dir / "phase_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[report] wrote {out_dir / 'phase_report.md'}", flush=True)
    print(f"[report] wrote {out_dir / 'phase_summary.json'}", flush=True)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m harnesspai.evolution.stages.capability.phase",
        description="Per-graph-phase VLA capability eval: which phases the VLA "
                    "handles (no code) vs does poorly (needs code).")
    ap.add_argument("--eval-dir", required=True,
                    help="capability dir with base_test/taskN/ "
                         "(e.g. runs/libero/libero_object/1_capability)")
    ap.add_argument("--graph-dir", required=True,
                    help="graph library dir (e.g. harnesspai/memory/graph/data/libero/libero_object)")
    ap.add_argument("--group", default=None,
                    help="results.jsonl 'group' to filter (default: no filter)")
    ap.add_argument("--task-id", type=int, default=None, action="append",
                    help="restrict to one task id (repeatable); default all in group")
    ap.add_argument("--n-success", type=int, default=3,
                    help="success videos to sample per task (best env)")
    ap.add_argument("--n-failure", type=int, default=3,
                    help="failure videos to sample per task (best env)")
    ap.add_argument("--max-frames", type=int, default=48,
                    help="max frames sent to Gemini per video")
    ap.add_argument("--mode", choices=["codex", "direct"], default="codex",
                    help="codex = codex orchestrates Gemini (default); "
                         "direct = harness calls Gemini in-process (no codex)")
    ap.add_argument("--codex-sandbox", default="danger-full-access",
                    choices=["workspace-write", "danger-full-access"],
                    help="danger-full-access required: tool subprocesses reach "
                         "the Gemini gateway (DNS), which workspace-write blocks.")
    ap.add_argument("--codex-model", default=None)
    ap.add_argument("--timeout", type=float, default=1500.0)
    ap.add_argument("--out-dir", default=None,
                    help="output dir (default: <eval-dir>/phase_capability)")
    ap.add_argument("--force", action="store_true",
                    help="overwrite existing per-task results")
    ap.add_argument("--verbose", action="store_true", default=True)
    args = ap.parse_args(argv)

    ensure_api_key()
    eval_dir = Path(args.eval_dir)
    graph_dir = Path(args.graph_dir)
    out_dir = Path(args.out_dir) if args.out_dir else eval_dir / "phase_capability"
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = (args.task_id if args.task_id else None)
    items = discover_tasks(
        eval_dir, graph_dir, group=args.group, tasks=tasks,
        n_success=args.n_success, n_failure=args.n_failure)
    if not items:
        print(f"[warn] no tasks discovered in {eval_dir} (group={args.group})",
              flush=True)
        return 1
    print(f"[discover] {len(items)} task(s): "
          + ", ".join(f"task{t['task_id']}({t['task_name']}/env{t['best_env']:02d}"
                      f"-{t['best_env_rate']:.0%})" for t in items), flush=True)

    results: list[dict[str, Any]] = []
    for t in items:
        per_task_path = out_dir / f"task{t['task_id']}.json"
        if per_task_path.is_file() and not args.force:
            print(f"[task{t['task_id']}] cached ({per_task_path.name}); use --force to redo",
                  flush=True)
            results.append(json.loads(per_task_path.read_text(encoding="utf-8")))
            continue
        try:
            if args.mode == "codex":
                r = run_task_codex(t, out_dir=out_dir,
                                   codex_sandbox=args.codex_sandbox,
                                   codex_model=args.codex_model,
                                   timeout_s=args.timeout, verbose=args.verbose)
            else:
                r = run_task_direct(t, max_frames=args.max_frames,
                                    verbose=args.verbose)
        except Exception as e:  # noqa: BLE001
            print(f"[task{t['task_id']}] crashed: {e}", flush=True)
            r = None
        if r is None:
            print(f"[task{t['task_id']}] no verdict produced", flush=True)
            continue
        per_task_path.write_text(
            json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[task{t['task_id']}] wrote {per_task_path}  "
              f"needs_code={r.get('needs_code_phases', [])} "
              f"good={r.get('good_phases', [])}", flush=True)
        results.append(r)

    _write_report(results, out_dir, eval_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
