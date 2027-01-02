"""Orchestrator: discover success videos, launch codex, post-process.

``discover_tasks`` reads ``taskN_eval.json`` + globs ``base_test/taskN/epM/success.mp4``
from a harness eval dir. ``run_task`` extracts keyframes, writes a work dir +
tool guide, and launches codex (workspace-write) as the agentic annotator.
After codex writes ``annotation.json``, the harness renders an overlay PNG
(noun points/boxes + relation landmark boxes) and copies the result to
``runs/_work/annotate_video/<bench>/taskN.json`` + a ``report.md``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from harnesspai.agents.codex import run_codex
from harnesspai.evolution.stages.graph.annotate.prompts import ORCH_PROMPT, SCHEMA, TOOL_GUIDE

from harnesspai import config, layout

DEFAULT_OUT = config.RUNS_DIR / "_work" / "annotate_video"

# bench -> (eval_dir, suite): the suite's capability-stage rollouts
BENCHES: dict[str, tuple[str, str]] = {
    s: (str(layout.stage_dir(s, "capability")), s)
    for s in ("libero_goal", "libero_object", "libero_spatial", "libero_10")
}

# palette for drawing (R,G,B)
_COLORS = [
    (255, 80, 80), (80, 200, 255), (255, 200, 60), (120, 255, 120),
    (200, 120, 255), (255, 140, 60), (60, 255, 200), (255, 255, 255),
]


# --------------------------------------------------------------------------- #
# discovery
# --------------------------------------------------------------------------- #
def discover_tasks(
    eval_dir: str | Path,
    tasks: list[int] | None = None,
    ep: int | None = None,
) -> list[dict[str, Any]]:
    """Return [{task_id, task, video}] for each task that has a success video.

    Reads ``taskN_eval.json`` for the task prompt; globs success videos under
    ``base_test/taskN/epM/success.mp4`` (migrated layout). If ``ep`` is given,
    requires that ep; otherwise picks the smallest available success ep (ep50
    preferred).
    """
    eval_dir = Path(eval_dir)
    rollouts = eval_dir / "base_test"
    out: list[dict[str, Any]] = None if tasks is None else []
    if tasks is None:
        # default to every taskN_eval.json present
        tasks = sorted(
            int(m.group(1)) for p in eval_dir.glob("task*_eval.json")
            if (m := re.match(r"task(\d+)_eval\.json$", p.name))
        )
    results: list[dict[str, Any]] = []
    for tid in tasks:
        eval_json = eval_dir / f"task{tid}_eval.json"
        if not eval_json.is_file():
            print(f"[warn] task{tid}: {eval_json} missing, skipping", flush=True)
            continue
        meta = json.loads(eval_json.read_text(encoding="utf-8"))
        task = meta.get("task") or meta.get("instruction") or ""
        if not task:
            print(f"[warn] task{tid}: no task prompt in {eval_json.name}", flush=True)
            continue
        if ep is not None:
            cand = [rollouts / f"task{tid}" / f"ep{ep}" / "success.mp4"]
        else:
            cand = sorted(rollouts.glob(f"task{tid}/ep*/success.mp4"))
        cand = [c for c in cand if c.is_file()]
        if not cand:
            print(f"[warn] task{tid}: no success video in {rollouts}", flush=True)
            continue
        # prefer ep50 if present (ep dir name is "ep50")
        preferred = next((c for c in cand if c.parent.name == "ep50"), cand[0])
        results.append({"task_id": tid, "task": task, "video": str(preferred)})
    return results


# --------------------------------------------------------------------------- #
# single task
# --------------------------------------------------------------------------- #
def _extract_keyframes(video: str, out_dir: Path, n: int) -> list[str]:
    """Uniformly sample n keyframes from the video into out_dir; return abs paths."""
    import imageio.v2 as imageio
    import numpy as np
    out_dir.mkdir(parents=True, exist_ok=True)
    reader = imageio.get_reader(str(video))
    total = reader.count_frames()
    k = max(1, min(n, total))
    idx = (np.linspace(0, total - 1, k).astype(int)
           if total > k else list(range(k)))
    paths: list[str] = []
    for i, fi in enumerate(idx):
        frame = reader.get_data(int(fi))
        p = out_dir / f"keyframe_{i:02d}.png"
        Image.fromarray(frame).save(p)
        paths.append(str(p.resolve()))
    reader.close()
    return paths


def _render_overlay(frame_path: str, annotation: dict[str, Any],
                    out_path: Path) -> Path:
    """Draw noun points/boxes + relation landmark boxes onto a frame PNG."""
    base = Image.open(frame_path).convert("RGB")
    draw = ImageDraw.Draw(base)
    nouns = annotation.get("nouns", [])
    for i, n in enumerate(nouns):
        col = _COLORS[i % len(_COLORS)]
        box = n.get("box")
        if box and len(box) == 4:
            x1, y1, x2, y2 = [int(v) for v in box]
            draw.rectangle([x1, y1, x2, y2], outline=col, width=3)
        p = n.get("point")
        if p and len(p) == 2:
            x, y = int(p[0]), int(p[1])
            draw.ellipse([x - 6, y - 6, x + 6, y + 6], fill=col,
                         outline=(255, 255, 255))
        draw.text((4, 4 + i * 16), f"noun: {n.get('name','?')}", fill=col)
    rels = annotation.get("spatial_relations", annotation.get("relations", []))
    for i, r in enumerate(rels):
        col = _COLORS[(i + len(nouns)) % len(_COLORS)]
        lb = r.get("landmark_box")
        if lb and len(lb) == 4:
            x1, y1, x2, y2 = [int(v) for v in lb]
            draw.rectangle([x1, y1, x2, y2], outline=col, width=2)
        op = r.get("obj_point")
        if op and len(op) == 2:
            x, y = int(op[0]), int(op[1])
            draw.line([x - 7, y - 7, x + 7, y + 7], fill=col, width=2)
            draw.line([x - 7, y + 7, x + 7, y - 7], fill=col, width=2)
        label = f"{r.get('obj','?')} {r.get('relation','?')} {r.get('landmark','?')}"
        draw.text((4, base.height - 12 - i * 16), f"rel: {label}", fill=col)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base.save(out_path)
    return out_path


def _parse_annotation_from_text(text: str) -> dict[str, Any] | None:
    """Fallback: extract a JSON object from codex's last_text if no file written."""
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    cand = fenced.group(1) if fenced else None
    if not cand:
        start, end = text.find("{"), text.rfind("}")
        if 0 <= start < end:
            cand = text[start:end + 1]
    if not cand:
        return None
    try:
        obj = json.loads(cand)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def run_task(
    *,
    task_id: int,
    task: str,
    video: str,
    bench: str,
    out_dir: Path,
    suite: str,
    n_keyframes: int = 8,
    codex_sandbox: str = "danger-full-access",
    codex_model: str | None = None,
    timeout_s: float = 900.0,
    verbose: bool = True,
) -> dict[str, Any] | None:
    """Annotate one task's success video with codex as the orchestrator."""
    ensure_api_key()
    python = sys.executable
    work_dir = out_dir / f"task{task_id}" / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    kf_dir = work_dir / "keyframes"

    # 1. keyframes for codex's -i images
    keyframes = _extract_keyframes(video, kf_dir, n_keyframes)

    # 2. build the prompt
    tool_guide = TOOL_GUIDE.format(python=python)
    prompt = ORCH_PROMPT.format(
        task=task, task_id=task_id, video_path=str(Path(video).resolve()),
        tool_guide=tool_guide, schema=SCHEMA,
    )

    # 3. launch codex (agentic, workspace-write so it can run the tools + write)
    print(f"[task{task_id}] launching codex (sandbox={codex_sandbox}, "
          f"{len(keyframes)} keyframes)...", flush=True)
    res = asyncio.run(run_codex(
        prompt,
        cwd=work_dir,
        model=codex_model,
        sandbox=codex_sandbox,
        ephemeral=False,            # keep the session for inspection
        prompt_first=True,          # -i is variadic: prompt must precede images
        timeout_s=timeout_s,
        verbose=verbose,
        extra_args=["-i", *keyframes],
        add_dirs=[str(Path(video).resolve().parent)],
    ))

    if not res.get("ok"):
        print(f"[task{task_id}] codex did not complete ok "
              f"(exit={res.get('returncode')}); stderr tail: "
              f"{(res.get('stderr') or '')[-400:]}", flush=True)
        return None

    # 4. read codex's annotation.json (fallback to parsing last_text)
    ann_path = work_dir / "annotation.json"
    annotation: dict[str, Any] | None = None
    if ann_path.is_file():
        try:
            annotation = json.loads(ann_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            print(f"[task{task_id}] annotation.json unparseable: {e}", flush=True)
    if annotation is None:
        annotation = _parse_annotation_from_text(res.get("last_text", ""))
    if annotation is None:
        print(f"[task{task_id}] no annotation.json and no JSON in codex reply",
              flush=True)
        return None

    # 5. provenance + post-process
    annotation.setdefault("task", task)
    annotation.setdefault("task_id", task_id)
    annotation.setdefault("suite", suite)
    annotation.setdefault("source", "codex_annotated_video")

    # pick the ready frame codex used (from a tool output if recorded, else kf0)
    ready = annotation.get("ready_frame") or str(kf_dir / "keyframe_00.png")
    if not Path(ready).is_file():
        ready = str(kf_dir / "keyframe_00.png")
    overlay_path = out_dir / f"task{task_id}" / f"task{task_id}_overlay.png"
    try:
        _render_overlay(ready, annotation, overlay_path)
        annotation["overlay"] = str(overlay_path.resolve())
    except Exception as e:  # noqa: BLE001
        print(f"[task{task_id}] overlay render failed: {e}", flush=True)

    # 6. write final json
    final_path = out_dir / f"task{task_id}.json"
    final_path.parent.mkdir(parents=True, exist_ok=True)
    final_path.write_text(
        json.dumps(annotation, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[task{task_id}] wrote {final_path}", flush=True)
    return annotation


# --------------------------------------------------------------------------- #
# suite
# --------------------------------------------------------------------------- #
def run_suite(
    *,
    eval_dir: str | Path,
    bench: str,
    out_dir: Path,
    tasks: list[int] | None = None,
    ep: int | None = None,
    suite: str | None = None,
    **kw: Any,
) -> list[dict[str, Any]]:
    """Annotate every task's success video; write a report.md."""
    suite = suite or bench
    out_dir = Path(out_dir) / bench
    out_dir.mkdir(parents=True, exist_ok=True)
    items = discover_tasks(eval_dir, tasks=tasks, ep=ep)
    if not items:
        print(f"[warn] no tasks discovered in {eval_dir}", flush=True)
        return []
    results: list[dict[str, Any]] = []
    for it in items:
        try:
            ann = run_task(
                task_id=it["task_id"], task=it["task"], video=it["video"],
                bench=bench, out_dir=out_dir, suite=suite, **kw)
        except Exception as e:  # noqa: BLE001
            print(f"[task{it['task_id']}] crashed: {e}", flush=True)
            ann = None
        results.append({"task_id": it["task_id"], "task": it["task"],
                        "ok": ann is not None, "annotation": ann})
    _write_report(results, out_dir)
    return results


def _write_report(results: list[dict[str, Any]], out_dir: Path) -> None:
    """Write a report.md summarizing every task's annotation."""
    lines = ["# Codex-annotated video graphs", "",
             "| task | instruction | nouns | relations | action chain |",
             "|---|---|---|---|---|"]
    for r in results:
        a = r.get("annotation") or {}
        nouns = ", ".join(n.get("name", "?") for n in a.get("nouns", []))
        rels = ", ".join(
            f"{x.get('obj','?')} {x.get('relation','?')} {x.get('landmark','?')}"
            for x in a.get("spatial_relations", a.get("relations", [])))
        ag = a.get("action_graph", {})
        chain = " -> ".join(
            n.get("label", n.get("id", "")) for n in ag.get("nodes", []))
        ok = "OK" if r["ok"] else "FAIL"
        lines.append(
            f"| task{r['task_id']} ({ok}) | {r['task']} | {nouns} | {rels} | {chain} |")
    lines.append("")
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[report] wrote {out_dir / 'report.md'}", flush=True)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m harnesspai.evolution.stages.graph.annotate",
        description="Codex-orchestrated noun + spatial-relation annotation of "
                    "LIBERO success rollout videos.",
    )
    p.add_argument("--bench", default="libero_goal", choices=list(BENCHES))
    p.add_argument("--task-id", type=int, default=None,
                   help="annotate a single task (otherwise whole suite)")
    p.add_argument("--ep", type=int, default=None,
                   help="require this episode (otherwise first success, ep50 preferred)")
    p.add_argument("--n-keyframes", type=int, default=8)
    p.add_argument("--codex-sandbox", default="danger-full-access",
                   choices=["workspace-write", "danger-full-access"],
                   help="danger-full-access is required: the tool subprocesses "
                        "reach the Gemini gateway (DNS) + SAM3/Molmo on localhost, "
                        "which workspace-write's network namespace blocks.")
    p.add_argument("--codex-model", default=None)
    p.add_argument("--timeout", type=float, default=900.0)
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    p.add_argument("--verbose", action="store_true", default=True)
    args = p.parse_args(argv)

    if args.bench not in BENCHES:
        print(f"unknown bench {args.bench}; known: {list(BENCHES)}", flush=True)
        return 2
    eval_dir = Path(BENCHES[args.bench][0])
    suite = BENCHES[args.bench][1]
    out_dir = Path(args.out_dir)

    tasks = [args.task_id] if args.task_id is not None else None
    common = dict(
        n_keyframes=args.n_keyframes, codex_sandbox=args.codex_sandbox,
        codex_model=args.codex_model, timeout_s=args.timeout,
        verbose=args.verbose,
    )
    if args.task_id is not None:
        items = discover_tasks(eval_dir, tasks=[args.task_id], ep=args.ep)
        if not items:
            print(f"no success video for task{args.task_id} in {eval_dir}",
                  flush=True)
            return 1
        it = items[0]
        ann = run_task(task_id=it["task_id"], task=it["task"], video=it["video"],
                       bench=args.bench, out_dir=out_dir / args.bench,
                       suite=suite, **common)
        return 0 if ann else 1
    results = run_suite(eval_dir=eval_dir, bench=args.bench, out_dir=out_dir,
                        tasks=tasks, ep=args.ep, suite=suite, **common)
    return 0 if results else 1


if __name__ == "__main__":
    raise SystemExit(main())
