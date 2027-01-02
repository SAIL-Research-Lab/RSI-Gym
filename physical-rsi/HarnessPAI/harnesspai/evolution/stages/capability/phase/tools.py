"""Bash-callable analysis primitive for the VLA capability evaluator.

Invoked by codex as ``<python> -m harnesspai.evolution.stages.capability.phase.tools phase-trace \
--video <mp4> --graph <graph.json> --outcome <success|failure>``. It asks Gemini
(Gemini (configs/models.yaml ``vlm``) on the gpt-style gateway, reusing
:func:`harnesspai.evolution.stages.graph.watch.build_vdm_args`) to watch the rollout
and trace it onto the task's ordered graph phases, returning STRICT JSON to
stdout.

The Gemini gateway key (``API_KEY``) is NOT hardcoded here — the harness sets
it in ``os.environ`` before launching codex (this CLI inherits it), and the
Gemini helpers read it from env.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any


# --------------------------------------------------------------------------- #
# graph helpers
# --------------------------------------------------------------------------- #
def load_action_phases(graph: dict[str, Any]) -> list[dict[str, str]]:
    """Return the ordered manipulation action nodes of a graph.

    Excludes the single ``perceive`` node (id ``p0`` / label ``perceive``) —
    that is a harness/code step, not a VLA action. Each entry is
    ``{"node": "a0", "label": "approach_faucet_handle",
       "post_state": "at_faucet_handle"}``, ordered by the graph's edge chain.
    """
    nodes = {n["id"]: n for n in graph.get("nodes", [])}
    edges = graph.get("edges", [])
    # adjacency: src -> dst (linear chain)
    nxt = {a: b for a, b in edges}
    start = graph.get("start") or (
        edges[0][0] if edges else next(iter(nodes), "")
    )
    # walk the chain from start
    order: list[str] = []
    seen: set[str] = set()
    cur = start
    while cur and cur not in seen:
        seen.add(cur)
        order.append(cur)
        cur = nxt.get(cur)
    # action nodes in chain order, skipping perceive
    out: list[dict[str, str]] = []
    for nid in order:
        n = nodes.get(nid, {})
        if n.get("type") != "action":
            continue
        lab = (n.get("label") or "").lower()
        if lab == "perceive" or nid.startswith("p0"):
            continue
        post_state = ""
        for a, b in edges:
            if a == nid and nodes.get(b, {}).get("type") == "state":
                post_state = nodes.get(b, {}).get("label", "")
                break
        out.append({"node": nid, "label": n.get("label", ""),
                    "post_state": post_state})
    return out


def render_phase_list(phases: list[dict[str, str]]) -> str:
    """Render phases as a numbered list for the Gemini prompt."""
    lines = []
    for i, p in enumerate(phases, 1):
        post = f"  (→ {p['post_state']})" if p.get("post_state") else ""
        lines.append(f"{i}. {p['node']}: {p['label']}{post}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Gemini call (reuses the create_graph video watcher)
# --------------------------------------------------------------------------- #
def _mp4_to_data_url(video_path: str | Path, max_frames: int = 48) -> str:
    """Re-encode an mp4 to a base64 data URL with a bounded frame count.

    Mirrors :func:`harnesspai.evolution.stages.graph.watch._mp4_to_data_url` (kept
    local so this CLI does not import a private name across packages).
    """
    import imageio.v2 as imageio
    import numpy as np
    from harnesspai.agents.vlm import api_keys, encode_video_base64 as _encode_video_base64

    reader = imageio.get_reader(str(video_path))
    total = reader.count_frames()
    if total == 0:
        raise ValueError(f"empty video {video_path}")
    if total > max_frames:
        idx = np.linspace(0, total - 1, max_frames).astype(int)
        frames = [reader.get_data(int(i)) for i in idx]
    else:
        frames = [reader.get_data(i) for i in range(total)]
    reader.close()
    return _encode_video_base64(frames, fps=10)


def _extract_json(text: str) -> dict[str, Any]:
    """Parse the JSON object out of a Gemini response (tolerates fences/prose)."""
    if not text:
        raise ValueError("empty response from gemini")
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    cand = fenced.group(1) if fenced else text
    if not fenced:
        m = re.search(r"\{.*\}", cand, re.DOTALL)
        if m:
            cand = m.group(0)
    obj = json.loads(cand)
    if not isinstance(obj, dict) or "phase_status" not in obj:
        raise ValueError(f"gemini JSON missing 'phase_status': {str(obj)[:300]}")
    return obj


def phase_trace(
    video_path: str | Path,
    graph_path: str | Path,
    outcome: str,
    *,
    max_frames: int = 48,
    vdm_args=None,
    retries: int = 4,
) -> dict[str, Any]:
    """Watch one rollout with Gemini and return the per-phase trace dict.

    Retries on transient gateway 401/timeout — the VLM gateway throttles a
    single key under bursts and (misleadingly) returns ``401 Unauthorized``. On
    each retry we ROTATE to the next candidate API key (all are valid) and back
    off, so a throttled key is bypassed rather than waited out.
    """
    import time
    from harnesspai.agents.vlm import build_vdm_args
    from harnesspai.agents.vlm import query_model

    graph = json.loads(Path(graph_path).read_text(encoding="utf-8"))
    phases = load_action_phases(graph)
    if not phases:
        raise ValueError(f"graph {graph_path} has no action phases")
    task = graph.get("task") or graph.get("task_name") or ""

    data_url = _mp4_to_data_url(video_path, max_frames=max_frames)
    instruction = _build_instruction(task, phases, outcome)
    prompt = [
        {"role": "system", "content": (
            "You analyze robot execution videos and trace them onto a given "
            "manipulation phase list. Return STRICT JSON only, no prose.")},
        {"role": "user", "content": [
            {"type": "text", "text": instruction},
            {"type": "video_url", "video_url": {"url": data_url}},
        ]},
    ]
    keys = api_keys() or [""]
    last_err: Exception | None = None
    for attempt in range(retries):
        key = keys[attempt % len(keys)] if keys else ""
        args = vdm_args or build_vdm_args(
            api_key=key or None, max_tokens=3072, timeout=240.0)
        try:
            out = query_model(args, prompt)
            text = out.get("content", "") if isinstance(out, dict) else str(out)
            return _extract_json(text)
        except Exception as e:  # noqa: BLE001  (incl. HTTPError 401/timeout)
            last_err = e
            msg = str(e)
            transient = any(s in msg for s in
                            ("401", "Unauthorized", "Timeout", "timed out",
                             "Connection", "502", "503", "429", "rate"))
            if not transient or attempt == retries - 1:
                raise RuntimeError(f"gemini phase-trace failed after "
                                   f"{attempt + 1} attempt(s): {e}") from e
            wait = 8 * (attempt + 1)
            print(f"  [trace] transient ({type(e).__name__}: {msg[:60]}); "
                  f"rotate key {attempt % len(keys) + 1}->"
                  f"{(attempt + 1) % len(keys) + 1 if keys else '-'}, "
                  f"retry {attempt + 2}/{retries} in {wait}s",
                  file=sys.stderr, flush=True)
            time.sleep(wait)
    raise RuntimeError(f"gemini phase-trace failed: {last_err}")


def _build_instruction(task: str, phases: list[dict[str, str]], outcome: str) -> str:
    from harnesspai.evolution.stages.capability.phase.prompts import PHASE_TRACE_PROMPT
    return PHASE_TRACE_PROMPT.format(
        task=task, phase_list=render_phase_list(phases), outcome=outcome)


# --------------------------------------------------------------------------- #
# subcommands
# --------------------------------------------------------------------------- #
def cmd_phase_trace(args: argparse.Namespace) -> None:
    out = phase_trace(args.video, args.graph, args.outcome, max_frames=args.max_frames)
    print(json.dumps(out, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m harnesspai.evolution.stages.capability.phase.tools",
        description="Bash-callable analysis primitives for the VLA capability evaluator.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("phase-trace",
                        help="mp4 + graph -> per-phase Gemini trace")
    sp.add_argument("--video", required=True)
    sp.add_argument("--graph", required=True, help="graph json path")
    sp.add_argument("--outcome", required=True, choices=["success", "failure"])
    sp.add_argument("--max-frames", type=int, default=48)
    sp.set_defaults(func=cmd_phase_trace)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
        return 0
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"error": str(e)[:600], "type": type(e).__name__},
                         ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
