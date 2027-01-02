"""Bash-callable annotation primitives for the codex orchestrator.

Invoked by codex as ``<python> -m harnesspai.evolution.stages.graph.annotate.tools <subcommand>``.
Each subcommand does ONE thing, prints STRICT JSON to stdout (masks are saved
to disk and their paths returned — codex handles text/paths, not binary arrays),
and exits non-zero on hard failure with a message on stderr.

These wrap the existing SAM3 / Molmo / Gemini helpers so codex never has to do
raw HTTP/base64/parse itself. Reused helpers:
  - harnesspai.evolution.stages.perception.parse_task.parse_instruction   (Gemini text -> nouns/relations)
  - harnesspai.evolution.stages.perception.frames.read_candidate_frames / pick_ready_frame
  - harnesspai.evolution.stages.perception.harness.build_vision / FLEET_ENDPOINTS  (SAM3 + Molmo clients)
  - harnesspai.evolution.stages.graph.watch.watch_expert   (Gemini video -> phases/summary)
  - harnesspai.evolution.stages.perception.gemini_verify.verify_frame      (Gemini overlay verdict)
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
# The Gemini gateway key (API_KEY) is NOT hardcoded here. The harness sets
# it in os.environ before launching codex (this CLI inherits it). The Gemini
# helpers (build_vdm_args / parse_instruction / verify_frame / watch_expert)
# read API_KEY from env; if missing they surface a clear auth error.

# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _emit(obj: Any) -> None:
    """Print a STRICT JSON object to stdout (no extra prose)."""
    print(json.dumps(obj, ensure_ascii=False))


def _load_frame(path: str | Path) -> np.ndarray:
    """Load an image as RGB uint8 ndarray."""
    return np.ascontiguousarray(Image.open(path).convert("RGB"))


def _save_mask(mask: np.ndarray, out_path: Path) -> Path:
    """Save a bool mask as a single-channel PNG (255 where True)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask.astype(np.uint8) * 255)).save(out_path)
    return out_path


def _vision(sam3_url: str | None, molmo_url: str | None) -> dict[str, Any]:
    """Build SAM3 + Molmo clients bound to one GPU's endpoints."""
    from harnesspai.evolution.stages.perception.harness import FLEET_ENDPOINTS, build_vision
    default_sam3, default_molmo = FLEET_ENDPOINTS[0]
    return build_vision(sam3_url or default_sam3, molmo_url or default_molmo)


# --------------------------------------------------------------------------- #
# subcommands
# --------------------------------------------------------------------------- #
def cmd_parse_task(args: argparse.Namespace) -> None:
    """Gemini (text-only) decompose instruction -> {nouns, relations}."""
    from harnesspai.evolution.stages.perception.parse_task import parse_instruction
    out = parse_instruction(args.task)
    _emit(out)


def cmd_gemini_watch(args: argparse.Namespace) -> None:
    """Gemini watches the full mp4 -> {phases, summary}."""
    from harnesspai.evolution.stages.graph.watch import watch_expert
    out = watch_expert(args.video)
    _emit(out)


def cmd_extract_frames(args: argparse.Namespace) -> None:
    """Read a video, uniformly sample N frames, save as PNGs -> [paths]."""
    import imageio.v2 as imageio
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reader = imageio.get_reader(str(args.video))
    total = reader.count_frames()
    n = max(1, min(args.n, total))
    idx = np.linspace(0, total - 1, n).astype(int) if total > n else list(range(n))
    paths: list[str] = []
    for k, i in enumerate(idx):
        frame = np.ascontiguousarray(reader.get_data(int(i)))
        p = out_dir / f"frame_{k:02d}.png"
        Image.fromarray(frame).save(p)
        paths.append(str(p))
    reader.close()
    _emit({"frames": paths, "n": len(paths), "total_frames": total})


def cmd_pick_ready(args: argparse.Namespace) -> None:
    """Gemini picks the first frame where objects are visible; save it -> meta."""
    from harnesspai.evolution.stages.perception.frames import pick_ready_frame, read_candidate_frames
    from harnesspai.agents.vlm import build_vdm_args
    frames = read_candidate_frames(args.video, n=args.n)
    objects = [o.strip() for o in args.objects.split(",")] if args.objects else None
    decision = pick_ready_frame(
        frames, args.task, objects=objects, vdm_args=build_vdm_args())
    idx = int(decision.get("ready_index", 0))
    idx = max(0, min(idx, len(frames) - 1))
    ready = frames[idx]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(ready).save(out_path)
    _emit({
        "ready_index": idx,
        "reason": decision.get("reason", ""),
        "visible_objects": decision.get("visible_objects", objects or []),
        "ready_frame": str(out_path),
        "n_candidates": len(frames),
    })


def cmd_segment(args: argparse.Namespace) -> None:
    """SAM3 segment all instances of a text prompt in a frame -> [{mask_path, box, score}]."""
    v = _vision(args.sam3_url, args.molmo_url)
    frame = _load_frame(args.frame)
    masks = v["sam_text_fn"](frame, args.text) or []
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() else "_" for c in args.text)[:32] or "obj"
    # SAM3 returns many overlapping low-score masks; keep only the top-K by
    # score so the codex orchestrator's context isn't flooded with noise.
    masks = sorted(masks, key=lambda m: float(m.get("score", 0.0)), reverse=True)
    if args.top_k and args.top_k > 0:
        masks = masks[: args.top_k]
    results: list[dict[str, Any]] = []
    for i, m in enumerate(masks):
        mask = m.get("mask")
        if mask is None or not getattr(mask, "any", lambda: False)():
            continue
        mp = _save_mask(np.asarray(mask), out_dir / f"{safe}_mask_{i:02d}.png")
        box = m.get("box")
        # normalize box to plain list of floats
        if box is not None:
            try:
                box = [float(x) for x in box]
            except TypeError:
                box = None
        results.append({
            "mask_path": str(mp),
            "box": box,
            "score": float(m.get("score", 0.0)),
            "label": m.get("label", args.text),
        })
    _emit({"text": args.text, "n_instances": len(results), "instances": results})


def cmd_point_at(args: argparse.Namespace) -> None:
    """Molmo point detection for each object -> {obj: [x, y] | null]."""
    v = _vision(args.sam3_url, args.molmo_url)
    frame = _load_frame(args.frame)
    pil = Image.fromarray(frame).convert("RGB")
    objs = [o.strip() for o in args.objects.split(",") if o.strip()]
    pts = v["molmo_fn"](pil, objs) or {}
    out: dict[str, Any] = {}
    for o in objs:
        xy = pts.get(o)
        if xy and xy[0] is not None and xy[1] is not None:
            out[o] = [int(xy[0]), int(xy[1])]
        else:
            out[o] = None
    _emit({"objects": objs, "points": out, "frame_size": [pil.width, pil.height]})


def cmd_verify(args: argparse.Namespace) -> None:
    """Gemini verifies an overlay against the task -> verdict dict."""
    from harnesspai.evolution.stages.perception.gemini_verify import verify_frame
    overlay = _load_frame(args.overlay)
    result = json.loads(Path(args.result).read_text(encoding="utf-8"))
    # adapt the annotation shape into what verify_frame's _targets_summary expects
    adapted = {
        "nouns": [
            {"noun": n.get("name", n.get("noun", "")),
             "point": n.get("point"),
             "found": n.get("point") is not None}
            for n in result.get("nouns", [])
        ],
        "relations": [
            {"obj": r.get("obj", ""), "relation": r.get("relation", ""),
             "landmark": r.get("landmark", ""),
             "obj_point": r.get("obj_point"),
             "obj_located": r.get("obj_point") is not None,
             "landmark_located": r.get("landmark_box") is not None}
            for r in result.get("spatial_relations", result.get("relations", []))
        ],
    }
    verdict = verify_frame(overlay, args.task, adapted)
    # strip any non-serializable fields
    _emit(_scrub(verdict))


def _scrub(obj: Any) -> Any:
    """Recursively drop non-JSON-serializable values (ndarrays -> None)."""
    if isinstance(obj, dict):
        return {k: _scrub(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_scrub(x) for x in obj]
    if isinstance(obj, np.ndarray):
        return None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m harnesspai.evolution.stages.graph.annotate.tools",
        description="Bash-callable annotation primitives for the codex orchestrator.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("parse-task", help="instruction -> {nouns, relations}")
    sp.add_argument("--task", required=True)
    sp.set_defaults(func=cmd_parse_task)

    sp = sub.add_parser("gemini-watch", help="mp4 -> {phases, summary}")
    sp.add_argument("--video", required=True)
    sp.set_defaults(func=cmd_gemini_watch)

    sp = sub.add_parser("extract-frames", help="mp4 -> N keyframe PNGs")
    sp.add_argument("--video", required=True)
    sp.add_argument("--out-dir", required=True)
    sp.add_argument("--n", type=int, default=8)
    sp.set_defaults(func=cmd_extract_frames)

    sp = sub.add_parser("pick-ready", help="pick ready frame, save PNG")
    sp.add_argument("--video", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--task", required=True)
    sp.add_argument("--objects", default="")
    sp.add_argument("--n", type=int, default=10)
    sp.set_defaults(func=cmd_pick_ready)

    sp = sub.add_parser("segment", help="SAM3 segment text prompt -> masks+boxes")
    sp.add_argument("--frame", required=True)
    sp.add_argument("--text", required=True)
    sp.add_argument("--out-dir", required=True)
    sp.add_argument("--top-k", type=int, default=5,
                    help="keep only the top-K masks by score (SAM3 returns many)")
    sp.add_argument("--sam3-url", default=None)
    sp.add_argument("--molmo-url", default=None)
    sp.set_defaults(func=cmd_segment)

    sp = sub.add_parser("point-at", help="Molmo point detection")
    sp.add_argument("--frame", required=True)
    sp.add_argument("--objects", required=True, help="comma-separated")
    sp.add_argument("--sam3-url", default=None)
    sp.add_argument("--molmo-url", default=None)
    sp.set_defaults(func=cmd_point_at)

    sp = sub.add_parser("verify", help="Gemini verify overlay -> verdict")
    sp.add_argument("--overlay", required=True)
    sp.add_argument("--task", required=True)
    sp.add_argument("--result", required=True, help="annotation.json path")
    sp.set_defaults(func=cmd_verify)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
        return 0
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"error": str(e)[:500], "type": type(e).__name__},
                         ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
