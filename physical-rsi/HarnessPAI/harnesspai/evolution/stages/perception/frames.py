"""Locate each episode's rollout mp4 and pick the "ready" frame.

The stage-1 harness wrote one mp4 per (task, episode) under
``runs/libero/libero_10/1_capability/rollout_logs/`` named
``task{N}_ep{ep}_{success|failure}.mp4``. At the very start the simulator drops
the objects onto the table, so the earliest frames show objects still falling in
(or not yet present). We grab the first ~10 frames as candidates and let Gemini
choose the frame where every object has settled and the most objects are visible,
but before the arm starts moving — the true untouched initial scene.

Everything here is offline (imageio); no sim, no libero import.
"""

from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image

from harnesspai.agents.vlm import build_vdm_args
from harnesspai.evolution.stages.graph.watch import _extract_json
from harnesspai.evolution.stages.perception.prompts import GEMINI_READY_PROMPT
from harnesspai.agents.vlm import ModelQueryArgs, query_model

from harnesspai import layout
STAGE1_ROLLOUTS = (
    layout.stage_dir("libero_10", "capability") / "rollout_logs"
)


# --------------------------------------------------------------------------- #
# locate the mp4
# --------------------------------------------------------------------------- #
def rollout_mp4(task_id: int, episode: int, rollouts_dir: Path | None = None) -> Path:
    """Return the mp4 path for (task, episode); success/failure suffix agnostic.

    Supports three on-disk layouts:
      - flat (base suite):   ``rollout_logs/task{N}_ep{ep}_{success|failure}.mp4``
      - nested (swap/task):  ``rollout_logs/task{N}_ep{ep}/{success|failure}.mp4``
      - migrated delivery:   ``{base|swap|task}_test/task{N}/ep{ep}/{success|failure}.mp4``
    """
    root = Path(rollouts_dir or STAGE1_ROLLOUTS)
    # flat layout first
    hits = sorted(root.glob(f"task{task_id}_ep{episode}_*.mp4"))
    if hits:
        successes = [path for path in hits if path.name.endswith("_success.mp4")]
        return (successes or hits)[0]
    # nested layouts: the pre-migration taskN_epM form and the migrated
    # taskN/epM delivery form.
    nested_dirs = (
        root / f"task{task_id}_ep{episode}",
        root / f"task{task_id}" / f"ep{episode}",
    )
    for sub in nested_dirs:
        if not sub.is_dir():
            continue
        nested = sorted(sub.glob("*.mp4"))
        if nested:
            successes = [path for path in nested if path.name == "success.mp4"]
            return (successes or nested)[0]
    raise FileNotFoundError(
        f"no rollout mp4 for task{task_id} ep{episode} under {root} "
        f"(tried task{task_id}_ep{episode}_*.mp4 and "
        f"task{task_id}_ep{episode}/*.mp4 and "
        f"task{task_id}/ep{episode}/*.mp4)")


# --------------------------------------------------------------------------- #
# read candidate frames
# --------------------------------------------------------------------------- #
def read_candidate_frames(video_path: str | Path, n: int = 10) -> list[np.ndarray]:
    """Read the first ``n`` frames of the mp4 as RGB uint8 arrays.

    Objects are often still dropping in during frames 0-3 (physics settling), so
    a too-small ``n`` never shows the full, settled scene. We read the first
    ``n`` frames and let Gemini pick the one where every object has landed and
    the arm has not yet started moving.
    """
    reader = imageio.get_reader(str(video_path))
    try:
        total = reader.count_frames()
    except Exception:  # noqa: BLE001 — some readers can't count; fall back
        total = n
    k = min(n, max(1, total))
    frames = [np.ascontiguousarray(reader.get_data(i)) for i in range(k)]
    reader.close()
    return frames


def _png_data_url(frame: np.ndarray) -> str:
    img = Image.fromarray(np.ascontiguousarray(frame)).convert("RGB")
    with io.BytesIO() as buf:
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def save_candidate_grid(frames: list[np.ndarray], out_path: Path) -> Path:
    """Save a horizontal strip of the candidate frames for human inspection."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imgs = [Image.fromarray(np.ascontiguousarray(f)).convert("RGB") for f in frames]
    h = max(im.height for im in imgs)
    w = sum(im.width for im in imgs) + 2 * (len(imgs) - 1)
    strip = Image.new("RGB", (w, h), (32, 32, 32))
    x = 0
    for im in imgs:
        strip.paste(im, (x, 0))
        x += im.width + 2
    strip.save(out_path)
    return out_path


# --------------------------------------------------------------------------- #
# ask Gemini which frame is ready
# --------------------------------------------------------------------------- #
def pick_ready_frame(
    frames: list[np.ndarray],
    task_language: str,
    *,
    objects: list[str] | None = None,
    vdm_args: ModelQueryArgs | None = None,
) -> dict[str, Any]:
    """Ask Gemini for the smallest frame index with all objects fully visible.

    Returns ``{"ready_index": int, "visible_objects": [...], "reason": str}``.
    On any parse/network failure, falls back to index 0.
    """
    vdm_args = vdm_args or build_vdm_args()
    obj_text = ", ".join(objects) if objects else "(infer from the instruction)"
    instruction = GEMINI_READY_PROMPT.format(
        task=task_language, n=len(frames), objects=obj_text)

    content: list[dict[str, Any]] = [{"type": "text", "text": instruction}]
    for f in frames:
        content.append({"type": "image_url", "image_url": {"url": _png_data_url(f)}})

    prompt = [
        {"role": "system", "content": (
            "You inspect the opening frames of robot episodes and pick the first "
            "frame where every object is fully rendered. Return STRICT JSON only.")},
        {"role": "user", "content": content},
    ]
    out = query_model(vdm_args, prompt)
    text = out.get("content", "") if isinstance(out, dict) else str(out)
    try:
        obj = _extract_ready_json(text)
    except ValueError:
        return {"ready_index": 0, "visible_objects": objects or [],
                "reason": "gemini parse failed; defaulting to frame 0"}
    idx = int(obj.get("ready_index", 0))
    idx = max(0, min(idx, len(frames) - 1))
    obj["ready_index"] = idx
    return obj


def _extract_ready_json(text: str) -> dict[str, Any]:
    """Parse the ready-frame JSON (reuses the fence-stripping heuristic)."""
    if not text:
        raise ValueError("empty response")
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    if not fenced:
        m = re.search(r"\{.*\}", candidate, re.DOTALL)
        if m:
            candidate = m.group(0)
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError as e:
        raise ValueError(f"could not parse ready JSON: {e}\n{text[:400]}") from e
    if not isinstance(obj, dict) or "ready_index" not in obj:
        raise ValueError(f"ready JSON missing 'ready_index': {obj}")
    return obj


def resolve_ready_frame(
    task_id: int,
    episode: int,
    task_language: str,
    *,
    objects: list[str] | None = None,
    n_candidates: int = 10,
    rollouts_dir: Path | None = None,
    vdm_args: ModelQueryArgs | None = None,
    save_dir: Path | None = None,
    force: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """End-to-end: mp4 -> candidate frames -> Gemini-chosen ready frame.

    Returns ``(ready_frame_rgb, meta)`` where meta has ready_index/reason and the
    saved paths (if ``save_dir`` given).

    If ``save_dir/ep{episode}.png`` already exists and ``force`` is False, the
    saved ready-frame is reused (no mp4 read, no Gemini call) — frame selection
    is stable once it has run, so re-runs skip straight to perception. Pass
    ``force=True`` (or delete the png) to re-pick.
    """
    mp4 = rollout_mp4(task_id, episode, rollouts_dir)
    save_dir = Path(save_dir) if save_dir is not None else None
    ready_path = save_dir / f"ep{episode}.png" if save_dir is not None else None

    if ready_path is not None and not force and ready_path.is_file():
        ready = np.ascontiguousarray(Image.open(ready_path).convert("RGB"))
        meta = {"task_id": task_id, "episode": episode, "mp4": str(mp4),
                "n_candidates": 0, "ready_index": -1,
                "reason": "reused cached ready-frame", "ready_frame": str(ready_path)}
        return ready, meta

    frames = read_candidate_frames(mp4, n=n_candidates)
    decision = pick_ready_frame(
        frames, task_language, objects=objects, vdm_args=vdm_args)
    idx = decision["ready_index"]
    ready = frames[idx]

    meta = {"task_id": task_id, "episode": episode, "mp4": str(mp4),
            "n_candidates": len(frames), **decision}
    if save_dir is not None:
        ready_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.ascontiguousarray(ready)).convert("RGB").save(ready_path)
        grid_path = save_candidate_grid(frames, save_dir / f"ep{episode}_candidates.png")
        meta["ready_frame"] = str(ready_path)
        meta["candidates_grid"] = str(grid_path)
    return ready, meta
