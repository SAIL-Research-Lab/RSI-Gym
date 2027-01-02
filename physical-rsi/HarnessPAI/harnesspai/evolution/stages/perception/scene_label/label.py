"""Core: two-round, action-grounded scene labeling ("标记图").

Round 1 — base nouns, grasp-grounded
  For each task, take a SUCCESSFUL base-suite rollout mp4, pick the "ready"
  initial frame, and send the rollout VIDEO + initial frame to Gemini. Gemini
  watches the robot pick up the manipuland and place it at the landmark, then
  boxes each BASE-instruction noun on the initial frame. Grasp grounding beats
  appearance for look-alike objects (alphabet soup vs cream cheese cans).

Round 2 — task-perturbed nouns, cross-task reference
  A task's perturbed noun (e.g. task0's "cream cheese") is the BASE manipuland
  of another task (task1). Round 1 already grasp-grounded that object there, so
  we crop it as a visual reference and ask Gemini to find the SAME object in
  this task's initial frame (it usually appears as a distractor). The box is
  added to the same labeled image. If no cross-task reference exists (e.g. a
  drawer level that no task opens), fall back to appearance/position.

Output: ONE ``labeled.png`` per task (no labels.json). ``ready_frame.png`` and
``candidates.png`` are kept for inspection. Default output:
``runs/<bench>/<suite>/2_perception/scene_label/taskN/``.
"""

from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from harnesspai.agents.vlm import build_vdm_args, mp4_to_data_url as _mp4_to_data_url
from harnesspai.evolution.stages.perception.frames import (
    pick_ready_frame, save_candidate_grid, read_candidate_frames,
)
from harnesspai.evolution.stages.perception.parse_task import parse_instruction
from harnesspai.evolution.stages.perception.scene_label.prompts import GEMINI_LABEL_PROMPT, ref_label_prompt
from harnesspai.agents.vlm import ModelQueryArgs, query_model

from harnesspai import config, layout

TASK_LIBRARY = config.TASK_MEMORY_DIR

_SUITE_DIRS = {s: s for s in ("libero_10", "libero_object", "libero_goal", "libero_spatial")}

_PALETTE = [
    (231, 76, 60), (52, 152, 219), (46, 204, 113), (241, 196, 15),
    (155, 89, 182), (230, 126, 34), (26, 188, 156), (236, 240, 241),
]


# --------------------------------------------------------------------------- #
# paths
# --------------------------------------------------------------------------- #
def rollouts_root(suite: str) -> Path:
    if suite not in _SUITE_DIRS:
        raise ValueError(f"unknown suite {suite!r}; expected one of {list(_SUITE_DIRS)}")
    return layout.stage_dir(suite, "capability") / "base_test"


def _default_out_root(suite: str) -> Path:
    return layout.stage_dir(suite, "scene_label")


def success_mp4(task_id: int, episode: int, rollouts_dir: Path) -> Path | None:
    """SUCCESS rollout mp4 for (task_id, episode) or None. Never a failure.mp4.

    Handles the migrated layout (``task{N}/ep{ep}/success.mp4``) plus the legacy
    nested (``task{N}_ep{ep}/success.mp4``) and flat (``task{N}_ep{ep}_success.mp4``)
    forms as fallbacks.
    """
    root = Path(rollouts_dir)
    for cand in (
        root / f"task{task_id}" / f"ep{episode}" / "success.mp4",   # migrated
        root / f"task{task_id}_ep{episode}" / "success.mp4",        # legacy nested
        root / f"task{task_id}_ep{episode}_success.mp4",            # legacy flat
    ):
        if cand.is_file():
            return cand
    return None


def first_success_episode(
    task_id: int, rollouts_dir: Path, start: int = 50, end: int = 69,
) -> tuple[int, Path] | tuple[None, None]:
    for ep in range(start, end + 1):
        mp4 = success_mp4(task_id, ep, rollouts_dir)
        if mp4 is not None:
            return ep, mp4
    return None, None


# --------------------------------------------------------------------------- #
# instruction / noun lookup
# --------------------------------------------------------------------------- #
def _suite_prompts_json(suite: str) -> Path:
    p = TASK_LIBRARY / layout.bench_of(suite) / suite / "task_prompts.json"
    if not p.exists():
        raise FileNotFoundError(f"task_prompts.json not found for {suite}: {p}")
    return p


def task_instructions(suite: str, task_id: int) -> tuple[str, str]:
    """Return ``(original, task_perturbed)`` instruction strings for a task."""
    entries = json.loads(_suite_prompts_json(suite).read_text(encoding="utf-8"))
    for e in entries:
        if int(e.get("task_id", -1)) == task_id:
            return str(e["original"]), str(e.get("task_perturbed", e["original"]))
    raise KeyError(f"task_id {task_id} not in {suite}/task_prompts.json")


def _nouns(instruction: str, vdm_args: ModelQueryArgs | None = None) -> list[str]:
    """Lowercased, order-deduped nouns of one instruction (Gemini text parse)."""
    if not instruction.strip():
        return []
    parsed = parse_instruction(instruction, vdm_args=vdm_args)
    seen: set[str] = set()
    out: list[str] = []
    for n in parsed.get("nouns", []):
        n = n.strip().lower()
        if n and n not in seen:
            seen.add(n)
            out.append(n)
    return out


# --------------------------------------------------------------------------- #
# image helpers
# --------------------------------------------------------------------------- #
def _img_data_url(frame: np.ndarray | Image.Image) -> str:
    if isinstance(frame, Image.Image):
        img = frame.convert("RGB")
    else:
        img = Image.fromarray(np.ascontiguousarray(frame)).convert("RGB")
    with io.BytesIO() as buf:
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def _resize_frame(frame: np.ndarray, size: int) -> np.ndarray:
    if size <= 0:
        return np.ascontiguousarray(frame)
    img = Image.fromarray(np.ascontiguousarray(frame)).convert("RGB").resize(
        (size, size), Image.LANCZOS)
    return np.ascontiguousarray(img)


def _extract_json(text: str, key: str) -> dict[str, Any]:
    if not text:
        raise ValueError("empty response from gemini")
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    if not fenced:
        m = re.search(r"\{.*\}", candidate, re.DOTALL)
        if m:
            candidate = m.group(0)
    obj = json.loads(candidate)
    if not isinstance(obj, dict) or key not in obj:
        raise ValueError(f"JSON missing {key!r}: {obj}")
    return obj


def _norm_bbox(bbox: list[float]) -> list[float] | None:
    """Validate + normalize a bbox to [0,1]; None if invalid. Accepts 0-1000 scale."""
    try:
        bbox = [float(c) for c in bbox]
        if len(bbox) != 4:
            return None
        if max(abs(c) for c in bbox) > 1.0:
            bbox = [c / 1000.0 for c in bbox]
        y1, x1, y2, x2 = bbox
        y1, y2 = sorted([max(0.0, min(1.0, y1)), max(0.0, min(1.0, y2))])
        x1, x2 = sorted([max(0.0, min(1.0, x1)), max(0.0, min(1.0, x2))])
        return [y1, x1, y2, x2]
    except (TypeError, ValueError):
        return None


def _bbox_from_lab(lab: dict[str, Any]) -> list[float] | None:
    bbox = None
    for k in ("bbox", "box", "box_2d", "bounding_box"):
        if k in lab and lab[k] is not None:
            bbox = lab[k]
            break
    return _norm_bbox(bbox) if bbox is not None else None


def crop_object(frame: np.ndarray, bbox: list[float], pad: float = 0.12) -> Image.Image:
    """Crop the bbox region (normalized [y1,x1,y2,x2]) from frame, with padding."""
    y1, x1, y2, x2 = bbox
    H, W = frame.shape[:2]
    cy, cx = (y1 + y2) / 2, (x1 + x2) / 2
    h, w = (y2 - y1), (x2 - x1)
    y1 = max(0.0, cy - h / 2 + pad * h)
    y2 = min(1.0, cy + h / 2 - pad * h)
    x1 = max(0.0, cx - w / 2 + pad * w)
    x2 = min(1.0, cx + w / 2 - pad * w)
    # ensure min size
    if y2 - y1 < 0.05:
        y1, y2 = max(0.0, cy - 0.05), min(1.0, cy + 0.05)
    if x2 - x1 < 0.05:
        x1, x2 = max(0.0, cx - 0.05), min(1.0, cx + 0.05)
    img = Image.fromarray(np.ascontiguousarray(frame)).convert("RGB")
    return img.crop((int(x1 * W), int(y1 * H), int(x2 * W), int(y2 * H)))


# --------------------------------------------------------------------------- #
# Gemini calls
# --------------------------------------------------------------------------- #
def label_nouns_with_video(
    frame: np.ndarray,
    nouns: list[str],
    task_language: str,
    mp4_path: Path,
    *,
    vdm_args: ModelQueryArgs | None = None,
) -> list[dict[str, Any]]:
    """Round-1: Gemini watches the success video + labels the initial frame.

    Returns a list of ``{"noun","bbox","visible","note"}`` in noun order.
    """
    vdm_args = vdm_args or build_vdm_args(max_tokens=2048, temperature=0.1, timeout=240.0)
    nouns_text = ", ".join(nouns) if nouns else "(none)"
    instruction = GEMINI_LABEL_PROMPT.format(task=task_language, nouns=nouns_text)
    video_url = _mp4_to_data_url(mp4_path)
    prompt = [
        {"role": "system", "content": (
            "You label objects in robot scene images with tight bounding boxes, "
            "grounded in the demonstrated action. Return STRICT JSON only.")},
        {"role": "user", "content": [
            {"type": "text", "text": instruction},
            {"type": "video_url", "video_url": {"url": video_url}},
            {"type": "text", "text": (
                "The IMAGE below is the initial scene to label (box objects on "
                "THIS image, using what you saw in the video):")},
            {"type": "image_url", "image_url": {"url": _img_data_url(frame)}},
        ]},
    ]
    out = query_model(vdm_args, prompt)
    text = out.get("content", "") if isinstance(out, dict) else str(out)
    try:
        obj = _extract_json(text, "labels")
    except (ValueError, json.JSONDecodeError) as e:
        return [{"noun": n, "bbox": None, "visible": False,
                 "note": f"gemini parse failed: {e}"} for n in nouns]
    by_noun: dict[str, dict[str, Any]] = {}
    for lab in obj.get("labels", []):
        if not isinstance(lab, dict):
            continue
        n = str(lab.get("noun", "")).strip().lower()
        if not n:
            continue
        visible = bool(lab.get("visible", True))
        bbox = _bbox_from_lab(lab) if visible else None
        by_noun[n] = {"noun": n, "bbox": bbox, "visible": visible and bbox is not None,
                      "note": str(lab.get("note", ""))}
    return [by_noun.get(n, {"noun": n, "bbox": None, "visible": False,
                            "note": "not returned by gemini"}) for n in nouns]


def label_noun_with_ref(
    target_frame: np.ndarray,
    noun: str,
    task_language: str,
    ref_crop: Image.Image | None = None,
    *,
    vdm_args: ModelQueryArgs | None = None,
) -> dict[str, Any]:
    """Round-2: box ONE noun on target_frame, optionally guided by a ref crop."""
    vdm_args = vdm_args or build_vdm_args(max_tokens=512, temperature=0.1, timeout=120.0)
    prompt_text, _ = ref_label_prompt(task_language, noun, has_ref=ref_crop is not None)
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    content.append({"type": "image_url", "image_url": {"url": _img_data_url(target_frame)}})
    if ref_crop is not None:
        content.append({"type": "text", "text": "REFERENCE crop (what the object looks like):"})
        content.append({"type": "image_url", "image_url": {"url": _img_data_url(ref_crop)}})
    prompt = [
        {"role": "system", "content": "You box one object in a robot scene image. Return STRICT JSON only."},
        {"role": "user", "content": content},
    ]
    out = query_model(vdm_args, prompt)
    text = out.get("content", "") if isinstance(out, dict) else str(out)
    try:
        obj = _extract_json(text, "noun")
    except (ValueError, json.JSONDecodeError) as e:
        return {"noun": noun, "bbox": None, "visible": False, "note": f"parse failed: {e}"}
    visible = bool(obj.get("visible", True))
    bbox = _bbox_from_lab(obj) if visible else None
    return {"noun": noun, "bbox": bbox, "visible": visible and bbox is not None,
            "note": str(obj.get("note", ""))}


# --------------------------------------------------------------------------- #
# draw
# --------------------------------------------------------------------------- #
def draw_labels(frame: np.ndarray, labels: list[dict[str, Any]]) -> Image.Image:
    img = Image.fromarray(np.ascontiguousarray(frame)).convert("RGB")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(12, img.height // 22))
    except OSError:
        font = ImageFont.load_default()
    W, H = img.size
    i = 0
    for lab in labels:
        if not lab.get("visible") or not lab.get("bbox"):
            continue
        y1, x1, y2, x2 = lab["bbox"]
        px1, py1, px2, py2 = x1 * W, y1 * H, x2 * W, y2 * H
        color = _PALETTE[i % len(_PALETTE)]
        i += 1
        draw.rectangle([px1, py1, px2, py2], outline=color, width=max(2, H // 200))
        name = lab["noun"]
        tw, th = draw.textbbox((0, 0), name, font=font)[2:]
        ty = max(0, py1 - th - 2)
        draw.rectangle([px1, ty, px1 + tw + 4, ty + th + 2], fill=color)
        draw.text((px1 + 2, ty + 1), name, fill=(0, 0, 0), font=font)
    return img


# --------------------------------------------------------------------------- #
# round 1 + round 2
# --------------------------------------------------------------------------- #
def _resolve_ready(mp4: Path, task_language: str, nouns: list[str],
                   n_candidates: int, image_size: int, vdm_args) -> tuple[np.ndarray, int, list[np.ndarray]]:
    raw = read_candidate_frames(mp4, n=n_candidates)
    if not raw:
        raise RuntimeError(f"no frames read from {mp4}")
    frames = [_resize_frame(np.asarray(f), image_size) for f in raw]
    decision = pick_ready_frame(frames, task_language, objects=nouns, vdm_args=vdm_args)
    idx = max(0, min(int(decision.get("ready_index", 0)), len(frames) - 1))
    return frames[idx], idx, frames


def round1_task(
    suite: str, task_id: int, *,
    n_candidates: int = 10, image_size: int = 512,
    rollouts_dir: Path | None, out_root: Path,
    vdm_args: ModelQueryArgs | None, force: bool, verbose: bool,
) -> dict[str, Any] | None:
    """Round 1: label BASE nouns on one task's success-rollout ready frame."""
    rdir = Path(rollouts_dir) if rollouts_dir is not None else rollouts_root(suite)
    original, perturbed = task_instructions(suite, task_id)
    ep, mp4 = first_success_episode(task_id, rdir)
    if mp4 is None:
        if verbose:
            print(f"[skip] {suite} task{task_id}: no success rollout under {rdir}", flush=True)
        return None
    nouns_base = _nouns(original, vdm_args)
    if verbose:
        print(f"\n[R1] {suite} task{task_id}: {original}", flush=True)
        print(f"     ep{ep} success mp4={mp4.name}  base nouns={nouns_base}", flush=True)
    ready, idx, frames = _resolve_ready(mp4, original, nouns_base, n_candidates, image_size, vdm_args)
    labels_base = label_nouns_with_video(ready, nouns_base, original, mp4, vdm_args=vdm_args)
    if verbose:
        vis = [l["noun"] for l in labels_base if l.get("visible")]
        print(f"     ready_idx={idx} visible={vis}", flush=True)

    task_dir = out_root / f"task{task_id}"
    task_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(ready)).convert("RGB").save(task_dir / "ready_frame.png")
    save_candidate_grid(frames, task_dir / "candidates.png")
    return {
        "suite": suite, "task_id": task_id, "task_dir": task_dir,
        "original": original, "perturbed": perturbed,
        "nouns_base": nouns_base, "labels_base": labels_base,
        "ready": ready, "mp4": mp4, "episode": ep,
    }


def round2_task(
    r1: dict[str, Any], noun_ref: dict[str, tuple[int, np.ndarray, list[float]]],
    *, vdm_args: ModelQueryArgs | None, verbose: bool,
) -> list[dict[str, Any]]:
    """Round 2: label perturbed-only nouns on r1's ready frame via cross-task ref.

    ``noun_ref`` maps noun -> (ref_task_id, ref_ready_frame, ref_bbox) from OTHER
    tasks' round-1 results. Returns the perturbed labels (drawn later).
    """
    suite, task_id = r1["suite"], r1["task_id"]
    original, perturbed = r1["original"], r1["perturbed"]
    nouns_base = set(r1["nouns_base"])
    nouns_pert = _nouns(perturbed, vdm_args)
    extra = [n for n in nouns_pert if n not in nouns_base]
    if verbose:
        print(f"[R2] {suite} task{task_id}: perturbed nouns={nouns_pert} extra={extra}",
              flush=True)
    out: list[dict[str, Any]] = []
    for n in extra:
        ref = noun_ref.get(n)
        ref_crop = None
        if ref is not None:
            _ref_task, ref_frame, ref_bbox = ref
            ref_crop = crop_object(ref_frame, ref_bbox)
            if verbose:
                print(f"     '{n}' ref from task{_ref_task}", flush=True)
        else:
            if verbose:
                print(f"     '{n}' no cross-task ref -> appearance/position fallback",
                      flush=True)
        lab = label_noun_with_ref(r1["ready"], n, original, ref_crop, vdm_args=vdm_args)
        if verbose:
            print(f"     '{n}' visible={lab.get('visible')} bbox={lab.get('bbox')}",
                  flush=True)
        out.append(lab)
    return out


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
def label_task(
    suite: str,
    task_id: int,
    *,
    n_candidates: int = 10,
    image_size: int = 512,
    rollouts_dir: Path | None = None,
    out_dir: Path | None = None,
    vdm_args: ModelQueryArgs | None = None,
    force: bool = False,
    verbose: bool = True,
) -> Path | None:
    """Single task: round 1 (base, video-grounded) + round 2 (perturbed, appearance-only).

    NOTE: cross-task reference is only available in :func:`label_suite` (which
    runs round 1 over all tasks first). Single-task round 2 falls back to
    appearance/position labeling for the perturbed nouns.
    """
    out_root = Path(out_dir) if out_dir is not None else _default_out_root(suite)
    task_dir = out_root / f"task{task_id}"
    labeled_path = task_dir / "labeled.png"
    if not force and labeled_path.is_file():
        if verbose:
            print(f"[skip] {suite} task{task_id}: {labeled_path} exists (use --force)",
                  flush=True)
        return task_dir
    r1 = round1_task(suite, task_id, n_candidates=n_candidates, image_size=image_size,
                     rollouts_dir=rollouts_dir, out_root=out_root,
                     vdm_args=vdm_args, force=force, verbose=verbose)
    if r1 is None:
        return None
    # single-task: round 2 with no cross-task refs (appearance fallback)
    labels_pert = round2_task(r1, {}, vdm_args=vdm_args, verbose=verbose)
    labeled = draw_labels(r1["ready"], list(r1["labels_base"]) + list(labels_pert))
    labeled.save(labeled_path)
    if verbose:
        print(f"[done] {suite} task{task_id} -> {labeled_path}", flush=True)
    return task_dir


def label_suite(
    suite: str,
    *,
    n_tasks: int = 10,
    n_candidates: int = 10,
    image_size: int = 512,
    rollouts_dir: Path | None = None,
    out_dir: Path | None = None,
    vdm_args: ModelQueryArgs | None = None,
    force: bool = False,
    verbose: bool = True,
) -> list[Path]:
    """Full two-round labeling over a suite.

    Round 1: every task's BASE nouns labeled (grasp-grounded by its success video).
    Round 2: every task's perturbed-only nouns labeled using cross-task references
    (each such noun is the base manipuland of another task, already grounded in
    round 1). Output: one ``labeled.png`` per task (no labels.json).
    """
    out_root = Path(out_dir) if out_dir is not None else _default_out_root(suite)
    # --- round 1: all tasks ---
    r1_all: dict[int, dict[str, Any]] = {}
    for task_id in range(n_tasks):
        try:
            r1 = round1_task(
                suite, task_id, n_candidates=n_candidates, image_size=image_size,
                rollouts_dir=rollouts_dir, out_root=out_root,
                vdm_args=vdm_args, force=force, verbose=verbose)
            if r1 is not None:
                r1_all[task_id] = r1
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL R1] {suite} task{task_id}: {e}", flush=True)

    # --- build cross-task noun reference from round-1 base labels ---
    # noun -> (ref_task_id, ref_ready_frame, ref_bbox); prefer a task != the
    # querying task. First visible occurrence wins (objects are unique per base task).
    noun_ref: dict[str, tuple[int, np.ndarray, list[float]]] = {}
    for tid, r1 in r1_all.items():
        for lab in r1["labels_base"]:
            if lab.get("visible") and lab.get("bbox"):
                noun_ref.setdefault(lab["noun"], (tid, r1["ready"], lab["bbox"]))

    # --- round 2: perturbed nouns, then draw + save ---
    done: list[Path] = []
    for task_id, r1 in r1_all.items():
        labeled_path = r1["task_dir"] / "labeled.png"
        if not force and labeled_path.is_file():
            if verbose:
                print(f"[skip] {suite} task{task_id}: {labeled_path} exists", flush=True)
            done.append(r1["task_dir"])
            continue
        try:
            # exclude this task's own ref so we use a DIFFERENT task's example
            ref_for_task = {n: v for n, v in noun_ref.items() if v[0] != task_id}
            labels_pert = round2_task(r1, ref_for_task, vdm_args=vdm_args, verbose=verbose)
            labeled = draw_labels(r1["ready"], list(r1["labels_base"]) + list(labels_pert))
            labeled.save(labeled_path)
            done.append(r1["task_dir"])
            if verbose:
                print(f"[done] {suite} task{task_id} -> {labeled_path}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL R2] {suite} task{task_id}: {e}", flush=True)
    print(f"\n[done] {suite}: {len(done)}/{n_tasks} labeled", flush=True)
    return done
