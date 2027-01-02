"""Helpers for the per-task perception code (``perceive_taskN.py``) + its harness.

The perception itself is the codex-written ``perceive_taskN.py``; this module only
provides what it and the harness share: ``prompts.json`` I/O, mask helpers,
``_ground_single`` (SAM3 text mask + Molmo point for one named object), and the
overlay rendering the verifier looks at. Nothing here hard-codes a decision
threshold — the caller (codex) chooses them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw

from harnesspai.primitives.perception.geometry import mask_centroid

# At most this many candidate phrasings per object survive (codex is told to keep
# the list short + high-hit-rate; we hard-cap here as a backstop). Order = priority.
_MAX_PHRASINGS = 5


def _cap(phrases: list[str] | None, fallback: str = "") -> list[str]:
    """First _MAX_PHRASINGS phrasings (order = priority), or [fallback]."""
    out = [p for p in (phrases or []) if p]
    if not out and fallback:
        out = [fallback]
    return out[:_MAX_PHRASINGS]


# --------------------------------------------------------------------------- #
# prompts.json — the evolving per-task prompt file (codex edits this)
# --------------------------------------------------------------------------- #
def seed_prompts(targets: dict[str, Any]) -> dict[str, Any]:
    """Build an initial prompts.json from parsed {nouns, relations}.

    Each noun seeds a single default phrasing ("the <noun>"); each relation seeds
    target/landmark/sam phrasings. ``persistent`` starts empty — codex adds static
    landmarks (plate/stove/...) to it over evolution rounds. codex keeps every
    phrasing list to <= _MAX_PHRASINGS high-hit candidates.
    """
    nouns = {n: [f"the {n}"] for n in targets.get("nouns", [])}
    relations: dict[str, Any] = {}
    for r in targets.get("relations", []):
        key = f"{r['obj']} {r['relation']} {r['landmark']}"
        relations[key] = {
            "target_query": [f"the {r['obj']}"],
            "landmark_query": [f"the {r['landmark']}"],
            "sam_text": [r["landmark"], f"the {r['landmark']}"],
        }
    return {"nouns": nouns, "relations": relations, "persistent": [], "notes": ""}


def load_prompts(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _json_default(o: Any) -> Any:
    """JSON encoder fallback for numpy scalars/arrays leaking into results."""
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def json_dumps(obj: Any, **kw: Any) -> str:
    """``json.dumps`` with numpy-safe default + our standard formatting."""
    kw.setdefault("ensure_ascii", False)
    kw.setdefault("indent", 2)
    kw.setdefault("default", _json_default)
    return json.dumps(obj, **kw)


def save_prompts(path: Path, prompts: dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json_dumps(prompts), encoding="utf-8")


# --------------------------------------------------------------------------- #
# geometry helpers
# --------------------------------------------------------------------------- #
def _mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    rows, cols = np.where(mask)
    return int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())


def _point_in_mask(point: tuple[int, int], mask: np.ndarray) -> bool:
    x, y = int(point[0]), int(point[1])
    h, w = mask.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        return False
    return bool(mask[y, x])


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection-over-union of two boolean masks (0 if disjoint)."""
    inter = int(np.logical_and(a, b).sum())
    if inter == 0:
        return 0.0
    return inter / int(np.logical_or(a, b).sum())


def _mask_centroid_in(mask: np.ndarray) -> tuple[int, int]:
    """A pixel inside the mask closest to its centroid (centroid itself if inside).

    ``mask_centroid`` returns (col=x, row=y); a concave mask's centroid can fall
    outside, so we snap to the nearest inside-pixel.
    """
    cx, cy = mask_centroid(mask)
    x, y = int(cx), int(cy)
    if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and bool(mask[y, x]):
        return x, y
    ys, xs = np.where(mask)
    if not len(xs):
        return x, y
    j = int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))
    return int(xs[j]), int(ys[j])


def _mask_to_crop(frame_rgb: np.ndarray, mask: np.ndarray, pad: int = 12):
    """Crop the frame to the mask's bbox (with padding) as a PIL Image, or None."""
    if mask is None or not mask.any():
        return None
    x0, y0, x1, y1 = _mask_bbox(mask)
    h, w = frame_rgb.shape[:2]
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(w, x1 + pad + 1), min(h, y1 + pad + 1)
    return Image.fromarray(np.ascontiguousarray(frame_rgb[y0:y1, x0:x1])).convert("RGB")


# --------------------------------------------------------------------------- #
# grounding one object (SAM3 text mask + Molmo point + in-mask)
# --------------------------------------------------------------------------- #
def _ground_single(
    frame_rgb: np.ndarray,
    pil: Image.Image,
    name: str,
    molmo_phrases: list[str],
    sam_phrases: list[str],
    *,
    sam_text_fn: Callable,
    molmo_fn: Callable,
    located_min_score: float,
    persist_cache: dict[str, Any] | None = None,
    is_persistent: bool = False,
) -> dict[str, Any]:
    """Localize one named object. Returns a result dict (mask kept for overlay).

    * SAM3 text mask: best score across ``sam_phrases``.
    * Molmo point: first ``molmo_phrases`` phrasing that returns a point.
    * ``point_in_mask``: does the Molmo point fall inside this object's own mask.
    * ``located``: mask found with SAM score >= ``located_min_score`` — the caller
      picks this from the scores it sees (``sam_score`` is returned raw).
    * Persistence: if ``is_persistent`` and this frame fails to locate it, reuse
      the cached point/mask (``from_cache=True``); on success, refresh the cache.
    """
    molmo_phrases = _cap(molmo_phrases, f"the {name}")
    sam_phrases = _cap(sam_phrases, name)

    mask = None
    score = -1.0
    sam_text = ""
    for text in sam_phrases:
        for m in (sam_text_fn(frame_rgb, text) or []):
            if float(m.get("score", 0.0)) > score:
                score = float(m["score"])
                mask = m["mask"]
                sam_text = text

    point: tuple[int, int] | None = None
    used = ""
    for phrase in molmo_phrases:
        pts = molmo_fn(pil, [phrase])
        xy = pts.get(phrase)
        if xy and xy[0] is not None and xy[1] is not None:
            point = (int(xy[0]), int(xy[1]))
            used = phrase
            break

    located = bool(mask is not None and mask.any() and score >= located_min_score)
    in_mask = bool(point is not None and mask is not None and _point_in_mask(point, mask))
    from_cache = False

    if is_persistent and persist_cache is not None:
        if located or point is not None:
            # refresh the cache with this frame's fresh localization
            persist_cache[name] = {"point": point, "mask": mask,
                                   "sam_text": sam_text, "sam_score": score}
        elif name in persist_cache:
            # occluded this frame — reuse the last good localization
            cached = persist_cache[name]
            point = point or cached.get("point")
            mask = cached.get("mask")
            sam_text = cached.get("sam_text", sam_text)
            score = cached.get("sam_score", score)
            located = bool(mask is not None and mask.any())
            in_mask = bool(point is not None and mask is not None
                           and _point_in_mask(point, mask))
            from_cache = True

    return {
        "name": name, "point": point, "phrasing": used,
        "sam_text": sam_text, "sam_score": round(score, 3),
        "point_in_mask": in_mask, "located": located,
        "found": point is not None, "from_cache": from_cache,
        "persistent": is_persistent,
        "mask": mask,   # kept for overlay; stripped before JSON dump
    }




def _split_rel_key(key: str) -> tuple[str, str, str]:
    """'chocolate pudding right_of plate' -> (obj, relation, landmark).

    The relation token is the single underscore-or-known-word in the middle; we
    match against the known relation vocabulary to split robustly.
    """
    rels = ("right_of", "left_of", "front_of", "next_to", "between",
            "behind", "on", "in")
    for rel in rels:
        token = f" {rel} "
        if token in key:
            obj, landmark = key.split(token, 1)
            return obj.strip(), rel, landmark.strip()
    # fallback: split on whitespace (obj rel landmark)
    parts = key.split()
    if len(parts) >= 3:
        return parts[0], parts[1], " ".join(parts[2:])
    return key, "on", ""


# --------------------------------------------------------------------------- #
# overlay rendering (for Gemini verification + human inspection)
# --------------------------------------------------------------------------- #
_NOUN_COLORS = [
    (255, 64, 64), (64, 200, 64), (64, 128, 255), (255, 200, 0),
    (255, 64, 255), (0, 220, 220), (255, 140, 0), (160, 120, 255),
]


def render_overlay(frame_rgb: np.ndarray, result: dict[str, Any]) -> Image.Image:
    """Draw object points (nouns + full-frame inventory) + relation landmark masks.

    A ``*`` suffix marks a localization reused from the persist cache (the
    object was occluded this frame).
    """
    base = Image.fromarray(np.ascontiguousarray(frame_rgb)).convert("RGB")
    arr = np.array(base)

    # translucent landmark masks (per relation)
    for i, r in enumerate(result.get("relations", [])):
        m = r.get("landmark_mask")
        if m is not None and m.shape[:2] == arr.shape[:2] and m.any():
            color = np.array(_NOUN_COLORS[i % len(_NOUN_COLORS)], dtype=np.float32)
            arr[m] = (0.55 * arr[m] + 0.45 * color).astype(np.uint8)
    # translucent noun masks (SAM3 per-noun)
    for i, n in enumerate(result.get("nouns", [])):
        m = n.get("noun_mask")
        if m is not None and m.shape[:2] == arr.shape[:2] and m.any():
            color = np.array(_NOUN_COLORS[i % len(_NOUN_COLORS)], dtype=np.float32)
            arr[m] = (0.65 * arr[m] + 0.35 * color).astype(np.uint8)
    over = Image.fromarray(arr)
    draw = ImageDraw.Draw(over)

    # full-frame inventory points first (faint gray, small) — task-relevant ones
    # are re-drawn colored below, so distractors stay visible but unobtrusive.
    for inv in result.get("inventory", []):
        if inv.get("task_relevant"):
            continue
        p = inv.get("point")
        if not p:
            continue
        x, y = int(p[0]), int(p[1])
        tag = "*" if inv.get("from_cache") else ""
        draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(180, 180, 180),
                     outline=(60, 60, 60))
        draw.text((x + 5, y - 5), inv["name"] + tag, fill=(200, 200, 200))

    # noun points
    for i, n in enumerate(result.get("nouns", [])):
        p = n.get("point")
        if not p:
            continue
        color = _NOUN_COLORS[i % len(_NOUN_COLORS)]
        x, y = int(p[0]), int(p[1])
        tag = ("*" if n.get("from_cache") else "") + ("(id)" if n.get("identified") else "")
        draw.ellipse([x - 5, y - 5, x + 5, y + 5], fill=color, outline=(255, 255, 255))
        draw.text((x + 7, y - 6), n["noun"] + tag, fill=color)

    # relation object points (draw with an 'x' marker + label)
    for i, r in enumerate(result.get("relations", [])):
        p = r.get("obj_point")
        if not p:
            continue
        color = _NOUN_COLORS[i % len(_NOUN_COLORS)]
        x, y = int(p[0]), int(p[1])
        draw.line([x - 6, y - 6, x + 6, y + 6], fill=color, width=2)
        draw.line([x - 6, y + 6, x + 6, y - 6], fill=color, width=2)
        draw.text((x + 7, y + 4), f"{r['obj']}→{r['relation']}", fill=color)
    return over


def strip_masks(result: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-serializable copy (drops the numpy mask arrays)."""
    out = {k: v for k, v in result.items() if k != "_all_masks"}
    out["nouns"] = [
        {k: v for k, v in n.items() if k != "noun_mask"}
        for n in result.get("nouns", [])
    ]
    out["inventory"] = [
        {k: v for k, v in inv.items() if k != "inv_mask"}
        for inv in result.get("inventory", [])
    ]
    out["relations"] = [
        {k: v for k, v in r.items() if k != "landmark_mask"}
        for r in result.get("relations", [])
    ]
    return out
