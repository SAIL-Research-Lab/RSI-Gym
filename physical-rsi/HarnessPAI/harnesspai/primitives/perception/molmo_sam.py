"""Perception skill: Molmo points at a named object, SAM3 segments it.

The ONLY look-alike disambiguation strategy is pointing: a name-aware detector
(Molmo) is asked for the instance by its task name ("the alphabet soup" vs "the
tomato sauce") and SAM3 point-prompt segments exactly what is under that point.
No colour calibration, no size/aspect heuristics, no VLM call at runtime.

  * ``ground_by_molmo_sam_point`` — Molmo points at each noun by name → SAM3
    point-prompt mask. Use for look-alike noun groups.
  * ``segment_at_point`` — SAM3 point-prompt at one pixel (e.g. a part: a drawer
    handle, a cabinet knob).
  * ``ground_single`` — SAM3 text mask + Molmo point for a singleton object
    (basket, plate, stove) that has no look-alike.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from PIL import Image


# --------------------------------------------------------------------------- #
# low-level mask helpers (self-contained, no dep on perceive package privates)
# --------------------------------------------------------------------------- #
def mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    rows, cols = np.where(mask)
    return int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    if inter == 0:
        return 0.0
    return inter / int(np.logical_or(a, b).sum())


def mask_centroid_in(mask: np.ndarray) -> tuple[int, int]:
    ys, xs = np.where(mask)
    if not len(xs):
        return (0, 0)
    cx, cy = float(xs.mean()), float(ys.mean())
    x, y = int(cx), int(cy)
    if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and bool(mask[y, x]):
        return x, y
    j = int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))
    return int(xs[j]), int(ys[j])


def mask_to_crop(frame_rgb: np.ndarray, mask: np.ndarray, pad: int = 25):
    if mask is None or not mask.any():
        return None
    x0, y0, x1, y1 = mask_bbox(mask)
    h, w = frame_rgb.shape[:2]
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(w, x1 + pad + 1), min(h, y1 + pad + 1)
    return Image.fromarray(np.ascontiguousarray(frame_rgb[y0:y1, x0:x1])).convert("RGB")


# --------------------------------------------------------------------------- #
# SAM point-prompted segmentation (finer-grained than text prompt)
# --------------------------------------------------------------------------- #
def segment_at_point(
    frame_rgb: np.ndarray,
    point: tuple[int, int],
    sam_point_fn: Callable,
    *,
    n_masks: int = 1,
) -> np.ndarray | None:
    """Segment the object AT a given point via SAM3 point-prompt.

    More precise than text-prompt segmentation: given a pixel (e.g. from Molmo),
    SAM3 returns the mask of the object under that point. Useful when text-prompt
    SAM3 misses an object or returns fragments — point-prompt locks onto the
    actual object at that location.

    Args:
      frame_rgb: HxWx3 uint8 RGB array.
      point: (x, y) pixel — e.g. a Molmo point or a click.
      sam_point_fn: SAM3 point-prompt function (init_sam3_point_prompt()).
      n_masks: SAM3 may return multiple masks (ambiguous); pick the best by score.

    Returns the best-score mask (bool ndarray) or None.
    """
    try:
        results = sam_point_fn(frame_rgb, point)
    except Exception:  # noqa: BLE001
        return None
    if not results:
        return None
    # pick best score
    results.sort(key=lambda r: float(r.get("score", 0.0)), reverse=True)
    mask = results[0]["mask"]
    return mask if mask is not None and mask.any() else None


def ground_by_molmo_sam_point(
    frame_rgb: np.ndarray,
    nouns: list[str],
    molmo_fn: Callable,
    sam_point_fn: Callable,
    *,
    molmo_phrases: dict[str, list[str]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Ground nouns via Molmo point → SAM3 point-prompt mask (finer-grained).

    For each noun: Molmo points at it (reliable object finder) → SAM3 point-
    prompt segments the precise mask at that point (reliable mask). This combines
    Molmo's pointing with SAM's precise segmentation — finer-grained than text-
    prompt SAM3, and disambiguates look-alikes because Molmo points at the RIGHT
    object by name.

    Args:
      nouns: nouns to ground.
      molmo_fn: Molmo det_fn(pil, [objs]) -> {obj: (x,y)}.
      sam_point_fn: SAM3 point-prompt fn (init_sam3_point_prompt()).
      molmo_phrases: {noun: [phrasings]} for Molmo queries.

    Returns {noun: {point, point_in_mask, found, mask, grounding:"molmo_sam_point"}}.
    """
    pil = Image.fromarray(np.ascontiguousarray(frame_rgb)).convert("RGB")
    molmo_phrases = molmo_phrases or {}
    out: dict[str, dict[str, Any]] = {}
    for noun in nouns:
        phrases = molmo_phrases.get(noun) or [f"the {noun}", noun]
        point = None
        for phrase in phrases:
            pts = molmo_fn(pil, [phrase])
            if pts:
                xy = pts.get(phrase)
                if xy and xy[0] is not None and xy[1] is not None:
                    point = (int(xy[0]), int(xy[1]))
                    break
        if point is None:
            out[noun] = {"point": None, "point_in_mask": False, "found": False,
                         "mask": None, "grounding": "molmo_sam_point"}
            continue
        mask = segment_at_point(frame_rgb, point, sam_point_fn)
        out[noun] = {
            "point": [point[0], point[1]],
            "point_in_mask": mask is not None,
            "found": True,
            "located": mask is not None,
            "mask": mask,
            "grounding": "molmo_sam_point",
        }
    return out


# --------------------------------------------------------------------------- #
# non-look-alike singleton (basket/plate/stove): SAM3 mask + Molmo point
# --------------------------------------------------------------------------- #
def ground_single(
    frame_rgb: np.ndarray,
    name: str,
    molmo_phrases: list[str],
    sam_phrases: list[str],
    sam_text_fn: Callable,
    molmo_fn: Callable,
    *,
    located_min_score: float,
) -> dict[str, Any]:
    """Ground a NON-look-alike noun via SAM3 text mask + Molmo point.

    ``located_min_score``: the SAM score at/above which the mask counts as the
    object being there. No default — the caller picks it from the scores it
    observes (``sam_score`` is returned raw)."""
    pil = Image.fromarray(np.ascontiguousarray(frame_rgb)).convert("RGB")
    mask_candidates: list[tuple[float, np.ndarray, str]] = []
    for text in (sam_phrases or [name]):
        for m in (sam_text_fn(frame_rgb, text) or []):
            candidate_mask = np.asarray(m.get("mask"), dtype=bool)
            if candidate_mask.shape != frame_rgb.shape[:2] or not candidate_mask.any():
                continue
            mask_candidates.append(
                (float(m.get("score", 0.0)), candidate_mask, text)
            )
    point = None
    used = ""
    for phrase in (molmo_phrases or [f"the {name}"]):
        pts = molmo_fn(pil, [phrase])
        xy = pts.get(phrase)
        if xy and xy[0] is not None and xy[1] is not None:
            point = (int(xy[0]), int(xy[1]))
            used = phrase
            break

    selected = max(mask_candidates, default=None, key=lambda item: item[0])
    if point is not None:
        point_candidates = [
            item
            for item in mask_candidates
            if 0 <= point[0] < item[1].shape[1]
            and 0 <= point[1] < item[1].shape[0]
            and item[1][point[1], point[0]]
        ]
        if point_candidates:
            selected = max(point_candidates, key=lambda item: item[0])

    if selected is None:
        score, mask, sam_text = -1.0, None, ""
    else:
        score, mask, sam_text = selected
    located = bool(mask is not None and score >= located_min_score)
    in_mask = bool(point is not None and mask is not None
                   and 0 <= point[0] < mask.shape[1] and 0 <= point[1] < mask.shape[0]
                   and mask[point[1], point[0]])
    if point is None and located:
        point = mask_centroid_in(mask)
        in_mask = True
    return {
        "point": list(point) if point else None,
        "point_in_mask": in_mask,
        "found": point is not None,
        "located": located,
        "mask": mask,
        "sam_text": sam_text,
        "sam_score": round(score, 3),
        "phrasing": used,
        "grounding": "sam_text_centroid" if point and not used else "molmo",
    }
