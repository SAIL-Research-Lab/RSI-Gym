"""Gemini verification of a perception result on one ready-frame.

Gemini is shown the overlay image (Molmo noun points + relation landmark masks
drawn on the ready-frame) plus a JSON summary of what the perception pass
reported, and judges each noun / relation as pass/fail with a one-line reason.
This pass/fail is the sole convergence signal for the codex evolution loop.

Routing mirrors ``create_graph/gemini_watch.py`` — Gemini over the gpt-style
gateway, image sent inline as a base64 PNG data URL.
"""

from __future__ import annotations

import base64
import io
import json
import re
from typing import Any

import numpy as np
from PIL import Image

from harnesspai.agents.vlm import build_vdm_args
from harnesspai.evolution.stages.perception.perceive import json_dumps
from harnesspai.evolution.stages.perception.prompts import (
    GEMINI_IDENTIFY_PROMPT,
    GEMINI_INVENTORY_PROMPT,
    GEMINI_VERIFY_PROMPT,
)
from harnesspai.agents.vlm import ModelQueryArgs, query_model


def _img_data_url(img: Image.Image | np.ndarray) -> str:
    if isinstance(img, np.ndarray):
        img = Image.fromarray(np.ascontiguousarray(img)).convert("RGB")
    with io.BytesIO() as buf:
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def _targets_summary(result: dict[str, Any]) -> str:
    """Compact JSON of the reported nouns/inventory/relations for the verifier."""
    nouns = [{"noun": n["noun"], "point": n.get("point"),
              "phrasing": n.get("phrasing"), "found": n.get("found"),
              "sam_text": n.get("sam_text"), "sam_score": n.get("sam_score"),
              "point_in_mask": n.get("point_in_mask"),
              "from_cache": n.get("from_cache")}
             for n in result.get("nouns", [])]
    inv = [{"name": o["name"], "point": o.get("point"),
            "located": o.get("located"), "point_in_mask": o.get("point_in_mask"),
            "task_relevant": o.get("task_relevant"),
            "from_cache": o.get("from_cache")}
           for o in result.get("inventory", [])]
    rels = [{"obj": r["obj"], "relation": r["relation"], "landmark": r["landmark"],
             "obj_point": r.get("obj_point"),
             "obj_located": r.get("obj_located"),
             "landmark_located": r.get("landmark_located"),
             "landmark_score": r.get("landmark_score"),
             "landmark_from_cache": r.get("landmark_from_cache"),
             "geometry_detail": r.get("geometry_detail")}
            for r in result.get("relations", [])]
    return json_dumps({"nouns": nouns, "inventory": inv, "relations": rels})


def _extract_json(text: str) -> dict[str, Any]:
    """Parse the model's JSON object from a possibly prose-wrapped/fenced reply.

    Takes the first ``{`` to the last ``}`` and parses that. On failure the raw
    candidate is included in the error (a truncated reply means max_tokens was
    hit — bump it rather than trying to repair half-JSON here).
    """
    if not text:
        raise ValueError("empty response")
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        candidate = fenced.group(1)
    else:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError(f"no JSON object in response: {text[:400]!r}")
        candidate = text[start:end + 1]
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"could not parse verify JSON ({e}); candidate[:400]={candidate[:400]!r}"
        ) from e
    if not isinstance(obj, dict):
        raise ValueError(f"verify JSON not an object: {obj}")
    return obj


def list_inventory(
    frame: Image.Image | np.ndarray,
    task_language: str,
    *,
    vdm_args: ModelQueryArgs | None = None,
) -> list[dict[str, Any]]:
    """Ask Gemini to enumerate every visible object in the ready-frame.

    Returns a list of ``{"name", "description", "likely_static"}`` dicts (empty on
    failure). Used once per task to build the perception grounding set.
    """
    vdm_args = vdm_args or build_vdm_args(max_tokens=4096)
    instruction = GEMINI_INVENTORY_PROMPT.format(task=task_language)
    prompt = [
        {"role": "system", "content": (
            "You catalogue every visible object in a robot scene. Return STRICT "
            "JSON only.")},
        {"role": "user", "content": [
            {"type": "text", "text": instruction},
            {"type": "image_url", "image_url": {"url": _img_data_url(frame)}},
        ]},
    ]
    out = query_model(vdm_args, prompt)
    text = out.get("content", "") if isinstance(out, dict) else str(out)
    try:
        obj = _extract_json(text)
    except (ValueError, json.JSONDecodeError):
        return []
    objs = obj.get("objects", []) or []
    return [o for o in objs if isinstance(o, dict) and o.get("name")]


def identify_crops(
    crops: list[Any],
    candidate_nouns: list[str],
    *,
    vdm_args: ModelQueryArgs | None = None,
) -> list[dict[str, Any]]:
    """Disambiguate visually similar task nouns by reading each cropped mask.

    SAM3 first segments every candidate instance; for masks that several noun
    queries could claim, this shows Gemini each crop (in index order) and asks it
    to assign each to exactly one candidate noun (or ``"unknown"``). Replaces
    Molmo point-detection when Molmo returns the same pixel for two queries.

    Returns a list of ``{"index","name","confidence","reason"}`` (empty on
    failure). Crops not mentioned in the reply are filled with ``name="unknown"``.
    """
    if not crops or not candidate_nouns:
        return []
    vdm_args = vdm_args or build_vdm_args()
    candidates = ", ".join(candidate_nouns)
    instruction = GEMINI_IDENTIFY_PROMPT.format(
        n_crops=len(crops), candidates=candidates)
    content: list[dict[str, Any]] = [{"type": "text", "text": instruction}]
    for c in crops:
        content.append({"type": "image_url", "image_url": {"url": _img_data_url(c)}})
    prompt = [
        {"role": "system", "content": (
            "You identify which task object a cropped region shows, using label "
            "text / color / shape. Return STRICT JSON only.")},
        {"role": "user", "content": content},
    ]
    out = query_model(vdm_args, prompt)
    text = out.get("content", "") if isinstance(out, dict) else str(out)
    try:
        obj = _extract_json(text)
    except ValueError:
        return []
    named = {int(c.get("index", -1)): c for c in (obj.get("crops", []) or [])
             if isinstance(c, dict)}
    result = []
    for i in range(len(crops)):
        c = named.get(i, {})
        result.append({
            "index": i,
            "name": c.get("name", "unknown"),
            "confidence": float(c.get("confidence", 0.0)),
            "reason": c.get("reason", ""),
        })
    return result


def verify_frame(
    overlay: Image.Image | np.ndarray,
    task_language: str,
    result: dict[str, Any],
    *,
    labeled_image: Image.Image | np.ndarray | None = None,
    vdm_args: ModelQueryArgs | None = None,
) -> dict[str, Any]:
    """Ask Gemini to judge each noun/relation. Returns the verdict dict.

    Verdict shape::
        {"nouns": [{"noun","pass","reason"}],
         "relations": [{"obj","relation","landmark","pass","reason"}],
         "all_pass": bool}

    If ``labeled_image`` (the 2_perception/scene_label gold-standard annotated frame, with
    each object's bbox + name drawn) is given, it is sent ALONGSIDE the overlay
    so Gemini can check the perception points against the ground-truth labels —
    this catches misidentifications that overlay-only judging misses (a point on
    a wrong look-alike object that happens to look right).

    If the model omits ``all_pass`` we recompute it from the per-item passes.
    """
    vdm_args = vdm_args or build_vdm_args(max_tokens=4096)
    has_lab = bool(labeled_image)
    instruction = GEMINI_VERIFY_PROMPT.format(
        task=task_language, targets_json=_targets_summary(result),
        has_labeled_clause=(
            "\nA SECOND image is also attached: the GROUND-TRUTH labeled frame "
            "with each object's bbox + name. CROSS-CHECK every perception point "
            "against it." if has_lab else ""),
        has_labeled_check=(
            "\nCROSS-CHECK each point against the ground-truth labeled image: if "
            "the dot is NOT on the bbox of the object named by that noun, it is "
            "a FAIL (even if it lands on a plausible look-alike)." if has_lab else ""))
    content: list[dict[str, Any]] = [{"type": "text", "text": instruction}]
    content.append({"type": "image_url", "image_url": {"url": _img_data_url(overlay)}})
    if labeled_image is not None:
        content.append({"type": "text", "text": (
            "The SECOND image is the GROUND-TRUTH labeled frame (each object's "
            "bbox + name). Use it to check whether each perception point/mask is "
            "on the CORRECT object — a point on the wrong object (even a "
            "look-alike) is a FAIL, even if it looks plausible in the overlay.")})
        content.append({"type": "image_url", "image_url": {"url": _img_data_url(labeled_image)}})
    prompt = [
        {"role": "system", "content": (
            "You verify whether a perception system pointed at the right objects "
            "and got spatial relations right. Be strict. Return STRICT JSON only.")},
        {"role": "user", "content": content},
    ]
    out = query_model(vdm_args, prompt)
    text = out.get("content", "") if isinstance(out, dict) else str(out)
    obj = _extract_json(text)

    noun_verdicts = obj.get("nouns", []) or []
    rel_verdicts = obj.get("relations", []) or []
    computed = (all(bool(n.get("pass")) for n in noun_verdicts) and
                all(bool(r.get("pass")) for r in rel_verdicts) and
                (len(noun_verdicts) > 0 or len(rel_verdicts) > 0))
    obj["all_pass"] = bool(obj.get("all_pass", computed)) and computed
    obj.setdefault("nouns", noun_verdicts)
    obj.setdefault("relations", rel_verdicts)
    return obj


def collect_failures(verdict: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten a verdict into a list of failed items (for the codex prompt)."""
    fails: list[dict[str, Any]] = []
    for n in verdict.get("nouns", []):
        if not n.get("pass"):
            fails.append({"kind": "noun", "target": n.get("noun"),
                          "reason": n.get("reason", "")})
    for r in verdict.get("relations", []):
        if not r.get("pass"):
            fails.append({"kind": "relation",
                          "target": f"{r.get('obj')} {r.get('relation')} {r.get('landmark')}",
                          "reason": r.get("reason", "")})
    return fails
