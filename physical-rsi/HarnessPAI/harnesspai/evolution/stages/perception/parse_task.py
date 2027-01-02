"""Decompose an ``original`` LIBERO-10 instruction into nouns + relations.

The perception pass must ground two kinds of targets:

  * **nouns** — physical objects to point Molmo at (``white mug``, ``left
    plate``, ``chocolate pudding`` …), keeping the disambiguating modifiers.
  * **relations** — the spatial relations the goal state asserts, as
    ``{obj, relation, landmark}`` triples (``chocolate pudding right_of
    plate``, ``moka pot on stove`` …).

The ``original`` instruction text comes from
``memory/task/data/libero/libero_10/task_prompts.json`` (keyed by ``task_id``).
Parsing is done by the same Gemini used elsewhere; a task fails loudly if
the LLM output can't be parsed (no silent empty target list).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from harnesspai.agents.vlm import build_vdm_args
from harnesspai.evolution.stages.perception.prompts import PARSE_TASK_PROMPT
from harnesspai.agents.vlm import ModelQueryArgs, query_model

from harnesspai import config

TASK_PROMPTS_JSON = config.TASK_MEMORY_DIR / "libero" / "libero_10" / "task_prompts.json"


# --------------------------------------------------------------------------- #
# original instruction lookup
# --------------------------------------------------------------------------- #
def instruction_for(task_id: int, field: str = "original",
                    prompts_json: Path | None = None) -> str:
    """Return the instruction text for a libero_10 task id.

    ``field`` selects ``original`` (base suite) or ``task_perturbed`` (LIBERO-PRO
    task-perturbation suite). swap uses the same ``original`` instruction (swap
    perturbs positions, not objects).
    """
    path = Path(prompts_json or TASK_PROMPTS_JSON)
    entries = json.loads(path.read_text(encoding="utf-8"))
    for e in entries:
        if int(e.get("task_id", -1)) == task_id:
            if field not in e:
                raise KeyError(f"field {field!r} not in task{task_id} entry of {path}")
            return str(e[field])
    raise KeyError(f"task_id {task_id} not in {path}")


# back-compat alias
def original_instruction(task_id: int, prompts_json: Path | None = None) -> str:
    return instruction_for(task_id, "original", prompts_json)


# --------------------------------------------------------------------------- #
# instruction -> {nouns, relations}
# --------------------------------------------------------------------------- #
def _extract_json(text: str) -> dict[str, Any]:
    if not text:
        raise ValueError("empty response")
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    if not fenced:
        m = re.search(r"\{.*\}", candidate, re.DOTALL)
        if m:
            candidate = m.group(0)
    obj = json.loads(candidate)
    if not isinstance(obj, dict) or "nouns" not in obj:
        raise ValueError(f"parse JSON missing 'nouns': {obj}")
    obj.setdefault("relations", [])
    return obj


def parse_instruction(
    task_language: str,
    *,
    vdm_args: ModelQueryArgs | None = None,
) -> dict[str, Any]:
    """Parse one instruction into ``{"nouns": [...], "relations": [...]}``.

    Uses Gemini (text-only) through the VLM gateway. Raises ``RuntimeError`` if
    the response can't be parsed — the caller must not proceed with an empty
    target list.
    """
    vdm_args = vdm_args or build_vdm_args()
    prompt = [
        {"role": "system", "content": (
            "You extract grounding targets (objects + spatial relations) from "
            "robot instructions. Return STRICT JSON only.")},
        {"role": "user", "content": PARSE_TASK_PROMPT.format(task=task_language)},
    ]
    out = query_model(vdm_args, prompt)
    text = out.get("content", "") if isinstance(out, dict) else str(out)
    try:
        obj = _extract_json(text)
    except ValueError as e:
        raise RuntimeError(f"could not parse task decomposition: {e}") from e

    # normalize
    nouns = [str(n).strip().lower() for n in obj.get("nouns", []) if str(n).strip()]
    relations = []
    for r in obj.get("relations", []):
        if not isinstance(r, dict):
            continue
        o, rel, lm = r.get("obj"), r.get("relation"), r.get("landmark")
        if o and rel and lm:
            relations.append({
                "obj": str(o).strip().lower(),
                "relation": str(rel).strip().lower().replace(" ", "_"),
                "landmark": str(lm).strip().lower(),
            })
    # dedupe nouns preserving order
    seen: set[str] = set()
    nouns = [n for n in nouns if not (n in seen or seen.add(n))]
    return {"nouns": nouns, "relations": relations}


def parse_task(
    task_id: int,
    *,
    prompts_json: Path | None = None,
    instruction_field: str = "original",
    vdm_args: ModelQueryArgs | None = None,
) -> dict[str, Any]:
    """Convenience: task_id -> instruction -> parsed targets.

    ``instruction_field`` = ``original`` (base) or ``task_perturbed`` (task suite).
    """
    lang = instruction_for(task_id, instruction_field, prompts_json)
    parsed = parse_instruction(lang, vdm_args=vdm_args)
    parsed["task_id"] = task_id
    parsed["instruction"] = lang
    return parsed
