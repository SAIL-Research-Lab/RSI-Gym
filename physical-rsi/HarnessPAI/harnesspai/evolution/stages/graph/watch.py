"""① Gemini video understanding: expert mp4 -> structured phase list.

Gemini (configs/models.yaml ``vlm``) is the only model on the
OpenAI-compatible gateway that accepts ``video_url`` mp4 input, so it owns the
"watch the trajectory" step. Routing mirrors
``harnesspai.agents.vlm.build_vdm_args`` — a Gemini VLM MUST go
through the gpt-style gateway, never the Anthropic endpoint.

The video is sent inline as a ``data:video/mp4;base64,...`` URL (via
``harnesspai.agents.vlm.mp4_to_data_url``). Gemini returns a JSON phase
list; :func:`watch_expert` parses it defensively (strips markdown fences, falls
back to a best-effort parse).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from harnesspai.evolution.stages.graph.prompts import GEMINI_WATCH_PROMPT
from harnesspai.agents.vlm import (
    ModelQueryArgs,
    build_vdm_args,
    mp4_to_data_url,
    query_model,
)


def _extract_json(text: str) -> dict[str, Any]:
    """Parse the JSON object out of a model response that may have fences/prose."""
    if not text:
        raise ValueError("empty response from gemini")
    # strip ```json ... ``` fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    # otherwise grab the first {...} block
    if not fenced:
        m = re.search(r"\{.*\}", candidate, re.DOTALL)
        if m:
            candidate = m.group(0)
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError as e:
        raise ValueError(f"could not parse JSON from gemini response: {e}\n---\n{text[:800]}") from e
    if not isinstance(obj, dict) or "phases" not in obj:
        raise ValueError(f"gemini JSON missing 'phases' key: {obj}")
    return obj


def watch_expert(
    video_path: str | Path,
    vdm_args: ModelQueryArgs | None = None,
    *,
    instruction: str = GEMINI_WATCH_PROMPT,
) -> dict[str, Any]:
    """Watch the expert mp4 with Gemini and return the parsed phase dict.

    Returns ``{"phases": [...], "summary": "..."}``. Raises ``RuntimeError`` on
    a network/parse failure so the caller can decide whether to fall back.
    """
    vdm_args = vdm_args or build_vdm_args()
    data_url = mp4_to_data_url(video_path)
    prompt = [
        {
            "role": "system",
            "content": (
                "You analyze robot execution videos. Decompose the demonstration "
                "into ordered manipulation phases. Return STRICT JSON only."
            ),
        },
        {"role": "user", "content": [
            {"type": "text", "text": instruction},
            {"type": "video_url", "video_url": {"url": data_url}},
        ]},
    ]
    out = query_model(vdm_args, prompt)
    text = out.get("content", "") if isinstance(out, dict) else str(out)
    try:
        return _extract_json(text)
    except ValueError as e:
        raise RuntimeError(f"gemini watch failed to parse: {e}") from e
