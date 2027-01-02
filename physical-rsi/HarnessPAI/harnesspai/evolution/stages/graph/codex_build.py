"""Codex (OpenAI CLI) graph synthesis: phase list + keyframes -> graph JSON.

Drives the OpenAI Codex CLI (``codex exec --json``). Contract:
given Gemini's phase list + the task language + sampled keyframe PNGs, emit the
final graph JSON in the canonical schema.

Codex reads the keyframes via the ``-i/--image`` flag (codex 0.141+ supports
attaching images to the initial prompt). The prompt is the same
``BUILD_PROMPT`` (the schema is agent-agnostic); the build-action-graph
skill's rules are embedded in it.

Codex has no "skill" system, so the skill's hard rule (one perceive node at the
head) is stated in the prompt and enforced structurally by
``canonicalize_with_perceive`` regardless of what Codex emits.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from harnesspai.evolution.stages.graph.prompts import BUILD_PROMPT, KEYFRAMES_BLOCK
from harnesspai.agents.codex import DEFAULT_MODEL, run_codex  # configs/models.yaml `coder`


def _extract_graph_json(text: str) -> dict[str, Any]:
    """Parse the graph JSON out of Codex's final agent_message text."""
    if not text:
        raise ValueError("empty response from codex")
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    if not fenced:
        m = re.search(r"\{.*\}", candidate, re.DOTALL)
        if m:
            candidate = m.group(0)
    obj = json.loads(candidate)
    if not isinstance(obj, dict) or "nodes" not in obj or "edges" not in obj:
        raise ValueError(f"codex JSON missing nodes/edges: {list(obj)}")
    return obj


def build_graph_with_codex(
    *,
    task: str,
    phases_json: str | dict,
    keyframe_paths: list[Path] | None = None,
    model: str | None = DEFAULT_MODEL,
    cwd: Path | None = None,
    verbose: bool = True,
    max_retries: int = 3,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Synthesize the graph JSON with Codex. Returns the parsed graph dict.

    ``phases_json`` is Gemini's output (dict or serialized string).
    ``keyframe_paths`` are PNGs attached via ``-i`` so Codex can see them.
    Retries on any failure (rate-limit / bad JSON / empty response) with
    exponential backoff.
    """
    import time

    if isinstance(phases_json, (dict, list)):
        phases_json = json.dumps(phases_json, ensure_ascii=False, indent=2)

    if keyframe_paths:
        paths = "\n".join(f"      - {p}" for p in keyframe_paths)
        keyframes_block = KEYFRAMES_BLOCK.format(paths=paths)
    else:
        keyframes_block = (
            "  (b) No keyframe images provided — rely on the phase list alone.\n"
        )

    prompt = BUILD_PROMPT.format(
        task=task,
        phases_json=phases_json,
        keyframes_block=keyframes_block,
    )

    cwd = cwd or Path.cwd()
    # codex -i needs absolute paths
    images = [str(Path(p).resolve()) for p in keyframe_paths] if keyframe_paths else None

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            res = _run_codex_once(
                prompt, cwd=cwd, model=model, images=images,
                verbose=verbose, timeout_s=timeout_s)
            return _extract_graph_json(res)
        except Exception as e:  # noqa: BLE001
            last_err = e
            if attempt == max_retries:
                raise
            wait = 10 * attempt
            print(f"[codex] transient error ({str(e)[:140]}); "
                  f"retry {attempt}/{max_retries} in {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"codex build exhausted retries: {last_err}")


def _run_codex_once(
    prompt: str, *, cwd: Path, model: str | None, images: list[str] | None,
    verbose: bool, timeout_s: float,
) -> str:
    """One Codex exec call; return the final agent_message text."""
    import asyncio

    res = asyncio.run(run_codex(
        prompt,
        cwd=cwd,
        model=model,
        sandbox="read-only",          # only reading keyframes, not editing
        ephemeral=True,
        prompt_first=bool(images),    # -i is variadic: prompt must precede images
        timeout_s=timeout_s,
        verbose=verbose,
        extra_args=(["-i", *images] if images else []),
    ))
    if not res.get("ok"):
        raise RuntimeError(
            f"codex turn did not complete (ok=False, exit={res.get('returncode')}); "
            f"stderr tail: {(res.get('stderr') or '')[-300:]}")
    text = res.get("last_text", "")
    if not text:
        raise ValueError("codex returned no agent_message text")
    return text
