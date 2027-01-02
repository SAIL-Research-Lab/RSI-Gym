"""Gemini video understanding for the evolution loop — the ②.5 video-diagnosis step.

Gemini always watches WHOLE videos together with the task graph (no slicing),
all offline (no sim, no agent SDK):

  ① understand the **expert** video against the graph, per state node
     (:func:`expert_description`)
  ② judge the whole **rollout** video against the graph: per-node reached /
     not reached + the first anomalous node and its root cause
     (:func:`diagnose_rollout_vs_graph`) — spliced into the ``diagnosis`` string
     the ③④ Codex self-review prompt reads

Gemini only says where it went wrong; nothing here (or in the task code) is
turned into a reward. Success is the environment's own check.

Reuses the existing VDM (visual-differencing-model) plumbing: video is sent via
the ``video_url`` content type to a video-capable Gemini model
(configs/models.yaml ``vlm.model`` by default — probe-verified on the
OpenAI-compatible gateway), through ``harnesspai.agents.vlm.query_model``. The VDM
is a Gemini VLM, so it MUST use the gpt-style gateway, never an Anthropic endpoint.

Everything here is synchronous I/O + ``query_model`` calls; the async
``evolve`` loop calls it directly (the rollout itself is a blocking
``subprocess.run``, so a blocking LLM call is consistent). Failures degrade
silently to an empty string — video diagnosis is an enhancement, not a hard
dependency of the loop.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np

from harnesspai import config
from harnesspai.agents.vlm import (
    DEFAULT_VDM_MODEL,
    ModelQueryArgs,
    build_vdm_args as _build_vdm_args,
    query_model,
)
from harnesspai.agents.vlm import encode_video_base64 as _encode_video_base64
from harnesspai.memory.skill import graph_skill as gs
# Prompt text lives in prompts.py — edit wording there.
from harnesspai.evolution.prompts import (
    EXPERT_GRAPH_UNDERSTAND_PROMPT, GRAPH_ANOMALY_PROMPT,
)


def build_vdm_args(
    model: str = DEFAULT_VDM_MODEL,
    server_url: str | None = None,
    api_key: str | None = None,
    *,
    max_tokens: int = 1024,
    temperature: float = 0.2,
    timeout: float = 120.0,
) -> ModelQueryArgs:
    """Gemini VDM args with the diagnosis defaults (shorter answers than graph watch)."""
    return _build_vdm_args(model, server_url, api_key, max_tokens=max_tokens,
                           temperature=temperature, timeout=timeout)


# --------------------------------------------------------------------------- #
# graph → expected-state-machine text (video-diagnosis-specific)
# --------------------------------------------------------------------------- #
# Lives here (not in graph_skill) on purpose: this is the *video diagnosis*
# rendering of a graph — the expected post-condition each state node stands for,
# plus the gate condition each action must satisfy. graph_skill stays focused on
# the code-editing view (which phase files a graph implies). We only borrow its
# read-only graph helpers.

# gate metric/direction → a short human phrase (mirrors to_mermaid._gate_text,
# but phrased as an *expectation* the video should show).
_GATE_METRIC_PHRASE = {
    "ee_obj_dist": "end-effector-to-object distance",
    "obj_height": "object height",
    "obj_target_dist": "object-to-target distance",
    "proprio_dist_to_target": "end-effector-to-target distance",
}
_GATE_DIR_PHRASE = {
    "below": "decreases", "below_eq": "decreases",
    "above": "increases", "above_eq": "increases",
}


def _gate_expectation(label: str, gates: dict) -> str:
    """Render an action's learned gate as an expectation phrase, or ''."""
    g = gates.get(label) if gates else None
    if not g:
        return ""
    metric = _GATE_METRIC_PHRASE.get(g.get("metric", ""), g.get("metric", ""))
    direction = _GATE_DIR_PHRASE.get(g.get("direction", ""), g.get("direction", ""))
    if not metric:
        return ""
    return f"{metric} {direction}" if direction else metric


def graph_expectations_text(graph: dict) -> str:
    """Render the graph as an ordered *expected state machine* for the VLM.

    Walks nodes in execution order (``gs._topo_order``) and emits, per line:
      * state node  → the post-condition it represents (label + TERMINAL flag);
      * action node → the phase + the gate condition the video should exhibit.

    This is the graph-grounding the video diagnosis reads: instead of a bare
    ``approach → grasp → …`` label list, the VLM sees what each node *means* so
    it can judge, per node, whether the rollout reached that state."""
    by_id = {n["id"]: n for n in graph.get("nodes", [])}
    order = gs._topo_order(graph)
    gates = graph.get("gates") or {}
    lines = ["Expected state machine (the expert reaches these in order; check the rollout against every node):"]
    for nid in order:
        n = by_id.get(nid)
        if not n:
            continue
        label = n.get("label", nid)
        if n.get("type") == "state":
            tag = " [TERMINAL = task success]" if n.get("terminal") else ""
            lines.append(f"  [state] {nid} {label}{tag}")
        else:  # action
            if label == "perceive":
                lines.append(f"  [action] {nid} perceive (perception / localization; does not move objects)")
                continue
            exp = _gate_expectation(label, gates)
            suffix = f"  → once done, the video should show: {exp}" if exp else ""
            lines.append(f"  [action] {nid} {label}{suffix}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# expert HDF5 discovery
# --------------------------------------------------------------------------- #
_LIBERO_PRO = config.LIBERO_DATASETS


def guess_expert_hdf5(suite: str, keyword: str) -> str | None:
    """Find a LIBERO-PRO expert demo HDF5 by substring match on its filename.

    ``suite`` is e.g. ``libero_spatial`` / ``libero_10``; ``keyword`` is matched
    case-insensitively against the ``<bddltask>_demo.hdf5`` filenames under that
    suite's dataset dir. Returns the first hit's path, or ``None``. Convenience
    only — callers may pass an explicit path to ``evolve(expert_hdf5=...)``."""
    suite_dir = _LIBERO_PRO / suite
    if not suite_dir.is_dir():
        return None
    kw = keyword.lower()
    for p in sorted(suite_dir.glob("*_demo.hdf5")):
        if kw in p.name.lower():
            return str(p)
    return None


# --------------------------------------------------------------------------- #
# ① HDF5 → expert video (data URL)
# --------------------------------------------------------------------------- #
# process-level cache: (hdf5, demo, view, max_frames) -> data URL.
# The expert video never changes across evolution rounds, so render+understand
# it once per run (the expert *description* is cached one level up in evolve).
_EXPERT_VIDEO_CACHE: dict[tuple, str] = {}


def render_expert_video(
    hdf5_path: str | Path,
    *,
    demo_id: int = 0,
    view: str = "agentview",   # "agentview" | "eye_in_hand"
    max_frames: int = 40,
    fps: int = 10,
) -> str:
    """Render an expert demo's RGB frames into a base64 mp4 data URL.

    Reads ``data/demo_{demo_id}/obs/{view}_rgb`` from the LIBERO-PRO HDF5,
    samples up to ``max_frames`` frames evenly across the demo, encodes via
    :func:`harnesspai.agents.vlm.encode_video_base64`. Cached per
    ``(hdf5, demo, view, max_frames)`` so repeated rounds don't re-render.
    """
    cache_key = (str(hdf5_path), demo_id, view, max_frames)
    if cache_key in _EXPERT_VIDEO_CACHE:
        return _EXPERT_VIDEO_CACHE[cache_key]

    key = f"data/demo_{demo_id}/obs/{view}_rgb"
    with h5py.File(str(hdf5_path), "r") as f:
        if key not in f:
            raise KeyError(
                f"{hdf5_path} has no '{key}' (available obs: "
                f"{list(f['data'].get(f'demo_{demo_id}', {}).get('obs', {}).keys())})")
        arr = f[key][:]                       # (T, H, W, 3) uint8
    n = arr.shape[0]
    if n == 0:
        raise ValueError(f"empty {key} in {hdf5_path}")
    if n > max_frames:
        idx = np.linspace(0, n - 1, max_frames).astype(int)
        frames = [arr[i] for i in idx]
    else:
        frames = [arr[i] for i in range(n)]

    data_url = _encode_video_base64(frames, fps=fps)
    _EXPERT_VIDEO_CACHE[cache_key] = data_url
    return data_url


# --------------------------------------------------------------------------- #
# ② video → understanding (data URL *or* mp4 path)
# --------------------------------------------------------------------------- #
def _video_to_data_url(video_source: str) -> str:
    """Accept either a ``data:video/mp4;base64,...`` URL or an mp4 file path."""
    if video_source.startswith("data:"):
        return video_source
    # mp4 path → read sampled frames → encode (keeps the gateway request bounded)
    reader = imageio.get_reader(video_source)
    try:
        n_frames = reader.count_frames()
        if n_frames <= 0:
            raise ValueError(f"video has no frames: {video_source}")
        max_frames = 80
        indices = (np.linspace(0, n_frames - 1, max_frames).astype(int)
                   if n_frames > max_frames else np.arange(n_frames))
        frames = [reader.get_data(int(i)) for i in indices]
    finally:
        reader.close()
    return _encode_video_base64(frames, fps=10)


def understand_video(vdm_args: ModelQueryArgs, video_source: str, instruction: str) -> str:
    """Ask the Gemini VLM to describe a video. Returns the model's text content.

    ``video_source`` is a data URL or an mp4 path. ``instruction`` is the text
    prompt (``EXPERT_GRAPH_UNDERSTAND_PROMPT``).
    The video is sent via the ``video_url`` content type — the only type
    Vertex-AI Gemini accepts for ``data:video/mp4`` (``image_url`` returns 400
    "unsupported MIME type")."""
    data_url = _video_to_data_url(video_source)
    prompt = [
        {
            "role": "system",
            "content": (
                "You analyze robot execution videos. Describe what the robot "
                "does, how objects change, and the timing of key events "
                "(gripper close / lift / release / place). Be objective, no "
                "assumptions, no code."
            ),
        },
        {"role": "user", "content": [
            {"type": "text", "text": instruction},
            {"type": "video_url", "video_url": {"url": data_url}},
        ]},
    ]
    out = query_model(vdm_args, prompt)
    if isinstance(out, dict):
        return str(out.get("content", "") or "")
    return str(out)


# --------------------------------------------------------------------------- #
# ① expert understanding (against the graph)
# --------------------------------------------------------------------------- #
# cache the expert description across rounds (expert video is static).
# Keyed by (source, graph_text) so a graph edit re-derives the description.
_EXPERT_DESC_CACHE: dict[tuple[str, str], str] = {}


def expert_description(vdm_args: ModelQueryArgs, expert_hdf5: str,
                       graph_text: str) -> str:
    """Understand an expert HDF5 or MP4 once per run (cached by source + graph).

    The whole expert video is understood *against the graph*
    (``EXPERT_GRAPH_UNDERSTAND_PROMPT`` — per state node), which is what the
    rollout diagnosis compares against."""
    key = (expert_hdf5, graph_text)
    if key not in _EXPERT_DESC_CACHE:
        if str(expert_hdf5).startswith("data:"):
            url = expert_hdf5
        elif str(expert_hdf5).lower().endswith((".hdf5", ".h5")):
            url = render_expert_video(expert_hdf5)
        else:
            url = _video_to_data_url(str(expert_hdf5))
        prompt = EXPERT_GRAPH_UNDERSTAND_PROMPT.format(graph=graph_text)
        _EXPERT_DESC_CACHE[key] = understand_video(vdm_args, url, prompt)
    return _EXPERT_DESC_CACHE[key]


# --------------------------------------------------------------------------- #
# graph-grounded diagnosis: whole rollout video vs the graph's expected states
# --------------------------------------------------------------------------- #
def diagnose_rollout_vs_graph(
    vdm_args: ModelQueryArgs,
    *,
    task: str,
    graph_text: str,
    expert_desc: str,
    whole_rollout_path: str,
) -> str:
    """Judge the **whole rollout video against the graph's expected states**.

    Unlike a per-phase comparison (which would need sliced clips), this
    sends the single unsliced rollout mp4 plus the graph's expected-state-machine
    text (:func:`graph_expectations_text`) and the graph-grounded expert
    description, and asks Gemini for a per-state reached/not-reached verdict + the
    first anomalous node. Returns markdown ready for ``build_video_diagnosis_section``.

    A single ``query_model`` call carries both the prompt and the video (the
    ``video_url`` content type), so the model watches the rollout while it judges
    against the graph — no separate "understand then compare" step."""
    data_url = _video_to_data_url(whole_rollout_path)
    user_text = GRAPH_ANOMALY_PROMPT.format(
        task=task,
        graph=graph_text.strip(),
        expert_desc=(expert_desc.strip() or "(no expert description)"),
    )
    prompt = [
        {"role": "system", "content": (
            "You are a robotics debug assistant. Watch a rollout video and judge "
            "it against the task's graph (expected state machine), state node by "
            "state node, then localize the first anomaly. Be concrete, cite what "
            "you see. Answer in markdown. No code.")},
        {"role": "user", "content": [
            {"type": "text", "text": user_text},
            {"type": "video_url", "video_url": {"url": data_url}},
        ]},
    ]
    try:
        out = query_model(vdm_args, prompt)
        verdict = (out.get("content", "") if isinstance(out, dict) else str(out)).strip()
    except Exception as e:  # noqa: BLE001
        verdict = f"(graph-grounded diagnosis failed: {e})"

    parts = [
        "## ②.5 Video diagnosis (Gemini: rollout checked against the task graph)",
        "",
        f"Task: {task}",
        "",
        "### Expert video, read against the graph",
        expert_desc.strip() or "(empty)",
        "",
        "### Rollout vs graph: reached / anomalous nodes",
        verdict or "(empty)",
        "",
    ]
    return "\n".join(parts)
