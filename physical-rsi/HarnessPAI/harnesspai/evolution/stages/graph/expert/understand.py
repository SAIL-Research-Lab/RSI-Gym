"""Core: graph-guided expert understanding via Gemini.

Pipeline (:func:`understand_expert`):

  1. load the graph JSON for ``(suite, task_id)`` from ``graph_library``
  2. extract the ordered manipulation action nodes (skip ``perceive``)
  3. render the expert video (reusing ``LiberoHDF5Trajectory`` / providers)
  4. send the video + the graph action list to Gemini → graph-aligned markdown
  5. write ``taskN.md`` to the output dir

:func:`understand_suite` runs every task in a suite and writes one markdown per
task. Default output: ``runs/<bench>/<suite>/0_expert/taskN.md``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from harnesspai.agents.vlm import build_vdm_args, mp4_to_data_url as _mp4_to_data_url
from harnesspai.evolution.stages.graph.trajectory import LiberoHDF5Trajectory, ExpertTrajectory
from harnesspai.evolution.stages.graph.expert.prompts import EXPERT_UNDERSTAND_PROMPT
from harnesspai.agents.vlm import query_model

from harnesspai import config, layout
from harnesspai.memory import graph as graph_lib


# --------------------------------------------------------------------------- #
# graph loading + action extraction
# --------------------------------------------------------------------------- #
def graph_path_for(suite: str, task_id: int) -> Path:
    """Resolve the graph JSON path for a libero suite + task id."""
    return graph_lib.graph_path(suite, task_id)


def load_graph(suite: str, task_id: int) -> dict[str, Any]:
    p = graph_path_for(suite, task_id)
    if not p.exists():
        raise FileNotFoundError(f"graph not found: {p} (build it first)")
    return json.loads(p.read_text(encoding="utf-8"))


def _walk_chain(g: dict) -> list[dict]:
    by_id = {n["id"]: n for n in g["nodes"]}
    out = {a: b for a, b in [tuple(e) for e in g["edges"]]}
    chain = [by_id[g["start"]]]
    cur = g["start"]
    while cur in out:
        cur = out[cur]
        chain.append(by_id[cur])
    return chain


def manipulation_actions(g: dict) -> list[dict]:
    """Ordered manipulation action nodes (skip ``perceive`` nodes)."""
    return [n for n in _walk_chain(g)
            if n["type"] == "action" and (n.get("label", "") != "perceive")]


def _chain_str(g: dict) -> str:
    return " → ".join(
        f'{n["id"]}({n["label"]})' for n in _walk_chain(g))


def _node_table(actions: list[dict]) -> str:
    return "\n".join(f'  {a["id"]}: {a["label"]}' for a in actions)


# --------------------------------------------------------------------------- #
# single-task understanding
# --------------------------------------------------------------------------- #
def understand_expert(
    provider: ExpertTrajectory,
    graph: dict[str, Any],
    *,
    out_path: Path,
    work_dir: Path | None = None,
    view: str = "agentview",
    max_frames: int = 48,
    vdm_args=None,
    verbose: bool = True,
) -> str:
    """Watch the expert video with Gemini guided by ``graph``; write markdown.

    Returns the markdown text. The expert mp4 is cached under ``work_dir``.
    """
    work_dir = Path(work_dir or (config.RUNS_DIR / "_work" / "expert"
                                  / provider.benchmark / f"task{provider.task_id}"))
    work_dir.mkdir(parents=True, exist_ok=True)

    actions = manipulation_actions(graph)
    if not actions:
        raise ValueError(f"graph has no manipulation actions: {graph.get('task')}")

    # render expert video (more frames than graph-build: understanding needs detail)
    video_path = provider.render_video(
        work_dir / "expert.mp4", view=view, max_frames=max_frames, fps=10)
    if verbose:
        print(f"[understand] rendered expert video -> {video_path}", flush=True)

    data_url = _mp4_to_data_url(video_path)
    prompt_text = EXPERT_UNDERSTAND_PROMPT.format(
        task=provider.task_language,
        full_chain=_chain_str(graph),
        node_table=_node_table(actions),
    )
    prompt = [
        {"role": "system", "content": (
            "You analyze robot execution videos. Describe the expert's "
            "manipulation per graph action node. Be objective, concrete, "
            "no assumptions, no code. Output strict markdown.")},
        {"role": "user", "content": [
            {"type": "text", "text": prompt_text},
            {"type": "video_url", "video_url": {"url": data_url}},
        ]},
    ]

    args = vdm_args or build_vdm_args(max_tokens=3072, temperature=0.2, timeout=240.0)
    if verbose:
        print(f"[understand] querying gemini ({len(actions)} action nodes, "
              f"~{max_frames} frames)...", flush=True)
    out = query_model(args, prompt)
    md = (out.get("content", "") if isinstance(out, dict) else str(out)).strip()

    header = (
        f"# Expert Understanding — {provider.task_language}\n\n"
        f"**Suite**: `{provider.benchmark}`  **task_id**: {provider.task_id}  "
        f"**view**: `{view}`\n\n"
        f"**Graph action chain**: `{' -> '.join(a['label'] for a in actions)} -> done`\n\n"
        f"---\n\n"
    )
    md_full = header + md + "\n"

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md_full, encoding="utf-8")
    if verbose:
        print(f"[understand] wrote {out_path} ({len(md)} chars)", flush=True)
    return md_full


# --------------------------------------------------------------------------- #
# suite runner
# --------------------------------------------------------------------------- #
def understand_suite(
    suite: str,
    *,
    n_tasks: int = 10,
    out_dir: Path | None = None,
    view: str = "agentview",
    max_frames: int = 48,
    verbose: bool = True,
) -> list[Path]:
    """Understand every task in a libero suite → one taskN.md each."""
    out_dir = Path(out_dir or layout.stage_dir(suite, "expert"))
    out_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    for task_id in range(n_tasks):
        try:
            graph = load_graph(suite, task_id)
            provider = LiberoHDF5Trajectory(suite=suite, task_id=task_id)
        except FileNotFoundError as e:
            print(f"[skip] {suite} task{task_id}: {e}", flush=True)
            continue
        out_path = out_dir / f"task{task_id}.md"
        print(f"\n===== {suite} task{task_id}: {provider.task_language} =====", flush=True)
        try:
            understand_expert(
                provider, graph, out_path=out_path, view=view,
                max_frames=max_frames, verbose=verbose)
            written.append(out_path)
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL] {suite} task{task_id}: {e}", flush=True)
    print(f"\n[done] {suite}: {len(written)}/{n_tasks} understood -> {out_dir}", flush=True)
    return written
