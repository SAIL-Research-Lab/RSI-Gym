"""Orchestrate the two-stage VLM graph build + validate + write.

Pipeline (:func:`build_graph`):

  1. provider.render_video()      -> expert mp4
  2. gemini_watch.watch_expert()  -> structured phase list  (① Gemini watches)
  3. provider.sample_keyframes()  -> PNGs for Codex to look at
  4. codex_build.build_graph_with_codex()  -> graph JSON   (② Codex designs)
  5. validate_graph()             -> canonicalize / check schema
  6. write taskN.json + append graphs.md

The graph schema is the same one the state-signal builders write
(``graph_library/LIBERO/...``): ``{start, nodes:[{id,type,label,terminal?}],
edges:[[from,to]]}``, states and actions alternating in a single linear chain
with exactly one terminal state.

Run a whole suite with :func:`build_suite` (one JSON per task + a combined
``graphs.md`` of mermaid diagrams).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from harnesspai import config
from harnesspai.i18n import t
from harnesspai.agents.vlm import build_vdm_args
from harnesspai.evolution.stages.graph.watch import watch_expert
from harnesspai.evolution.stages.graph.trajectory import (
    ExpertTrajectory, LiberoHDF5Trajectory, VideoFileTrajectory,
)
import json as _json

GRAPH_LIBRARY_ROOT = config.GRAPH_LIBRARY_DIR
_WORK_DIR = config.RUNS_DIR / "_work" / "graph"


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #
def validate_graph(g: dict[str, Any]) -> dict[str, Any]:
    """Check + canonicalize a graph dict. Raises ValueError on any structural error.

    Ensures: nodes alternate state/action, single start state, exactly one
    terminal state, edges form a linear chain, all edge endpoints exist, ids
    are unique.
    """
    for k in ("start", "nodes", "edges"):
        if k not in g:
            raise ValueError(f"graph missing '{k}'")

    nodes = g["nodes"]
    ids = [n["id"] for n in nodes]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate node ids: {ids}")
    by_id = {n["id"]: n for n in nodes}

    if g["start"] not in by_id:
        raise ValueError(f"start '{g['start']}' not in nodes")
    if by_id[g["start"]]["type"] != "state":
        raise ValueError(f"start node {g['start']} is not a state")

    terminals = [n for n in nodes if n.get("terminal")]
    if len(terminals) != 1:
        raise ValueError(f"expected exactly 1 terminal state, got {len(terminals)}")

    # edges: linear chain s0->p0->a0->s1->...->terminal (with perceive nodes)
    edges = [tuple(e) for e in g["edges"]]
    for a, b in edges:
        if a not in by_id or b not in by_id:
            raise ValueError(f"edge ({a}->{b}) references unknown node")
        # consecutive nodes must differ in type, EXCEPT the state->perceive->action
        # pair (perceive and manipulation are both "action"). So same-type edges
        # are allowed only when both are actions and one is a perceive node.
        ta, tb = by_id[a]["type"], by_id[b]["type"]
        if ta == tb:
            if ta != "action":
                raise ValueError(
                    f"edge ({a}->{b}) connects two {ta} nodes; only action->action "
                    "(perceive->manipulate) is allowed between same types")
            la, lb = by_id[a].get("label", ""), by_id[b].get("label", "")
            if not (_is_perceive(la) or _is_perceive(lb)):
                raise ValueError(
                    f"edge ({a}->{b}) connects two actions but neither is a perceive "
                    "node; expected state->perceive->manipulate->state")

    # walk the chain from start, ensure it visits every node once and ends terminal
    chain = [g["start"]]
    cur = g["start"]
    out_edges = {a: b for a, b in edges}
    while cur in out_edges:
        cur = out_edges[cur]
        chain.append(cur)
    if len(chain) != len(nodes):
        raise ValueError(
            f"graph is not a single linear chain: visited {len(chain)} of "
            f"{len(nodes)} nodes (chain={chain})")
    if not by_id[chain[-1]].get("terminal"):
        raise ValueError(f"chain ends at non-terminal node {chain[-1]}")

    # enforce the canonical pattern along the walked chain:
    #   s0(state) -> p0(perceive) -> a0(manipulate) -> s1(state) -> a1 -> s2 -> ...
    # i.e. ONE perceive node right after the start state, then plain
    # state -> manipulate -> state alternation to the terminal.
    n = len(chain)
    if n < 4:
        raise ValueError(f"chain too short ({n} nodes) — need at least s0,p0,a0,s1")
    for i, nid in enumerate(chain):
        node = by_id[nid]
        if i == 0:
            if node["type"] != "state":
                raise ValueError(f"chain[0] {nid} must be a state, got {node['type']}")
        elif i == 1:
            if node["type"] != "action" or not _is_perceive(node.get("label", "")):
                raise ValueError(
                    f"chain[1] {nid} must be the single perceive node "
                    f"(label 'perceive'), got {node.get('label')!r}")
        elif i % 2 == 0:   # even index >=2  -> manipulate action
            if node["type"] != "action":
                raise ValueError(f"chain[{i}] {nid} must be a manipulate action, "
                                 f"got {node['type']}")
            if _is_perceive(node.get("label", "")):
                raise ValueError(f"chain[{i}] {nid} is a stray perceive node; only "
                                 "chain[1] may be perceive")
        else:              # odd index >=3  -> state
            if node["type"] != "state":
                raise ValueError(f"chain[{i}] {nid} must be a state, got {node['type']}")

    return g


# goal verbs that imply a definite end state beyond grasp/approach
_TERMINAL_GOAL_VERBS = ("close", "open", "turn on", "turn off", "place", "put", "pour")


def validate_terminal_goal(graph: dict[str, Any], task_language: str) -> dict[str, Any]:
    """Raise if the terminal state clearly stops short of the task goal.

    Catches the 'half-built graph' failure: Gemini missed the tail phases
    (only approach+grasp) and the builder did not append them, so the terminal
    state is still ``grasped_<obj>`` / ``at_<obj>`` although the task asks to
    close/open/place/turn-on. Pure navigate/slide tasks have no such goal and
    are skipped. Deliberately narrow (only flags a terminal stuck at
    grasp/approach) to avoid false positives on graphs that legitimately end in
    a release / final-placement state.
    """
    term = next((n for n in graph["nodes"] if n.get("terminal")), None)
    if term is None:
        return graph  # validate_graph already enforces exactly one terminal
    label = (term.get("label") or "").lower()
    task = (task_language or "").lower()
    if not any(v in task for v in _TERMINAL_GOAL_VERBS):
        return graph
    if label.startswith("grasped_") or label.startswith("at_"):
        raise ValueError(
            f"terminal state {term['label']!r} stops at grasp/approach but the "
            f"task has a further goal ({task_language!r}); the video model likely "
            f"missed the tail phases and the builder did not append them — graph "
            f"is incomplete")
    return graph


def _warn_goal_not_in_chain(graph: dict[str, Any], task_language: str) -> None:
    """Print a warning if the task's goal verb is absent from the action chain.

    A softer check than :func:`validate_terminal_goal`: catches the case where
    the terminal state looks fine (e.g. ``released``) but the WHOLE action chain
    describes the wrong maneuver (e.g. task says 'place' but the chain is
    approach/grasp/push/release of a lever). Does not raise — only prints, so a
    suspicious graph still gets written for manual review.
    """
    task = (task_language or "").lower()
    goal = next((v for v in _TERMINAL_GOAL_VERBS if v in task), None)
    if not goal:
        return
    needle = goal.replace(" ", "_")  # snake form used in action labels
    chain_labels = [
        n.get("label", "") for n in graph["nodes"]
        if n.get("type") == "action" and n.get("label") != "perceive"
    ]
    if not any(needle in lbl.lower() for lbl in chain_labels):
        print(f"[warn] task goal verb {goal!r} (from {task_language!r}) not found "
              f"in any action label {chain_labels}; the video model may have "
              f"described the wrong maneuver — verify the graph against the task",
              flush=True)


def _is_perceive(label: str) -> bool:
    """True if a node label marks it as a perception node."""
    return (label or "").strip().lower() == "perceive"


def _walk_chain(g: dict) -> list[dict]:
    """Return the ordered list of node dicts along the graph's linear chain."""
    by_id = {n["id"]: n for n in g["nodes"]}
    out_edges = {a: b for a, b in [tuple(e) for e in g["edges"]]}
    chain = [by_id[g["start"]]]
    cur = g["start"]
    while cur in out_edges:
        cur = out_edges[cur]
        chain.append(by_id[cur])
    return chain


def canonicalize_with_perceive(g: dict) -> dict:
    """Ensure the graph has exactly ONE perceive node, right after the start.

    New pattern::

        s0(start) -> p0(perceive) -> a0 -> s1 -> a1 -> s2 -> ... -> sN(terminal)

    One perceive at the head only — the agent observes the scene once before
    acting, then the chain is plain state<->manipulate alternation. Walks the
    input chain, drops every perceive node the agent emitted, then re-inserts a
    single ``p0`` after ``s0``. Safety net: output always satisfies the rule
    regardless of how the agent placed perceive nodes.
    """
    chain = _walk_chain(g)
    states: list[dict] = []
    manip: list[dict] = []
    for n in chain:
        if n["type"] == "state":
            states.append(n)
        elif _is_perceive(n.get("label", "")):
            continue  # dropped — single p0 re-inserted below
        else:
            manip.append(n)

    if not manip:
        raise ValueError("canonicalize: no manipulation actions found in chain")
    if len(states) != len(manip) + 1:
        raise ValueError(
            f"canonicalize: expected len(states)==len(manip)+1, got "
            f"{len(states)} states vs {len(manip)} manip actions")

    new_nodes: list[dict] = []
    # s0 (start state) -> p0 (the single perceive) -> a0 -> s1 -> a1 -> ...
    new_nodes.append({"id": "s0", "type": "state",
                      "label": states[0].get("label", "start")})
    new_nodes.append({"id": "p0", "type": "action", "label": "perceive"})
    for i, act in enumerate(manip):
        is_last = (i == len(manip) - 1)
        new_nodes.append({"id": f"a{i}", "type": "action", "label": act["label"]})
        st = states[i + 1]
        node = {"id": f"s{i + 1}", "type": "state", "label": st.get("label", "done")}
        if is_last:
            node["terminal"] = True
        new_nodes.append(node)

    new_edges = []
    for i in range(len(new_nodes) - 1):
        new_edges.append([new_nodes[i]["id"], new_nodes[i + 1]["id"]])

    return {"start": "s0", "nodes": new_nodes, "edges": new_edges}


# --------------------------------------------------------------------------- #
# mermaid
# --------------------------------------------------------------------------- #
def to_mermaid(g: dict) -> str:
    lines = ["flowchart LR"]
    for n in g["nodes"]:
        nid = n["id"]
        if n["type"] == "state":
            label = n["label"].replace('"', "'")
            if n.get("terminal"):
                lines.append(f'    {nid}((("{label}")))')
            elif nid == g["start"]:
                lines.append(f'    {nid}(["{label}"])')
            else:
                lines.append(f'    {nid}("{label}")')
        elif _is_perceive(n.get("label", "")):
            # perception nodes: hexagon to distinguish from manipulation actions
            lines.append(f'    {nid}{{{{perceive}}}}')
        else:
            label = n["label"].replace("_", " ").replace('"', "'")
            lines.append(f'    {nid}["{label}"]')
    for a, b in g["edges"]:
        lines.append(f"    {a} --> {b}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# single-task build
# --------------------------------------------------------------------------- #
def build_graph(
    provider: ExpertTrajectory,
    *,
    out_path: Path,
    work_dir: Path | None = None,
    view: str = "agentview",
    max_frames: int = 40,
    n_keyframes: int = 6,
    builder: str = "codex",
    model: str | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Build one graph JSON from an expert trajectory provider.

    Writes the validated graph to ``out_path`` and returns it. Side-effects:
    an expert mp4 + keyframe PNGs are written under ``work_dir``.

    ``builder`` selects the graph-synthesis agent; only ``"codex"`` (OpenAI Codex
    CLI) is supported. ``model`` overrides its model.
    """
    work_dir = Path(work_dir or _WORK_DIR / provider.benchmark / f"task{provider.task_id}")
    work_dir.mkdir(parents=True, exist_ok=True)

    # ① render expert video
    video_path = provider.render_video(
        work_dir / "expert.mp4", view=view, max_frames=max_frames, fps=10)
    if verbose:
        print(f"[build] rendered expert video -> {video_path}", flush=True)

    # ② Gemini watches
    vdm_args = build_vdm_args()
    phases = watch_expert(video_path, vdm_args)
    if verbose:
        print(f"[build] gemini phases: "
              f"{[(p.get('phase'), p.get('object'), p.get('target')) for p in phases.get('phases', [])]}",
              flush=True)
    (work_dir / "gemini_phases.json").write_text(
        json.dumps(phases, ensure_ascii=False, indent=2), encoding="utf-8")

    # ③ keyframes for Codex
    keyframes = provider.sample_keyframes(n_keyframes, work_dir / "keyframes", view=view)
    if verbose:
        print(f"[build] sampled {len(keyframes)} keyframes", flush=True)

    # ④ Codex synthesizes graph
    if builder == "codex":
        from harnesspai.evolution.stages.graph.codex_build import build_graph_with_codex
        graph = build_graph_with_codex(
            task=provider.task_language,
            phases_json=phases,
            keyframe_paths=keyframes,
            model=model,
            cwd=config.ROOT,
            verbose=verbose,
        )
    else:
        raise ValueError(f"unknown builder {builder!r}; only 'codex' is supported")
    # ④.5 canonicalize: guarantee a `perceive` node before every manipulation
    # action (the build-action-graph skill's hard rule), regardless of how
    # Codex emitted them. Then validate the canonical structure.
    graph = canonicalize_with_perceive(graph)
    graph = validate_graph(graph)
    # terminal-goal consistency: catch the 'half-built graph' where Gemini
    # missed the tail phases and the builder did not append them, leaving the
    # terminal state stuck at grasp/approach despite a close/open/place task.
    graph = validate_terminal_goal(graph, provider.task_language)
    _warn_goal_not_in_chain(graph, provider.task_language)

    # attach provenance metadata (non-structural)
    graph_full = {
        "task": provider.task_language,
        "suite": provider.benchmark,
        "task_id": provider.task_id,
        "source": "vlm_gemini_codex",
        "gemini_summary": phases.get("summary", ""),
        "expert_video": {
            "view": view, "demo_id": getattr(provider, "demo_id", 0),
            "max_frames": max_frames,
        },
        "start": graph["start"],
        "nodes": graph["nodes"],
        "edges": graph["edges"],
    }

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(graph_full, ensure_ascii=False, indent=2), encoding="utf-8")
    if verbose:
        chain = [n["label"] for n in graph_full["nodes"]
                 if n["type"] == "action" and n["label"] != "perceive"]
        print(f"[build] wrote {out_path}  chain: {' -> '.join(chain)} -> done", flush=True)
    return graph_full


# --------------------------------------------------------------------------- #
# suite build
# --------------------------------------------------------------------------- #
def build_suite(
    suite: str,
    *,
    n_tasks: int = 10,
    out_dir: Path | None = None,
    builder: str = "codex",
    model: str | None = None,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Build graphs for every task in a libero suite. Writes taskN.json + graphs.md."""
    from harnesspai.memory import graph as graph_lib
    out_dir = Path(out_dir or graph_lib.graph_dir(suite))
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []

    for task_id in range(n_tasks):
        try:
            provider = LiberoHDF5Trajectory(suite=suite, task_id=task_id)
        except FileNotFoundError as e:
            print(f"[skip] {suite} task{task_id}: {e}", flush=True)
            continue
        out_path = out_dir / f"task{task_id}.json"
        print(f"\n===== {suite} task{task_id}: {provider.task_language} =====", flush=True)
        try:
            g = build_graph(
                provider, out_path=out_path,
                builder=builder, model=model, verbose=verbose)
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL] {suite} task{task_id}: {e}", flush=True)
            continue
        summaries.append(g)

    _write_suite_md(out_dir, suite, summaries)
    print(f"\n[done] {suite}: {len(summaries)}/{n_tasks} graphs -> {out_dir}", flush=True)
    return summaries


def _write_suite_md(out_dir: Path, suite: str, summaries: list[dict]) -> None:
    md = [f"# {suite} graphs (VLM: {config.models()['vlm']['model']} + codex)\n",
          "Each graph is inferred by Gemini watching the expert video, then Codex",
          "synthesizing the action-state chain from the phase list + keyframes.\n"]
    for g in summaries:
        md.append(f"\n## task{g['task_id']}: {g['task']}\n")
        if g.get("gemini_summary"):
            md.append(f"_{g['gemini_summary']}_\n")
        chain = [n["label"] for n in g["nodes"]
                 if n["type"] == "action" and n["label"] != "perceive"]
        md.append(t("**动作链**", "**action chain**") + f": `{' -> '.join(chain)} -> done`\n")
        md.append("\n```mermaid")
        md.append(to_mermaid(g))
        md.append("```\n")
    (out_dir / "graphs.md").write_text("\n".join(md), encoding="utf-8")
