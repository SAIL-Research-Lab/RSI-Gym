"""Read the **graph library** + **skill library** and derive what code to write.

This is the wire that connects evolution to the two knowledge bases:

  * **graph library** (``memory/graph/data/libero/<suite>/<task>.json``) is the
    task's state machine — ``state → action → state`` nodes. The *set of action
    nodes* decides which phase files exist. Change the graph → change the files.
    We do NOT hard-code a fixed file list anymore; :func:`derive_phase_files`
    computes it from the graph.
  * **skill library** (``memory/skill/data/libero/graphs/<archetype>/``) holds
    **cross-task** ``problem → fix`` cards mounted on graph nodes. Every task whose
    action chain is the same ``<archetype>`` shares ONE set of node skills, so a
    grasp fix learned in task A reaches task B. Cards live at
    ``nodes/<phase>/skills.md`` (+ ``manifest.json``); cross-node primitives live in
    ``LIBERO/shared/``. When Codex edits a phase file, :func:`skill_cards_for_phase`
    returns that phase's cards (located via the task's graph → archetype) to inject
    into the prompt.

The mapping is::

    graph action node  a1  label 'grasp' (spatial) / 'grasp_cream_cheese' (10)
        │  skill_phase() strips object suffix → 'grasp'
        ▼
    phase file         grasp.py            (per-task code, NOT shared)
        ▲
        │  graph → archetype 'approach-grasp-lift-transport-place' + phase 'grasp'
    skill dir          graphs/<archetype>/nodes/grasp/skills.md   (CROSS-task shared)

Multi-segment tasks (libero_10) repeat a phase_type across subtasks
(``grasp_cream_cheese`` / ``grasp_butter``) — they still map to ONE ``grasp.py``
and ONE ``nodes/grasp/``; the Planner injects the per-subtask object from
``graph['subtasks']``. Their longer action chain yields its own archetype.

Everything here is pure I/O + dict-shuffling — no sim, no agents — so it imports
and unit-tests offline (the standing "do not run it yet" constraint).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harnesspai import config

# --------------------------------------------------------------------------- #
# library roots — benchmark-agnostic (the writeback mechanism is graph-driven)
# --------------------------------------------------------------------------- #
BENCHMARKS = ("libero", "robosuite", "robocasa", "robodojo")


@dataclass(frozen=True)
class BenchmarkRoots:
    """The three library roots for ONE benchmark (graph / skill / code library).

    The skill writeback mechanism is **graph-driven and benchmark-agnostic**:
    skills are mounted on graph nodes (``graphs/<archetype>/nodes/<phase>/``) and
    shared by every task with the same action chain, regardless of benchmark.
    Benchmark is only the top-level categorization. All three libraries use the
    same lower-case ``<bench>`` dir.
    """
    graph_root: Path
    skill_root: Path
    code_root: Path

    @property
    def graphs_root(self) -> Path:
        """``skill/data/<bench>/graphs/`` — cross-task node-skill tree root."""
        return self.skill_root / "graphs"

    @property
    def shared_dir(self) -> Path:
        """``skill/data/<bench>/shared/`` — cross-node primitives (append-only)."""
        return self.skill_root / "shared"


def benchmark_roots(bench: str | None = None) -> BenchmarkRoots:
    """Resolve the three library roots for a benchmark key (default libero)."""
    b = (bench or "libero").lower()
    if b not in BENCHMARKS:
        b = "libero"
    return BenchmarkRoots(
        graph_root=config.GRAPH_LIBRARY_DIR / b,
        skill_root=config.SKILL_LIBRARY_DIR / b,
        code_root=config.CODE_LIBRARY_DIR / b,
    )


def infer_bench(graph_path: str | Path) -> str:
    """Infer the benchmark key from a graph path's ``graph/data/<bench>/`` segment.

    The graph is the source of truth for which benchmark a task belongs to (the
    writeback mechanism is graph-driven, not suite-driven). Falls back to any
    benchmark name in the path, then libero."""
    if not graph_path:
        return "libero"
    try:
        rel = Path(graph_path).resolve().relative_to(config.GRAPH_LIBRARY_DIR)
        seg = rel.parts[0].lower() if rel.parts else ""
    except (ValueError, OSError, TypeError):
        seg = next((part.lower() for part in Path(graph_path).parts
                    if part.lower() in BENCHMARKS), "")
    return seg if seg in BENCHMARKS else "libero"


# Backward-compatible module constants: the LIBERO roots, DERIVED (not hard-coded)
# so the literal values are unchanged but new code goes through benchmark_roots().
_LIBERO_ROOTS = benchmark_roots("libero")
GRAPH_ROOT = _LIBERO_ROOTS.graph_root
SKILL_ROOT = _LIBERO_ROOTS.skill_root
CODE_ROOT = _LIBERO_ROOTS.code_root

# Cross-task node-skill tree: skills are mounted on graph nodes and shared by
# every task whose action chain is the same archetype. Layout (per benchmark)::
#
#   skill_library/<bench>/graphs/<archetype>/graph.json          # representative graph
#   skill_library/<bench>/graphs/<archetype>/nodes/<phase>/      # one dir per phase_type
#       skills.md   manifest.json
#   skill_library/<bench>/shared/*.md                            # cross-node primitives
#
# ``<archetype>`` = the action-chain (e.g. ``approach-grasp-lift-transport-place``),
# derived by :func:`graph_archetype_key`. Same-chain tasks share one graph entry,
# so a grasp fix learned in one task reaches every task with the same chain.
GRAPHS_ROOT = _LIBERO_ROOTS.graphs_root
SHARED_DIR = _LIBERO_ROOTS.shared_dir

# The phase_types the framework knows how to dispatch (see code_library/TEMPLATE.md).
# 'perceive' graph nodes + the 's0' start map to grounding.py, handled separately.
# NOTE: this governs CODE generation (derive_phase_files → <phase>.py). The skill
# layer uses :func:`skill_phase`, which additionally normalizes ``release_<obj>``
# → ``release`` so libero_object release-chain tasks share a node skill even though
# their code stays per-object (``release_<obj>.py``).
PHASE_TYPES = ("approach", "grasp", "lift", "transport", "place", "push")
# Phase verbs recognized by the SKILL layer (superset of PHASE_TYPES). ``release``
# is the place-equivalent for libero_object basket drops.
SKILL_PHASE_TYPES = PHASE_TYPES + ("release", "open")

# Fixed skeleton files every task package has, regardless of graph (the CLI
# entrypoint + shared plumbing + config, NOT graph-derived phases). The task
# orchestrator ``<task_pkg>.py`` is added per-task in :func:`plan_targets` since
# its filename tracks the package name (e.g. ``task0.py``). Matches
# CODE_LIBRARY_TEMPLATE.md §1.
SKELETON_FILES = ("__init__.py", "__main__.py", "config.py", "planning.py", "drivers.py")


# --------------------------------------------------------------------------- #
# graph reading
# --------------------------------------------------------------------------- #
def load_graph(path: str | Path, *, bench: str | None = None) -> dict[str, Any]:
    """Load a graph JSON (accepts a full path or a ``<suite>/<task>`` shorthand).

    ``bench`` selects which benchmark's ``graph_library/<bench>/`` tree the
    shorthand resolves against (default LIBERO)."""
    p = Path(path)
    if not p.is_file():
        cand = benchmark_roots(bench).graph_root / path
        if cand.is_file():
            p = cand
    return json.loads(p.read_text(encoding="utf-8"))


def phase_type(label: str) -> str:
    """'grasp_cream_cheese' → 'grasp'; 'approach' → 'approach'; else label itself."""
    for t in PHASE_TYPES:
        if label == t or label.startswith(t + "_"):
            return t
    return label


def action_nodes(graph: dict) -> list[dict]:
    """Ordered ``type=='action'`` nodes, excluding ``perceive`` (grounding, not a phase)."""
    order = _topo_order(graph)
    by_id = {n["id"]: n for n in graph["nodes"]}
    return [by_id[i] for i in order
            if by_id[i]["type"] == "action" and by_id[i]["label"] != "perceive"]


def _topo_order(graph: dict) -> list[str]:
    """Node ids in execution order by walking ``edges`` from ``start``."""
    edges = graph.get("edges") or []
    nxt: dict[str, str] = {}
    for e in edges:
        a, b = (e[0], e[1]) if isinstance(e, (list, tuple)) else (e["from"], e["to"])
        nxt.setdefault(a, b)                      # first edge wins (linear chains)
    order: list[str] = []
    seen: set[str] = set()
    cur = graph.get("start") or (graph["nodes"][0]["id"] if graph.get("nodes") else None)
    while cur and cur not in seen:
        order.append(cur); seen.add(cur)
        cur = nxt.get(cur)
    # append any nodes not reached by the walk, in declaration order
    for n in graph.get("nodes", []):
        if n["id"] not in seen:
            order.append(n["id"]); seen.add(n["id"])
    return order


def derive_phase_files(graph: dict) -> list[str]:
    """The phase ``.py`` files THIS graph implies — deduped by phase_type, in order.

    This is the heart of "files come from the graph": we read the action nodes and
    emit one file per distinct phase_type. A graph with a novel action (e.g.
    ``open_drawer``) yields ``open_drawer.py`` automatically."""
    files: list[str] = []
    seen: set[str] = set()
    # grounding is implied by any 'perceive' node OR the presence of grounded objects
    has_perceive = any(n.get("label") == "perceive"
                       for n in graph.get("nodes", []) if n.get("type") == "action")
    if has_perceive or graph.get("object_body") or graph.get("subtasks"):
        files.append("grounding.py"); seen.add("grounding")
    for node in action_nodes(graph):
        pt = phase_type(node["label"])
        if pt not in seen:
            files.append(f"{pt}.py"); seen.add(pt)
    return files


def _code_suite_dirname(suite: str) -> str:
    """Map a suite id to its code_library subdir: 'libero_spatial' → 'spatial',
    'libero_10' → 'libero_10' (leave already-bare names untouched)."""
    if suite.startswith("libero_") and suite != "libero_10":
        return suite[len("libero_"):]
    return suite


def plan_targets(graph: dict, *, suite: str, task_pkg: str,
                 bench: str | None = None) -> list[str]:
    """Full target file list for a ``taskN_plan`` package = skeleton + graph phases.

    ``task_pkg`` is the package dir name, e.g. ``task0``. Returns absolute paths
    under the task package dir resolved by :func:`harnesspai.code_library.package_dir`
    (in the local code library)."""
    from harnesspai.code_library import package_dir
    rel = package_dir(bench or "libero", _code_suite_dirname(suite), task_pkg)
    # skeleton (incl. config.py) + the task orchestrator <task_pkg>.py + graph phases
    files = list(SKELETON_FILES) + [f"{task_pkg}.py"] + derive_phase_files(graph)
    return [str(rel / f) for f in files]


# --------------------------------------------------------------------------- #
# skill reading  (cross-task: graphs/<archetype>/nodes/<phase>/)
# --------------------------------------------------------------------------- #
def skill_phase(label: str) -> str:
    """Skill-layer phase normalization — strips object suffixes for skill keying.

    Superset of :func:`phase_type`: also normalizes ``release_<obj>`` → ``release``
    (the place-equivalent for libero_object basket drops) so release-chain tasks
    share a node skill even though their CODE stays per-object (``release_<obj>.py``).
    ``perceive`` → ``grounding``. This does NOT touch ``phase_type`` /
    ``derive_phase_files`` (code generation)."""
    if label == "perceive":
        return "grounding"
    for t in SKILL_PHASE_TYPES:
        if label == t or label.startswith(t + "_"):
            return t
    return label


def graph_archetype_key(graph: dict) -> str:
    """Stable key from the action chain: ordered ``skill_phase`` of action nodes,
    consecutive duplicates removed. Same-chain tasks share one ``graphs/<key>/`` entry.

    e.g. ``approach-grasp-lift-transport-place``. Multi-segment libero_10 yields a
    longer chain (its own archetype). Grounding/perceive is NOT part of the key
    (a precondition node, not a chain step)."""
    phases: list[str] = []
    for n in action_nodes(graph):
        sp = skill_phase(n["label"])
        if not phases or phases[-1] != sp:
            phases.append(sp)
    return "-".join(phases) or "task"


def node_skill_dir(graph: dict, phase: str, *, bench: str | None = None) -> Path:
    """``graphs/<archetype>/nodes/<skill_phase>/`` for a phase of this task's graph.

    ``bench`` selects the benchmark's ``skill_library/<bench>/graphs/`` tree
    (default LIBERO)."""
    return benchmark_roots(bench).graphs_root / graph_archetype_key(graph) / "nodes" / skill_phase(phase)


def load_manifest(skill_dir: Path) -> dict[str, Any]:
    mf = skill_dir / "manifest.json"
    return json.loads(mf.read_text(encoding="utf-8")) if mf.is_file() else {}


def mounted_skill_cards_for_phase(graph: dict, phase: str) -> str:
    """Read task-specific skill docs explicitly mounted on matching action nodes."""
    wanted = skill_phase(phase)
    chunks: list[str] = []
    repo_root = config.ROOT
    for node in action_nodes(graph):
        if skill_phase(node.get("label", "")) != wanted:
            continue
        for skill in node.get("skills", []) or []:
            raw_path = skill.get("path") if isinstance(skill, dict) else None
            if not raw_path:
                continue
            path = Path(raw_path)
            if not path.is_absolute():
                path = repo_root / path
            if path.is_file():
                chunks.append(path.read_text(encoding="utf-8"))
    return "\n\n".join(chunks)


def skill_cards_for_phase(suite: str, phase: str, *, task_name: str | None = None,
                          graph: dict | None = None,
                          bench: str | None = None) -> str:
    """Return the ``problem → fix`` skill text to inject when editing this phase file.

    Task-specific skills explicitly mounted in ``graph.nodes[*].skills`` take
    precedence. Otherwise the cross-task node-skill model is used: cards live at
    ``graphs/<archetype>/nodes/<skill_phase>/`` and are shared by every task with the
    same action chain. ``graph`` is required to locate the archetype (callers that
    hold the task's graph pass it; :func:`build_plan_bundle` does). ``suite`` and
    ``task_name`` are accepted but ignored — kept for signature stability.

    Reads ALL ``*.md`` files in the node dir (one file per skill, sorted by name
    for stable injection order) — the legacy aggregate ``skills.md`` is caught by
    the same glob, so old trees keep working during the per-skill migration. Falls
    back to the manifest's one-line cards. Empty string if none found (or no graph)."""
    if graph is None:
        return ""
    mounted = mounted_skill_cards_for_phase(graph, phase)
    if mounted:
        return mounted
    d = node_skill_dir(graph, phase, bench=bench)
    # 1) per-skill files: read every *.md in the node dir (one file per skill).
    md_files = sorted(d.glob("*.md")) if d.is_dir() else []
    if md_files:
        return "\n\n".join(p.read_text(encoding="utf-8") for p in md_files)
    # 2) manifest fallback (one-liners for this phase)
    mf = load_manifest(d)
    cards = mf.get("skills", []) or []
    if not cards:
        return ""
    lines = [f"# {skill_phase(phase)} skills (from manifest)"]
    for c in cards:
        lines.append(f"- [{c.get('id')}] problem: {c.get('problem')}\n  fix: {c.get('fix')}")
    return "\n".join(lines)


def load_shared_docs(suite: str, *, task_name: str | None = None,
                     bench: str | None = None) -> dict[str, str]:
    """Cross-node, cross-chain ``shared/`` docs (driver/primitives/constants) — same
    for every phase. ``suite``/``task_name`` accepted but ignored (signature stability).
    ``bench`` selects the benchmark's ``skill_library/<bench>/shared/`` tree."""
    out: dict[str, str] = {}
    sd = benchmark_roots(bench).shared_dir
    if sd.is_dir():
        for f in sorted(sd.glob("*.md")):
            out[f.stem] = f.read_text(encoding="utf-8")
    return out


def phase_for_target(target: str) -> str:
    """Infer the skill phase from a target file path ('.../grasp.py' → 'grasp',
    '.../release_alphabet_soup.py' → 'release'). Uses :func:`skill_phase` so
    per-object code files map to the shared node skill."""
    return skill_phase(Path(target).stem)


# --------------------------------------------------------------------------- #
# convenience: a full "plan" bundle for a task
# --------------------------------------------------------------------------- #
def build_plan_bundle(*, graph_path: str | Path, suite: str, task_pkg: str,
                      task_name: str | None = None,
                      bench: str | None = None) -> dict[str, Any]:
    """Everything the edit prompt needs, derived from the two libraries.

    Returns a dict with the graph, the derived phase files, per-phase skill cards,
    and the shared docs — no fixed file list anywhere. ``bench`` is inferred from
    ``graph_path`` when not given, so the read path is benchmark-agnostic: callers
    just pass the graph path."""
    bench = bench or infer_bench(graph_path)
    graph = load_graph(graph_path, bench=bench)
    phase_files = derive_phase_files(graph)
    # key cards by skill_phase (so per-object release_<obj>.py files map to one
    # shared 'release' node skill); pass graph so the archetype can be located.
    cards: dict[str, str] = {}
    for f in phase_files:
        ph = skill_phase(Path(f).stem)
        if ph not in cards:
            cards[ph] = skill_cards_for_phase(suite, ph, task_name=task_name,
                                              graph=graph, bench=bench)
    return {
        "graph": graph,
        "suite": suite,
        "task_pkg": task_pkg,
        "phase_files": phase_files,
        "skeleton_files": list(SKELETON_FILES),
        "targets": plan_targets(graph, suite=suite, task_pkg=task_pkg, bench=bench),
        "skill_cards": cards,
        "shared_docs": load_shared_docs(suite, task_name=task_name, bench=bench),
        "action_labels": [n["label"] for n in action_nodes(graph)],
        "subtasks": graph.get("subtasks"),
    }
