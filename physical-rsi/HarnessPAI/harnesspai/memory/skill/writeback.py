"""Post-convergence skill_library writeback — cross-task node merge (one more agent call).

The evolution loop *reads* the skill library every round (``build_graph_skill_context``
injects each node's problem→fix cards into the ① Codex edit prompt) but never
*writes* it back. This module closes that loop: once a run CONVERGES (the rollout
truly succeeded and the candidate was promoted into ``code_library``), we call one
more Codex agent to distill everything that happened during the run — the failure
modes it hit and the fallbacks/retries it added to fix them — into skill cards.

Skills are **cross-task and mounted on graph nodes**: every task whose action chain
is the same ``<archetype>`` shares ONE set of node skills, so a grasp fix learned
in task A reaches task B. Writeback therefore does NOT create a per-task package —
it MERGES this run's new failure modes into the shared node tree::

    skill_library/LIBERO/graphs/<archetype>/           # action-chain key
        graph.json                                    # representative graph (seeded once)
        nodes/<phase>/                                # skill_phase: grasp/place/...
            <id>.md                                   # ONE file per skill (frontmatter + three sections)
            manifest.json                             # {archetype,phase,skill_form,skills[]} (id index)
    skill_library/LIBERO/shared/*.md                   # cross-node primitives (append-only)
    skill_library/LIBERO/README.md                     # archetype → node-skill index

Merge contract (enforced by the shrink guard): existing cards are preserved verbatim
(keep their ``id``); this run's NEW failure modes are appended; if a known problem
re-occurs, its ``fix`` may be updated and ``task_name`` appended to ``source_tasks``
(never duplicated). Card count per phase is monotonically non-decreasing — a run that
*loses* cards is treated as a failed (overwrite) writeback.

Only Codex writes the prose/manifest (it reads the run's transcript, per-round
``trace.md`` + ``video_diagnosis.md`` + ``codex_analysis.md``, and the final
``diff.md``). We deterministically seed ``graph.json`` + the node skeletons.

Writeback happens ONLY after validation ("only validated work enters the library"): a failed/unconverged
run sediments nothing. Degrades silently — a writeback failure never fails the run.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from harnesspai.agents.codex import run_codex, DEFAULT_MODEL as CODEX_MODEL
from harnesspai.memory.skill import graph_skill as gs


# --------------------------------------------------------------------------- #
# per-node manifest schema (the cross-task card format the agent must produce)
# --------------------------------------------------------------------------- #
_NODE_MANIFEST_SCHEMA = """{
  "archetype": "approach-grasp-lift-transport-place",
  "phase": "grasp",
  "skill_form": "problem -> fix (failure mode -> repair workflow)",
  "skills": [
    {
      "id": "GR1",
      "problem": "pi0.5 closed on the hollow center of the bowl, grasping air",
      "fix": "compound stop_fn _lifted: commands_close AND risen AND holding all true",
      "source_tasks": ["black_bowl_to_plate"]
    }
  ]
}"""

SKILL_FORM = "problem -> fix (failure mode -> repair workflow)"


def _read(p: Path, *, cap: int = 12000) -> str:
    """Read a text file, truncated to ``cap`` chars (empty string if missing)."""
    try:
        t = p.read_text(encoding="utf-8")
    except Exception:  # noqa: BLE001
        return ""
    return t if len(t) <= cap else (t[:cap] + "\n…(truncated)")


def _gather_run_artifacts(run_dir: Path, *, per_round_cap: int = 4000) -> str:
    """Concatenate the run's diagnostic story: transcript + each round's
    trace/video_diagnosis/codex_analysis + the final cumulative diff."""
    parts: list[str] = []
    tr = _read(run_dir / "transcript.md", cap=16000)
    if tr:
        parts += ["=== transcript.md (run story line) ===", tr, ""]
    runs = run_dir / "runs"
    if runs.is_dir():
        for rd in sorted(runs.iterdir()):
            if not rd.is_dir():
                continue
            chunk = []
            for name in ("trace.md", "video_diagnosis.md", "codex_analysis.md"):
                body = _read(rd / name, cap=per_round_cap)
                if body:
                    chunk.append(f"--- {rd.name}/{name} ---\n{body}")
            if chunk:
                parts += chunk + [""]
    final_diff = _read(run_dir / "final" / "diff.md", cap=20000)
    if final_diff:
        parts += ["=== final/diff.md (cumulative before→after of the target code) ===",
                  final_diff, ""]
    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# cross-task node-tree helpers
# --------------------------------------------------------------------------- #
def _graph_phases(graph: dict) -> list[str]:
    """Deduped skill_phase list this graph's nodes own (incl. grounding), in order.

    Replaces the old per-node ``_node_phase_map``: the cross-task tree keys by
    skill_phase (e.g. ``grasp``), not by node id (``a1``), so multi-segment tasks
    that reuse one ``grasp.py`` map to ONE ``nodes/grasp/`` entry."""
    seen: set[str] = set()
    phases: list[str] = []
    for f in gs.derive_phase_files(graph):
        ph = gs.skill_phase(Path(f).stem)
        if ph not in seen:
            seen.add(ph)
            phases.append(ph)
    return phases


def _seed_phase(archetype: str, ph: str, *, roots: gs.BenchmarkRoots) -> Path:
    """Ensure ``graphs/<archetype>/nodes/<ph>/`` exists with a skeleton manifest.
    Idempotent — never overwrites existing content. Returns the dir.

    NOTE: no longer seeds an aggregate ``skills.md`` — cards live as ONE
    ``<id>.md`` file per skill (the reader globs ``*.md``). An empty header-only
    ``skills.md`` would just be a stub the reader injects pointlessly. The
    ``manifest.json`` stays as the machine-readable id index (the agent maintains
    it alongside the per-skill files; the shrink guard verifies every manifest id
    has a matching ``<id>.md``)."""
    d = roots.graphs_root / archetype / "nodes" / ph
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "manifest.json").is_file():
        (d / "manifest.json").write_text(json.dumps({
            "archetype": archetype, "phase": ph, "skill_form": SKILL_FORM, "skills": [],
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return d


def _seed_graph(archetype: str, graph_path: str | Path, *,
                roots: gs.BenchmarkRoots) -> None:
    """Copy the task's graph to ``graphs/<archetype>/graph.json`` as the representative
    graph for this chain (once; idempotent — first contributor's graph wins).

    MUST mkdir the archetype root before copying — this is the first filesystem
    write in :func:`write_skills`, so for a brand-new archetype (or a brand-new
    benchmark whose whole ``graphs/`` tree doesn't exist yet) the parent dir is
    absent and ``shutil.copy2`` would raise ``FileNotFoundError``. ``parents=True``
    covers both; without it every converged run on a new archetype silently failed
    here (swallowed by write_skills' never-raise guard)."""
    dst = roots.graphs_root / archetype / "graph.json"
    if dst.is_file():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    src = Path(graph_path)
    try:
        shutil.copy2(src, dst)
    except Exception:  # noqa: BLE001
        dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")


def _snapshot_existing(archetype: str, phases: list[str], *,
                       roots: gs.BenchmarkRoots) -> dict[str, dict]:
    """Read each phase's current per-skill ``*.md`` cards + manifest (for prompt
    embedding + post-run shrink guard).

    ``{ph: {n_cards, ids, md_concat, md_stems, manifest_json}}`` where ``ids``
    (manifest ids) and ``md_stems`` (``<id>.md`` filenames) should stay in sync —
    the guard flags any manifest id lacking a ``<id>.md`` and any ``<id>.md`` lost
    across the run."""
    snap: dict[str, dict] = {}
    for ph in phases:
        d = roots.graphs_root / archetype / "nodes" / ph
        mf = gs.load_manifest(d)
        cards = mf.get("skills", []) or []
        md_files = sorted(d.glob("*.md")) if d.is_dir() else []
        md_concat = "\n\n".join(
            f"--- {p.name} ---\n{p.read_text(encoding='utf-8')}" for p in md_files)
        if len(md_concat) > 9000:
            md_concat = md_concat[:9000] + "\n…(truncated)"
        snap[ph] = {
            "n_cards": len(cards),
            "ids": {c.get("id") for c in cards},
            "md_stems": {p.stem for p in md_files},
            "md_concat": md_concat or "(empty; first contribution to this phase)",
            "manifest_json": json.dumps(mf, ensure_ascii=False) if cards else "",
        }
    return snap


def _build_prompt(*, task_name: str, archetype: str, phases: list[str],
                  graph: dict, artifacts: str, targets: list[str],
                  promoted: list[str], suite: str,
                  existing: dict[str, dict],
                  roots: gs.BenchmarkRoots) -> str:
    """Prompt the summarizer agent to MERGE this run's failure modes into the shared
    cross-task node tree (never overwrite/discard existing cards)."""
    archetype_dir = roots.graphs_root / archetype
    shared_dir = roots.shared_dir
    readme = roots.skill_root / "README.md"
    action_chain = " → ".join(n["label"] for n in gs.action_nodes(graph))

    # per-phase target dirs + the existing content to merge into
    phase_blocks: list[str] = []
    for ph in phases:
        nd = archetype_dir / "nodes" / ph
        ex = existing.get(ph, {})
        ex_md = ex.get("md_concat") or "(empty; first contribution to this phase)"
        ex_mf = ex.get("manifest_json") or "(empty)"
        phase_blocks.append(
            f"### phase `{ph}`  →  directory `{nd}/`  (one `<id>.md` file per card)\n"
            f"  manifest: `{nd / 'manifest.json'}`\n"
            f"  existing cards (manifest): {ex.get('n_cards', 0)}  existing .md: {sorted(ex.get('md_stems') or [])}\n"
            f"<existing phase=\"{ph}\">\n{ex_mf}\n--- per-skill .md files ---\n{ex_md}\n</existing>"
        )
    phases_text = "\n\n".join(phase_blocks)

    return (
        f"You are the **skill-summary agent** that runs after the evolution loop converges. Task "
        f"`{task_name}` (suite `{suite}`, action-chain archetype `{archetype}`) has just converged "
        f"(the rollout really succeeded and the candidate is now in code_library). Distil this "
        f"run's **failure modes → how they were fixed (which fallback / retry / check was added)** "
        f"into skill cards and **MERGE** them into the cross-task node skill tree, so later "
        f"evolutions of tasks with the same action chain can be given them.\n\n"
        f"## Cross-task sharing model (important)\n"
        f"Skills hang on **graph nodes (phases)**, and **tasks with the same action chain share "
        f"one tree**. So you do **not** build a separate package for this task: you **MERGE** the "
        f"new knowledge into the existing `graphs/{archetype}/nodes/<phase>/`. Existing cards come "
        f"from other tasks and must be kept **verbatim (same id)**; only add this run's new "
        f"failure modes.\n\n"
        f"## Where to write (all absolute paths; write them with the Write tool)\n"
        f"- archetype root: `{archetype_dir}`  (graph.json is already in place — **do not write "
        f"graph.json**)\n"
        f"- one node directory per phase (one file per card):\n"
        + "".join(f"    - `{archetype_dir / 'nodes' / ph / '<id>.md'}`  (one file per card) + `{archetype_dir / 'nodes' / ph / 'manifest.json'}`\n"
                   for ph in phases)
        + f"- cross-node primitives (append-only): `driver.md` / `primitives.md` / "
        f"`constants.md` under `{shared_dir}`\n"
        f"- index: `{readme}`\n"
        f"  **Do not create any per-task sub-directory** (no `{task_name}/` directory); **do not "
        f"write `skills.md`** (deprecated; the reader now reads each card's `<id>.md`).\n\n"
        f"## This task's graph\n"
        f"action chain: {action_chain}  →  archetype = `{archetype}`\n"
        f"phases touched this run: {phases}\n"
        f"(Multi-segment tasks reuse the same phase files, so each phase has one node directory "
        f"covering every segment.)\n\n"
        f"## **Existing content** of each phase (MUST be merged, never dropped)\n"
        f"{phases_text}\n\n"
        f"## MERGE rules (follow strictly)\n"
        f"For each phase, first READ the existing per-skill `.md` files + manifest in "
        f"`<existing>` above, then:\n"
        f"1. **Keep existing cards verbatim** (do not touch their `<id>.md`; keep their `id`, "
        f"`problem`, `fix`, `source_tasks`).\n"
        f"2. **New failure mode this run** (it really appears in run_artifacts and no existing "
        f"card covers it) → **create a new `<id>.md`** with `source_tasks: [\"{task_name}\"]`; "
        f"continue the existing id prefix style (GR/L/T/P/A …) with the next number; **file name = "
        f"`<id>` (lower case)**.\n"
        f"3. **An existing problem recurred this run and the fix improved** → update the How to "
        f"fix section of that `<id>.md`, append `\"{task_name}\"` to its frontmatter "
        f"`source_tasks` (if not already there), and append it in the manifest too.\n"
        f"4. **An existing problem did not occur this run** → leave it as is; **do not touch its "
        f"file / source_tasks**.\n"
        f"5. A phase with no new or recurring problem this run → **do not rewrite its files**.\n"
        f"6. **Never overwrite, drop, or reorder existing `<id>.md` files.** The card count can "
        f"only stay the same or grow.\n"
        f"7. For every card you change or add, update `skills[]` in manifest.json too (each "
        f"entry `{{id,problem,fix,source_tasks}}`), so the manifest and the `.md` files match one "
        f"to one (the shrink guard checks this).\n\n"
        f"## manifest schema (manifest.json in each node directory)\n"
        f"```json\n{_NODE_MANIFEST_SCHEMA}\n```\n"
        f"Each card = `{{id, problem, fix, source_tasks}}`. `source_tasks` lists the tasks in "
        f"which **this failure mode was observed**. **Do not** write `node` / `file` fields (old "
        f"schema).\n\n"
        f"## Per-skill file format (each `<id>.md`)\n"
        f"```markdown\n---\nname: <id>\ndescription: <one sentence: Use when...>\nphase: <ph>\n"
        f"source_tasks: [\"{task_name}\"]\n---\n\n# <id> — the problem in one sentence\n\n"
        f"## Problem\n<the failure, its root cause, why the default approach does not work>\n\n"
        f"## How to fix\n<the concrete approach, thresholds, fallback / retry, and why these "
        f"values>\n\n"
        f"## Code links\n- [file.py](/harnesspai/code_library/.../file.py)\n"
        f"```\n"
        f"Rich markdown is fine (`###` sub-sections, ```python blocks). Write code links with a "
        f"leading slash `/harnesspai/...` (clickable) and the basename as the label. **Do not write "
        f"`skills.md`** (deprecated).\n\n"
        f"## Code files actually changed during evolution (when a card's problem / fix refers to "
        f"code, **give the canonical path**, e.g. `TRANSPORT_CLEARANCE` in "
        f"`object/task8/transport.py::transport`, not a bare file name)\n"
        f"  targets: {targets}\n  promoted: {promoted}\n"
        f"  (Note: each phase node's `reference.py` is generated automatically by "
        f"enrich_skill_code.py — **do not write .py files**; write only the cards + "
        f"manifest.json.)\n\n"
        f"## Full diagnostic material from this run (**distil every card from this; do not "
        f"invent anything**)\n"
        f"<run_artifacts>\n{artifacts}\n</run_artifacts>\n\n"
        f"## Deliverables\n"
        f"1. Phases with new / recurring problems: write / update `nodes/<ph>/<id>.md` (one file "
        f"per card) + update `nodes/<ph>/manifest.json` (all existing + new cards).\n"
        f"2. `shared/*.md`: if this run used a new cross-node helper, **append** it under a "
        f"`## from {task_name}` section (never overwrite).\n"
        f"3. `README.md`: update the archetype index (append `{task_name}` to the contributing "
        f"tasks).\n"
        f"When done, say in 1-2 sentences which phases got new or updated cards and how many new "
        f"skills there are. Do not run any rollout."
    )


async def write_skills(
    *,
    suite: str,
    task_name: str,
    graph_path: str,
    run_dir: str | Path,
    targets: list[str],
    promoted: list[str],
    codex_model: str | None = CODEX_MODEL,
    bench: str | None = None,
    run_coder=run_codex,
) -> dict[str, Any]:
    """Distill a converged run into the cross-task node skill tree (MERGE, not overwrite).

    Seeds the archetype's ``graph.json`` + per-phase node skeletons deterministically,
    snapshots existing cards, then asks one Codex agent to MERGE this run's failure
    modes into the shared node skills. A shrink guard rejects writebacks that lose
    existing cards (overwrite instead of merge). ``task_name`` is recorded as
    ``source_tasks`` provenance, NOT a directory key.

    ``bench`` selects which benchmark's ``skill_library/<bench>/graphs/`` tree is
    written (default LIBERO). The mechanism is graph-driven, so any benchmark works
    once its tree exists — the caller (evolve.py) infers it from the graph path.

    Returns ``{"skill_dir", "skill_dirs", "written", "ok", "error"}``.
    Never raises — a writeback failure degrades to ``ok=False``."""
    run_dir = Path(run_dir)
    result: dict[str, Any] = {"skill_dir": "", "skill_dirs": [], "written": [],
                              "ok": False, "error": None}
    try:
        roots = gs.benchmark_roots(bench)
        graph = gs.load_graph(graph_path, bench=bench)
        archetype = gs.graph_archetype_key(graph)
        phases = _graph_phases(graph)
        archetype_dir = roots.graphs_root / archetype
        result["skill_dir"] = str(archetype_dir)

        # 1) seed the shared tree (idempotent): graph.json + per-phase skeletons + shared/
        _seed_graph(archetype, graph_path, roots=roots)
        roots.shared_dir.mkdir(parents=True, exist_ok=True)
        skill_dirs: list[str] = []
        for ph in phases:
            skill_dirs.append(str(_seed_phase(archetype, ph, roots=roots)))
        result["skill_dirs"] = skill_dirs

        # 2) gather run artifacts (nothing to summarize → bail)
        artifacts = _gather_run_artifacts(run_dir)
        if not artifacts.strip():
            result["error"] = "no run artifacts to summarize"
            return result

        # 3) snapshot existing cards (for prompt + shrink guard)
        existing = _snapshot_existing(archetype, phases, roots=roots)

        prompt = _build_prompt(
            task_name=task_name, archetype=archetype, phases=phases, graph=graph,
            artifacts=artifacts, targets=targets, promoted=promoted, suite=suite,
            existing=existing, roots=roots)

        # 4) run the summarizer (merge into the shared tree). Codex may only write
        # inside this benchmark's skill tree: cwd is the skill root and the sandbox
        # is workspace-write, so code_library and the run dir stay untouched. The
        # run dir is added read-only via the prompt (artifacts are inlined).
        res = await run_coder(
            prompt, cwd=roots.skill_root, model=codex_model, sandbox="workspace-write",
            ephemeral=True, timeout_s=1800.0, verbose=False,
        )
        if not res.get("ok"):
            raise RuntimeError(f"skill summarizer failed: {(res.get('stderr') or '')[-400:]}")

        # 5) collect written files (everything that now exists in the skill tree scope)
        written: list[str] = []
        for p in sorted(archetype_dir.rglob("*")):
            if p.is_file():
                written.append(str(p.resolve()))
        for p in sorted(roots.shared_dir.glob("*.md")):
            written.append(str(p.resolve()))
        readme = roots.skill_root / "README.md"
        if readme.is_file():
            written.append(str(readme.resolve()))
        result["written"] = sorted(set(written))

        # 6) shrink guard: every phase manifest present, skills is a list, no
        #    existing card id was lost (merge, not overwrite), and every manifest
        #    id has a matching per-skill <id>.md file (the reader globs *.md, so a
        #    manifest entry without a file is invisible — flag the drift).
        guard_errors: list[str] = []
        for ph in phases:
            d = archetype_dir / "nodes" / ph
            mf = gs.load_manifest(d)
            cards = mf.get("skills")
            if not isinstance(cards, list):
                guard_errors.append(f"phase {ph}: manifest missing or skills is not a list (overwritten?)")
                continue
            new_ids = {c.get("id") for c in cards}
            lost = existing[ph]["ids"] - new_ids
            if lost:
                guard_errors.append(
                    f"phase {ph}: existing cards lost {sorted(lost)} (card count shrank — overwritten instead of merged?)")
            new_stems = {p.stem for p in d.glob("*.md")} if d.is_dir() else set()
            lost_md = existing[ph].get("md_stems", set()) - new_stems
            if lost_md:
                guard_errors.append(
                    f"phase {ph}: existing <id>.md lost {sorted(lost_md)} (file deleted?)")
            # manifest id ↔ .md stem must match (both lowercased ids)
            mf_ids = {str(c.get("id", "")).lower() for c in cards}
            drift = (mf_ids - new_stems) | (new_stems - mf_ids - existing[ph]["ids"])
            if drift:
                guard_errors.append(
                    f"phase {ph}: manifest and .md files disagree {sorted(drift)} (need syncing)")
        if guard_errors:
            result["ok"] = False
            result["error"] = "shrink guard: " + "; ".join(guard_errors)
        else:
            result["ok"] = True
    except Exception as e:  # noqa: BLE001
        result["error"] = f"{type(e).__name__}: {e}"
    return result
