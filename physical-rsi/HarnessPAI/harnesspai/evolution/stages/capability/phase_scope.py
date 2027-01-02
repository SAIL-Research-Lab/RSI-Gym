"""Data-driven phase scoping for the evolution loop.

Consumes the VLA capability evaluation output (``phase_summary.json`` produced by
``harnesspai.evolution.stages.capability.phase``) and splits a task's graph action phases into:

* **needs_code** — the VLA does poorly here (``fail_point_rate`` high or
  ``completion_rate`` low); codex writes/improves the code for these phases, and
  :mod:`harnesspai.memory.skill.query` looks up reusable cross-task skills first.
* **good** — the VLA handles these; the Planner delegates each to the VLA via
  ``run_policy_phase`` (no code mixin, no phase file).
* **mixed** — indeterminate (blocked upstream or inconsistent); treated as
  VLA-delegated by default.

Enabled by ``evolve.py --only-needs-code-phases``. The option OVERRIDES the
graph-derived full target list (``graph_skill.plan_targets``) with the scoped set:
skeleton files (for the run() wiring) + needs_code phase files only — good-phase
files are dropped from TARGET FILES so codex cannot edit them.

This is the "Codex edits only the phases that go wrong; the VLA/WAM does the rest" requirement,
made data-driven by the VLA eval verdict instead of codex guessing the split. The
hybrid itself (WAM-first, ``run_policy_phase`` for some phases, code mixins for
others) is already first-class in ``CODE_LIBRARY_TEMPLATE.md`` §4/§6 — this module
just tells codex WHICH phases are which.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harnesspai.memory.skill import graph_skill as gs
from harnesspai.memory.skill.query import render_candidate_skills

# Per-task verdicts live under ``runs/<bench>/<suite>/1_capability/phase_capability``
# (written by ``capability.cli phase``); the loop passes that dir explicitly.


@dataclass
class PhaseScope:
    """The VLA-eval verdict for one task, split into needs_code / good / mixed."""
    task_id: int
    task_name: str
    needs_code: list[dict] = field(default_factory=list)
    good: list[dict] = field(default_factory=list)
    mixed: list[dict] = field(default_factory=list)

    @property
    def has_needs_code(self) -> bool:
        return bool(self.needs_code)


def _row(verdict: dict) -> dict:
    """Compact view of one phase_verdicts entry for the prompt + target filter."""
    return {
        "node": verdict.get("node"),
        "label": verdict.get("label", ""),
        "evidence": verdict.get("evidence", ""),
        "fail_point_rate": verdict.get("fail_point_rate"),
        "completion_rate": verdict.get("completion_rate"),
        "verdict": verdict.get("verdict", ""),
    }


def load_phase_verdicts(
    eval_dir: str | Path,
    *,
    task_id: int | None = None,
    task_name: str | None = None,
) -> PhaseScope | None:
    """Read the VLA eval verdict for a task.

    Joins by ``task_name`` primarily — the VLA eval's group-offset task_id (e.g.
    RoboCasa composite_seen eval id 25 for RinseSinkBasin) may differ from the
    graph's per-graph task_id (7), but both are sourced from the graph's
    ``task_name`` field so they always agree there. ``task_id`` is a fallback for
    benchmarks where the eval reused the graph's id. Returns ``None`` if the eval
    ran but found no verdict for this task. Raises a clear ``FileNotFoundError``
    with the remediation command when the eval output doesn't exist at all, so
    the user knows to run ``capability.cli phase`` first.
    """
    eval_dir = Path(eval_dir)
    data: dict[str, Any] | None = None

    def _matches(row: dict) -> bool:
        if task_name and row.get("task_name") == task_name:
            return True
        # only fall back to id when no name was given (name is authoritative)
        if task_name is None and task_id is not None and row.get("task_id") == task_id:
            return True
        return False

    summary = eval_dir / "phase_summary.json"
    if summary.is_file():
        try:
            rows = json.loads(summary.read_text(encoding="utf-8"))
        except ValueError:
            rows = []
        if isinstance(rows, list):
            data = next((r for r in rows if isinstance(r, dict) and _matches(r)), None)
    # per-task json fallback (when no aggregate summary): scan task*.json by name/id
    if data is None:
        for tj in sorted(eval_dir.glob("task*.json")):
            try:
                cand = json.loads(tj.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(cand, dict) and _matches(cand):
                data = cand
                break
    if data is None:
        if not eval_dir.exists():
            raise FileNotFoundError(
                f"VLA eval output not found at {eval_dir}. Run the VLA capability "
                f"evaluation first so the phase split is data-driven:\n"
                f"  python -m harnesspai.evolution.stages.capability.cli phase "
                f"--eval-dir <runs/.../1_capability> --graph-dir <graph dir> --task-id {task_id}\n"
                f"Then re-run evolution with --only-needs-code-phases."
            )
        return None  # eval dir exists but no verdict for this task
    verdicts = data.get("phase_verdicts", []) or []
    return PhaseScope(
        task_id=data.get("task_id", task_id),
        task_name=data.get("task_name", task_name or ""),
        needs_code=[_row(v) for v in verdicts if v.get("needs_code")],
        good=[_row(v) for v in verdicts if v.get("verdict") == "good" and not v.get("needs_code")],
        mixed=[_row(v) for v in verdicts
               if v.get("verdict") == "mixed" and not v.get("needs_code")],
    )


def phase_file_for_label(label: str) -> str:
    """graph action label → the phase ``.py`` filename (mirrors ``derive_phase_files``).

    ``place_straw`` → ``place.py`` (core verb collapses); ``turn_on_toaster`` →
    ``turn_on_toaster.py`` (novel verb stays full-label, one file per distinct
    label); ``perceive`` → ``grounding.py``. Empty/unknown label → ``""`` (no
    file) so a malformed verdict entry (missing ``label``) can't inject a bogus
    ``".py"`` into the needs_code file set."""
    if not label or not label.strip():
        return ""
    if label == "perceive":
        return "grounding.py"
    pt = gs.phase_type(label)
    return f"{pt}.py" if pt else ""


def needs_code_phase_files(scope: PhaseScope) -> list[str]:
    """Distinct phase ``.py`` filenames for the needs_code phases (the code targets).

    Deduped by filename so two needs_code phases sharing a core verb (e.g.
    ``approach_mug`` + ``approach_start_button`` both → ``approach.py``) collapse to
    one file, matching ``derive_phase_files``."""
    files: list[str] = []
    seen: set[str] = set()
    for p in scope.needs_code:
        f = phase_file_for_label(p.get("label", ""))
        if f and f not in seen:
            files.append(f)
            seen.add(f)
    return files


def scoped_targets(
    graph: dict,
    *,
    suite: str,
    task_pkg: str,
    bench: str,
    scope: PhaseScope,
) -> list[str]:
    """Skeleton + needs_code phase files only (good-phase files excluded).

    The full ``graph_skill.plan_targets`` list is filtered to keep skeleton files
    (the run() wiring + config + entrypoint always need editing) + the task
    orchestrator ``<task_pkg>.py`` + ONLY the needs_code phase files. Good-phase
    files are dropped — they are VLA-delegated, no code. Format matches
    ``plan_targets`` (repo-relative paths under code_library/.../)."""
    full = gs.plan_targets(graph, suite=suite, task_pkg=task_pkg, bench=bench)
    skeleton = set(gs.SKELETON_FILES) | {f"{task_pkg}.py"}
    need = set(needs_code_phase_files(scope))
    # grounding.py (the perceive node) is always code infrastructure — the VLA
    # never does Molmo/SAM grounding; it's a code mixin every needs_code phase
    # (approach/grasp/...) depends on. Kept when the graph implies grounding.
    if "grounding.py" in gs.derive_phase_files(graph):
        need.add("grounding.py")
    out: list[str] = []
    for t in full:
        b = Path(t).name
        if b in skeleton or b in need:
            out.append(t)
    return out


def build_vla_scope_context(
    *,
    scope: PhaseScope,
    graph: dict,
    bench: str = "libero",
) -> str:
    """The prompt section: the data-driven phase split + candidate reusable skills.

    Reinforces (1) which phases codex writes code for (needs_code) and which it
    must delegate to the VLA (good/mixed), and (2) the reusable skill cards for
    each needs_code phase so codex studies them before writing fresh code. This
    sits right after ``build_graph_skill_context`` in the writer prompt."""
    if not scope.has_needs_code and not scope.good:
        return ""
    parts = [
        "VLA CAPABILITY VERDICT (data-driven phase split from the VLA eval — it OVERRIDES "
        "the graph-driven 'edit all phases' default for this run):",
        "",
        "  NEEDS_CODE phases (the VLA does poorly here → Codex writes / edits code for "
        "these phases; reuse the candidate skills below before writing new code):",
    ]
    for p in scope.needs_code:
        ev = (p.get("evidence") or "").replace("\n", " ")
        if len(ev) > 180:
            ev = ev[:180] + "…"
        parts.append(
            f"    - {p['node']} {p['label']}  "
            f"(fail_point_rate={p.get('fail_point_rate')}; {ev})"
        )
    parts += [
        "",
        "  GOOD phases (the VLA does well → do NOT write code for them; Planner.run() merges "
        "every run of consecutive good/mixed phases into one WAM-autonomous segment via "
        "run_policy_phase(task_description=TASK_INSTRUCTION, stop_fn=<the next needs_code "
        "handover point>) — do not gate each good phase with its own align/close/corridor "
        "checks, and do not implement them as code mixins. The whole-task prompt lets the WAM "
        "decide the intermediate grasp/transport/place actions itself):",
    ]
    for p in scope.good:
        parts.append(f"    - {p['node']} {p['label']}")
    if scope.mixed:
        parts += [
            "",
            "  MIXED phases (unclear — the VLA gets there but unreliably, or is blocked "
            "upstream): delegate to the VLA via run_policy_phase by default; add code only once "
            "a later round's diagnosis isolates the failure to this phase):",
        ]
        _seen_mix: set[tuple] = set()
        for p in scope.mixed:
            _k = (p.get("node"), p.get("label"))
            if _k in _seen_mix:
                continue
            _seen_mix.add(_k)
            parts.append(f"    - {p['node']} {p['label']}")
    parts += ["", "CANDIDATE REUSABLE SKILLS (per needs_code phase — read before writing new code):"]
    for p in scope.needs_code:
        parts.append(render_candidate_skills(p.get("label", ""), bench=bench))
    parts += [
        "",
        "HARD RULES (this --only-needs-code-phases run):",
        "- Edit only needs_code phase files (+ the skeleton for run() wiring). Good-phase "
        "files are not in TARGET FILES — do not create them. Exception: when one .py serves "
        "both a needs_code and a good phase (verb folding, e.g. approach_mug[needs_code] + "
        "approach_bread[good] share approach.py), it IS in TARGET FILES — write a "
        "run_policy_phase delegation for the good phase in that file and keep the needs_code code.",
        "- Planner.run() merges consecutive good/mixed phases into one WAM-autonomous segment "
        "(whole-task prompt TASK_INSTRUCTION + stop_fn = the next needs_code handover point) "
        "instead of gating each good phase with align/close checks; only needs_code phases use "
        "code mixins. The handover point is the state node before the needs_code action: stop_fn "
        "checks that the EEF is near that state's grounded static target (e.g. the knob in "
        "world frame) or falls back when the budget runs out; either way control passes to the "
        "needs_code mixin, which re-grounds and takes over from any pose. The §8 GT rule still "
        "applies (no privileged state in task code).",
    ]
    return "\n".join(parts)
