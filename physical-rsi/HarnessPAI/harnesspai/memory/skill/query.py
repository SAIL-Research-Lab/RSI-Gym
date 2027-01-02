"""Cross-task skill search over the skill library.

:func:`harnesspai.memory.skill.graph_skill.skill_cards_for_phase` resolves skills for
ONE task's own graph (the ``skills[]`` mounted on its action nodes) or the
LIBERO-style ``graphs/<archetype>/nodes/<phase>/`` tree shared by same-chain tasks.
It does **not** search the RoboCasa ``atomic/<TaskName>/`` manifest corpus across
tasks — and the manifest fields ``node_skills[]`` / ``skills[]`` are otherwise
write-only documentation (no ``.py`` reads them).

This module adds that missing cross-task search. Given a problematic graph phase
label (e.g. ``turn_on_faucet``, ``place_straw``, ``grasp_spout``), it scans every
manifest in the benchmark's skill library and returns reusable ``problem → fix``
skills ranked by relevance (exact-label > exact-verb). It is what
``--only-needs-code-phases`` uses so codex studies/reuses an existing repair
workflow **before** writing new code for a needs_code phase — the "for a failing
phase, first check whether a related skill can be reused" requirement.

Everything here is pure I/O + dict-shuffling (no sim, no agents), so it imports
and unit-tests offline (the standing "do not run it yet" constraint, like ``graph_skill``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harnesspai.memory.skill import graph_skill as gs

# Verbs the skill layer understands for CROSS-TASK generalization. Superset of
# ``gs.SKILL_PHASE_TYPES``: also strips object suffixes from fixture-actuation
# verbs (turn_on / turn_off / open / close / push / slide / scrub / rinse / insert
# / stir / navigate) so e.g. ``turn_on_toaster`` and ``turn_on_sink_faucet`` share
# the ``turn_on`` skill key even though their CODE files stay per-label
# (``turn_on_toaster.py`` vs ``turn_on_sink_faucet.py``).
CROSS_TASK_VERBS: tuple[str, ...] = (
    "turn_on", "turn_off", "approach", "grasp", "lift", "transport", "place",
    "push", "release", "open", "close", "slide", "scrub", "rinse", "insert",
    "stir", "navigate",
)


@dataclass
class SkillHit:
    """One reusable problem→fix skill found for a needs_code phase."""
    task: str               # source task name (e.g. TurnOnSinkFaucet)
    phase: str              # the manifest node_skills[].phase that matched
    name: str               # skill package name (kebab-case) or skill id
    skill_md_path: str      # repo-relative path to SKILL.md ("") if only a card
    problem: str
    fix: str
    source_tasks: list[str] = field(default_factory=list)
    match_kind: str = ""    # exact_label | exact_verb
    score: int = 0          # 3=exact_label, 2=exact_verb


def verb_of(label: str) -> str:
    """Leading known verb of a phase label; ``""`` if none recognized.

    ``turn_on_toaster`` → ``turn_on``; ``approach_mug`` → ``approach``;
    ``scrub_cutting_board`` → ``scrub``; ``perceive`` → ``""`` (grounding, not a
    manip verb). Longest-verb-first so ``turn_on`` is not clipped by a shorter
    prefix (no real overlap here, but the sort is defensive)."""
    if not label:
        return ""
    for v in sorted(CROSS_TASK_VERBS, key=len, reverse=True):
        if label == v or label.startswith(v + "_"):
            return v
    return ""


def _skill_manifests(bench: str) -> list[Path]:
    """Every ``manifest.json`` under the benchmark's skill library.

    Scans ``skill_library/<bench>/`` (catches ``atomic/<Task>/`` +
    ``graphs/<archetype>/nodes/<phase>/``). Cross-benchmark reuse is intentionally
    NOT mixed in here for v1 — the verb filter keeps same-benchmark hits relevant
    and low-noise (a LIBERO basket-rim grasp card would mislead a RoboCasa grasp)."""
    try:
        root = gs.benchmark_roots(bench).skill_root
    except Exception:  # noqa: BLE001
        return []
    if not root.is_dir():
        return []
    return sorted(root.rglob("manifest.json"))


def _manifest_phase_pairs(data: dict[str, Any]) -> list[tuple[str, str | None, str, str]]:
    """Normalize the two manifest schemas into ``(phase, node, name, skill_md_relpath)``.

    * RoboCasa ``atomic/<Task>/manifest.json``: ``node_skills[]`` of
      ``{node, phase, name, path}`` — one pair per graph action node.
    * LIBERO ``graphs/<archetype>/nodes/<phase>/manifest.json``: a top-level
      ``phase`` + ``archetype`` + ``skills[]`` — one pair for the whole node.
    """
    pairs: list[tuple[str, str | None, str, str]] = []
    node_skills = data.get("node_skills") or []
    if node_skills:  # RoboCasa atomic
        for ns in node_skills:
            if not isinstance(ns, dict):
                continue
            pairs.append((ns.get("phase", ""), ns.get("node"),
                          ns.get("name", "") or ns.get("id", ""),
                          ns.get("path", "") or ns.get("file", "")))
    elif data.get("phase"):  # LIBERO graphs node
        pairs.append((data.get("phase", ""), None,
                      data.get("archetype", ""), ""))
    return pairs


def search_skills_for_phase(
    phase_label: str,
    *,
    bench: str = "libero",
    max_hits: int = 6,
) -> list[SkillHit]:
    """Find reusable problem→fix skills across the benchmark's skill library.

    Ranked: exact-label (``turn_on_faucet`` == ``turn_on_faucet``) beats
    exact-verb (``turn_on_faucet`` ~ ``turn_on_sink_faucet``). Only manifests whose
    ``node_skills[].phase`` (or LIBERO top-level ``phase``) matches the phase — by
    label or verb — are returned; no fuzzy substring (too noisy). Returns the
    ``problem``/``fix`` card text + the SKILL.md path so codex can read the full
    repair workflow on disk.
    """
    phase_label = (phase_label or "").strip()
    if not phase_label:
        return []
    verb = verb_of(phase_label)
    hits: list[SkillHit] = []
    for mf in _skill_manifests(bench):
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        task = data.get("task") or mf.parent.name
        skills = data.get("skills", []) or []
        for ph, node, name, path in _manifest_phase_pairs(data):
            ph = (ph or "").strip()
            if not ph:
                continue
            kind = ""
            if ph == phase_label:
                kind = "exact_label"
            elif verb and verb_of(ph) == verb:
                kind = "exact_verb"
            else:
                continue
            # the card(s) for THIS node (RoboCasa links via skills[].node);
            # fall back to all skills[] for the LIBERO one-node manifest.
            node_cards = ([c for c in skills if c.get("node") == node]
                          if node else [])
            cards = node_cards or skills
            for c in cards[:2]:
                if not isinstance(c, dict):
                    continue
                sk_rel = c.get("file") or path or ""
                sk_abs = ""
                if sk_rel:
                    p = Path(sk_rel)
                    sk_abs = str(p) if p.is_absolute() else str(mf.parent / p)
                hits.append(SkillHit(
                    task=task, phase=ph,
                    name=name or c.get("id", ""),
                    skill_md_path=sk_abs,
                    problem=c.get("problem", "") or "",
                    fix=c.get("fix", "") or "",
                    source_tasks=list(c.get("source_tasks", []) or []),
                    match_kind=kind,
                    score=3 if kind == "exact_label" else 2,
                ))
    # dedup by (task, phase, name); keep the highest-scoring match kind
    best: dict[tuple[str, str, str], SkillHit] = {}
    for h in hits:
        k = (h.task, h.phase, h.name)
        if k not in best or h.score > best[k].score:
            best[k] = h
    return sorted(best.values(), key=lambda h: (-h.score, h.task, h.phase))[:max_hits]


def render_candidate_skills(
    phase_label: str,
    *,
    bench: str = "libero",
    max_hits: int = 6,
) -> str:
    """Prompt block: candidate reusable skills for ONE needs_code phase.

    Emits a ``<candidate_skills phase="…">`` block listing each hit's match
    strength, source task/phase, the problem→fix card, and the SKILL.md path for
    codex to read. When the library has no match, says so explicitly so codex
    knows to write fresh code (not that it searched and silently found nothing)."""
    hits = search_skills_for_phase(phase_label, bench=bench, max_hits=max_hits)
    verb = verb_of(phase_label) or phase_label
    if not hits:
        return (
            f'<candidate_skills phase="{phase_label}">\n'
            f"  no cross-task problem→fix skill for the verb {verb} in the library. Write new "
            f"code with the §7 phase-mixin signature (see the §4 run_policy_phase WAM-first hybrid).\n"
            f"</candidate_skills>"
        )
    lines = [
        f'<candidate_skills phase="{phase_label}">',
        f"  BEFORE writing new code, study how these library skills fixed the problem and "
        f"reuse them where possible (matched on the verb {verb}; EXACT = same label, "
        f"verb = same verb, different object):",
    ]
    for h in hits:
        tag = "EXACT" if h.match_kind == "exact_label" else "verb"
        lines.append(f"  - [{tag}] task={h.task} phase={h.phase} skill={h.name}")
        if h.problem:
            lines.append(f"      problem: {h.problem}")
        if h.fix:
            lines.append(f"      fix: {h.fix}")
        if h.skill_md_path:
            lines.append(f"      SKILL.md: {h.skill_md_path}")
    lines.append("</candidate_skills>")
    return "\n".join(lines)
