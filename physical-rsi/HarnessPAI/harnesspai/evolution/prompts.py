"""All prompts for the evolution loop (Codex writes, Gemini diagnoses).

Pulled out of ``loop.py`` so you can edit the wording in one place without
touching the loop logic. Each round:

  ①   Codex EDIT              — sole writer (workspace-write) on the isolated candidate
  ②.5 Gemini VIDEO DIAGNOSIS  — node-by-node verdict vs. the task graph (no edits)
  ③④  Codex SELF-REVIEW+SYNTH — read-only; turns the evidence into the next instruction

Edit these freely:
  * ``CODEX_EDIT_PREFIX`` / ``CODEX_ANALYZE_SYNTH_PREFIX`` — role text per step.
  * ``build_codex_edit_prompt`` / ``build_codex_analyze_synth_prompt`` — per-round prompts.
  * ``code_library/TEMPLATE.md`` — the authoritative structure spec injected into the
    edit prompt (planning.py + config.py + drivers.py + graph-derived phase files;
    run() is a hard-coded single-pass state machine, NOT a runtime graph interpreter).
"""

from __future__ import annotations

import json
from pathlib import Path

from harnesspai import config, layout
from harnesspai.evolution.stages.capability import paths
from harnesspai.memory.skill import graph_skill as gs
from harnesspai.evolution.diagnose.target_state import format_runtime_contract


# --------------------------------------------------------------------------- #
# run-artifact readers — the per-task stage artifacts that anchor evolution
# --------------------------------------------------------------------------- #
# Each task's optional stages write under ``runs/<bench>/<suite>/`` (harnesspai.layout):
#   0_expert/task<N>.md                 — per-node expert understanding
#                                         (the ②.5 gemini judging baseline)
#   1_capability/task<N>_eval.json      — VLA sub-prompt text + reliability
#                                         (① uses these verbatim as GRASP/PLACE prompts)
#   2_perception/task<N>/prompts.json   — perception wording (molmo/sam multi-phrase
#                                         queries + notes → config.py grounding constants)
# These are read here and injected into the edit prompt (perception+VLA) and the
# ②.5 expert description (expert-understand), so the evolved code is grounded in
# the actual verified perception/VLA wording rather than guessed.


def _perception_task_dir(suite: str, task_id: int) -> Path:
    return layout.stage_dir(suite, "perception") / f"task{task_id}"


def load_harness_perception(suite: str, task_id: int) -> str:
    """2_perception/task<N>/prompts.json — molmo/sam multi-phrase queries + notes.
    Empty string if missing (degrades silently)."""
    p = _perception_task_dir(suite, task_id) / "prompts.json"
    if not p.is_file():
        return ""
    try:
        return p.read_text(encoding="utf-8")
    except Exception:  # noqa: BLE001
        return ""


def perceive_module_path(suite: str, task_id: int) -> Path | None:
    """The ready-made perception script for this task, e.g.
    ``2_perception/task0/perceive_task0.py``. Returns None if absent.

    This is a **complete, verified perception implementation** the evolved code
    should call directly (``perceive(frame_rgb, sam_text_fn, molmo_fn,
    identify_fn, prompts) -> {nouns, relations}``) — ① must NOT rewrite
    perception from prompts.json; it wires this module into grounding.py."""
    p = _perception_task_dir(suite, task_id) / f"perceive_task{task_id}.py"
    return p if p.is_file() else None


def load_perception_notes(suite: str, task_id: int) -> str:
    """2_perception/task<N>/notes.md — task-specific perception caveats (optional)."""
    p = _perception_task_dir(suite, task_id) / "notes.md"
    return p.read_text(encoding="utf-8").strip() if p.is_file() else ""


def load_harness_vla_eval(suite: str, task_id: int) -> dict:
    """1_capability/task<N>_eval.json — {split_prompts, prompt_reliability,
    success_rate, ...}. Empty dict if missing."""
    d = layout.stage_dir(suite, "capability")
    p = d / f"task{task_id}_eval.json"
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def load_expert_understand(suite: str, task_id: int) -> str:
    """0_expert/task<N>.md — human-written per-node expert understanding,
    the ②.5 judging baseline. Empty string if missing."""
    p = layout.stage_dir(suite, "expert") / f"task{task_id}.md"
    if not p.is_file():
        return ""
    try:
        return p.read_text(encoding="utf-8")
    except Exception:  # noqa: BLE001
        return ""


def load_perturb_success_video(suite: str, task_id: int, kind: str) -> Path | None:
    """Find a success-baseline video for a perturbation suite (swap/task).

    Reads ``1_capability/{kind}_test/_summary.json`` → ``per_task["<N>"]``; if
    that task has ``successes > 0``, locates the first successful episode's
    ``success.mp4`` under ``{kind}_test/task<N>/ep<M>/`` and returns
    its path. Returns None if the task was never successful (→ ②.5 skips that suite).

    ``kind`` is "swap" or "task" (the perturbation dimension). ``suite`` is the
    BASE suite id (libero_object) — harness dir is shared across base+swap+task.
    """
    d = layout.stage_dir(suite, "capability")
    summary = d / f"{kind}_test" / "_summary.json"
    if not summary.is_file():
        return None
    try:
        data = json.loads(summary.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    entry = (data.get("per_task") or {}).get(str(task_id)) or {}
    if not entry or entry.get("successes", 0) <= 0:
        return None  # never succeeded on swap/task → ②.5 skips it
    # the first successful episode's success.mp4
    pert_dir = paths.variant_dir(d, kind)  # d/<kind>_test
    results_jsonl = paths.results_jsonl(pert_dir, task_id)
    if not results_jsonl.is_file():
        return None
    try:
        with results_jsonl.open() as f:
            for line in f:
                rec = json.loads(line)
                if rec.get("success") and rec.get("episode") is not None:
                    mp4 = paths.episode_dir(pert_dir, task_id, rec["episode"]) / "success.mp4"
                    if mp4.is_file():
                        return mp4
    except Exception:  # noqa: BLE001
        return None
    return None


def build_harness_context(*, suite: str, task_id: int, task_name: str | None = None) -> str:
    """Render the perception + VLA-eval harness artifacts as prompt text for ①.

    This is what grounds the evolved ``config.py`` / ``grounding.py`` in the
    **actual verified** perception code + VLA sub-prompts — instead of ①
    guessing. The expert-understand doc is NOT included here: it is a ②.5 judging
    baseline, fed to gemini, not to the writer.
    """
    parts: list[str] = []
    tdir = _perception_task_dir(suite, task_id)

    parts += [
        format_runtime_contract(suite, task_id),
        "",
        "FINE MANIPULATION USES THE WRIST CAMERA (hard requirement, e.g. the generated lift.py):",
        "- Judge fine-grained phases such as lift / grasp from the **wrist camera** "
        "(eye_in_hand / robot0_eye_in_hand_image): at every step or check of the lift, confirm "
        "from the wrist image that the object is still between the fingers — not from a single "
        "agentview binarisation or distance threshold.",
        "- How to read it (LIBERO; flipped like agentview, so flip it back): "
        "`wrist = np.ascontiguousarray(obs[\"robot0_eye_in_hand_image\"][::-1, ::-1])`; "
        "same size as the VLA input (see resize_with_pad for observation/wrist_image in the TEMPLATE).",
        "- When the check fails, log which wrist frame it was based on. Do not bypass the visual "
        "check with gripper spread / height differences computed by the task code.",
        "",
    ]

    # ── perception: prefer the ready-made perceive_task<N>.py ──────────────
    # Generic rules only. Task-specific facts (which phrasings, …) live in the
    # module itself + the task dir's notes.md.
    pmod = perceive_module_path(suite, task_id)
    if pmod:
        rel = pmod.relative_to(config.ROOT)
        parts += [
            "PERCEPTION CODE (2_perception — a ready, verified perception module; call it, do not rewrite it):",
            f"  module: {rel}",
            f"  directory: {tdir.relative_to(config.ROOT)} (prompts.json is the prompts argument of perceive())",
            "  interface: perceive(frame_rgb, sam_text_fn, molmo_fn, identify_fn, prompts) -> "
            "{nouns:[{noun,point,found,located,grounding,mask,rgb,...}], "
            "relations:[{obj,relation,landmark,obj_point,obj_located,landmark_located,...}]}",
            "- Read this module before using it, to see how it tells this task's objects apart; "
            "do not guess from the task name.",
            "- The perception module is not a target: do not edit it, and do not bypass it in "
            "grounding.py by calling SAM/Molmo yourself. grounding.py only calls perceive() for "
            "point/mask/relation and back-projects to world xyz with the depth image; it never "
            "changes the perception result. sam_text_fn / molmo_fn come from drivers.py.",
            "- Only when rollouts keep failing because of perception AND ③④ points at the "
            "perception module, say in the ③④ conclusion that the perception stage must be re-run.",
            "- Perception decides with SAM3 + Molmo only (point by name → SAM segmentation); it "
            "does not depend on resolution or size thresholds. Pass the env's current frame as is; "
            "the returned point/mask are in that frame's coordinates, so back-project with the "
            "same frame's depth image.",
            "",
        ]
        notes = load_perception_notes(suite, task_id)
        if notes:
            parts += [f"PERCEPTION NOTES (task-specific, from 2_perception/task{task_id}/notes.md):",
                      notes, ""]
    else:
        # fallback: no ready-made code, at least give the wording
        perc = load_harness_perception(suite, task_id)
        if perc:
            parts += [
                "PERCEPTION WORDING (2_perception — no ready perceive code; put these "
                "Molmo/SAM phrasings into the config.py grounding constants and follow the notes):",
                "<perception_prompts_json>", perc, "</perception_prompts_json>", "",
            ]

    vla = load_harness_vla_eval(suite, task_id)
    if vla:
        splits = vla.get("split_prompts") or []
        rel = vla.get("prompt_reliability") or []
        parts += [
            "VLA SUB-PROMPTS (1_capability — sub-prompts verified by rollouts, with "
            "reliability. Use these texts VERBATIM for GRASP_PROMPT / PLACE_PROMPT in the "
            "grasp/put phases; approach / transport / coarse place are code-servoed and need no "
            "VLA prompt):",
            f"  whole-task success rate: {vla.get('success_rate')}  "
            "(reliability: high ≥0.9 / medium ≥0.7 / low <0.7)",
        ]
        for r in rel:
            parts.append(f"  - [{r.get('reliability')}] {r.get('prompt')!r}  "
                         f"(success rate {r.get('success_rate')})")
        parts += ["", "  split_prompts in full:", json.dumps(splits, ensure_ascii=False, indent=2), ""]
    if not parts:
        return ("(no perception / VLA stage artifacts found — ① has to judge on its own; "
                "check runs/<bench>/<suite>/ and --task-id)")
    return "\n".join(parts)



# --------------------------------------------------------------------------- #
# code-library structure template injected into the edit prompt
# --------------------------------------------------------------------------- #
# The AUTHORITATIVE structure spec: describes the actual, promotable code_library
# layout (planning.py + config.py + drivers.py + graph-derived phase files, a
# single-pass hard-coded run() state machine).
CODE_LIBRARY_TEMPLATE = config.CODE_LIBRARY_DIR / "TEMPLATE.md"


def load_code_library_template() -> str:
    """Return the code-library structure template (empty string if missing)."""
    try:
        return CODE_LIBRARY_TEMPLATE.read_text(encoding="utf-8")
    except Exception:  # noqa: BLE001
        return ""


# --------------------------------------------------------------------------- #
# graph + skill knowledge injected per round (wires the two libraries in)
# --------------------------------------------------------------------------- #
def build_graph_skill_context(*, graph_path: str, suite: str, task_pkg: str,
                              task_name: str | None = None,
                              targets: list[str] | None = None,
                              max_card_chars: int = 2600) -> str:
    """Render the graph-derived file plan + per-phase skill cards as prompt text.

    Reads the **graph library** (which phase files this task implies) and the
    **skill library** (each node's problem→fix cards). If ``targets`` is given,
    only the skill cards for the phases being edited this round are included
    (precise, token-thrifty per the confirmed design); otherwise all phases."""
    # benchmark is inferred from the graph path (the writeback/read mechanism is
    # graph-driven, not LIBERO-specific) and threaded to both library reads below.
    bench = gs.infer_bench(graph_path)
    try:
        bundle = gs.build_plan_bundle(graph_path=graph_path, suite=suite,
                                      task_pkg=task_pkg, task_name=task_name,
                                      bench=bench)
    except Exception as e:  # noqa: BLE001
        return f"(graph / skill context unavailable: {e})"

    # which phases are in scope this round (normalized by skill_phase so per-object
    # release_<obj>.py files map to the shared 'release' card key)
    if targets:
        scope = []
        for t in targets:
            ph = gs.phase_for_target(t)
            if ph not in scope:
                scope.append(ph)
    else:
        scope = list(dict.fromkeys(
            gs.skill_phase(Path(f).stem) for f in bundle["phase_files"]))

    parts = [
        "GRAPH-DERIVED FILE PLAN (files come from the task graph, not a fixed list):",
        f"  suite={suite}  task_pkg={task_pkg}",
        f"  action nodes: {' → '.join(bundle['action_labels'])}",
    ]
    if bundle.get("subtasks"):
        objs = [s.get("object_label") for s in bundle["subtasks"]]
        parts.append(f"  subtasks (multi-segment, same phase files reused): {objs}")
    parts += [
        f"  skeleton files (fixed): {', '.join(bundle['skeleton_files'])}",
        f"  phase files (derived): {', '.join(bundle['phase_files'])}",
        "",
        "SKILL CARDS (problem → fix knowledge for the phases you edit this round; implement "
        "the fallbacks / retries they name):",
    ]
    for ph in scope:
        card = bundle["skill_cards"].get(ph) or ""
        if not card:
            # safety net (scope is already keyed by skill_phase, so this rarely
            # misses); pass the loaded graph so the archetype can be located
            card = gs.skill_cards_for_phase(suite, ph, task_name=task_name,
                                            graph=bundle["graph"], bench=bench)
        if card:
            if len(card) > max_card_chars:
                card = card[:max_card_chars] + "\n…(truncated; read the full card file if needed)"
            parts += [f"<skill phase=\"{ph}\">", card, "</skill>", ""]
        else:
            parts.append(f"<skill phase=\"{ph}\">(no skill card on record)</skill>")
    # shared primitives (cross-node, same for every phase)
    shared = bundle.get("shared_docs") or {}
    if shared:
        parts.append("SHARED PRIMITIVES (cross-node; reuse, do not rewrite): "
                     + ", ".join(shared.keys()))
    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# system-prompt appends / prefixes (per role)
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# role prefixes
# --------------------------------------------------------------------------- #
CODEX_EDIT_PREFIX = (
    "You are the **sole writer** of the evolution loop. You have workspace-write access and "
    "edit the target files directly. Follow the code-library structure template given in this "
    "prompt (planning.py + config.py + drivers.py + graph-derived phase files; run() is a "
    "hard-coded single-pass state machine and does not read the graph at runtime). Every round "
    "is evaluated on the full episode batch named in this prompt, so never tune for a single "
    "episode. When done, explain in 2-3 lines: (a) what you changed, (b) why, (c) what you "
    "expect to improve in the rollout. Do not run rollouts yourself.\n\n"
    "**Task-package isolation (hard rule)**: every task package is implemented on its own. Never "
    "import from another taskN package, and never cp/rsync/copy another task package as the new "
    "one. You may Read a neighbouring implementation to understand interfaces, but write the "
    "implementation yourself in the current target files; relative imports inside the same task "
    "package are fine.\n\n"
    "**⚠ Mandatory final self-check (skipping it wastes the whole rollout round)**: after "
    "writing all files, run:\n"
    "  python -c \"import harnesspai.code_library.<bench>.<suite>.taskN; print('ok')\"\n"
    "  python -m harnesspai.code_library.<bench>.<suite>.taskN --help\n"
    "Step ① is done only when both pass. Rollouts start with `python -m ...taskN`; if the entry "
    "point (__main__.py + run_task in taskN.py) does not start, all N episodes fail with "
    "ModuleNotFoundError and the round is wasted. A new task package needs all three files: "
    "__init__.py + __main__.py (imports run_task) + taskN.py (defines run_task)."
)

CODEX_ANALYZE_SYNTH_PREFIX = (
    "You are the **self-reviewer + synthesizer** of the evolution loop (read-only, "
    "sandbox=read-only). In the previous step you were the writer of the target code. You now "
    "get: the evolved code, this round's before→after diff, and the rollout result (including "
    "the Gemini video diagnosis). Your job: "
    "(1) diagnose the root cause of the rollout failure yourself (which graph phase; which "
    "spatial / temporal / force problem); "
    "(2) turn it into **one** concrete instruction telling the next round's writer (also you) "
    "what to change (which file / function / change / expected effect). If the result is "
    "already correct, output CONVERGED. "
    "Each suite's target is the goal given for that suite in the EVOLUTION SUCCESS CONTRACT "
    "below (a perturbation suite's target may differ from the task instruction; that is "
    "expected). Whether the target or task identity mismatches is decided by the framework — "
    "it counts only when the rollout result contains a HARD GATE, and then you fix it first; "
    "never decide it yourself by comparing the runtime target with the task instruction. "
    "Output CONVERGED only when every episode of the full batch succeeds.\n\n"
    "Output format (use exactly these three markdown headings, verbatim, in this order):\n"
    "## Root cause\n"
    "<failure type: startup hard error / policy failure (spatial/temporal/force) / ...; which "
    "phase it breaks in; evidence>\n"
    "## Evidence\n"
    "<the evidence you relied on: which stderr line, which video frame / graph node, which part "
    "of the diff, which state node>\n"
    "## Next change\n"
    "<file / function / concrete change / expected effect; write CONVERGED here if nothing needs "
    "to change>"
)


# --------------------------------------------------------------------------- #
# per-round user prompts
# --------------------------------------------------------------------------- #
def build_codex_edit_prompt(*, task: str, targets: list[str], diff: str,
                            instruction: str, round_i: int,
                            episode_start: int = 50, episode_end: int = 65,
                            graph_path: str | None = None, suite: str | None = None,
                            task_pkg: str | None = None,
                            task_name: str | None = None,
                            task_id: int | None = None,
                            smoke_failure: str | None = None,
                            smoke_attempt: int = 0, smoke_max: int = 0,
                            success_contract: str = "",
                            vla_scope_context: str | None = None) -> str:
    """① Codex edit (writer, workspace-write). round 0 uses the task; later rounds
    use the ③④ instruction.

    The code-library structure template is always injected so the writer keeps code
    in the actual promotable structure (planning.py + config.py + drivers.py +
    graph-derived phase files; a hard-coded single-pass run() state machine). When
    ``graph_path``/``suite``/``task_pkg`` are given, the graph-derived file plan and
    the per-node skill cards (for the phases in ``targets``) are injected too — this
    is how the graph library + skill library reach the writer."""
    parts = [CODEX_EDIT_PREFIX, "", f"TASK: {task}"]
    if success_contract:
        parts += [success_contract, ""]
    parts += [
        f"EVALUATION BATCH: every round evaluates every episode in [{episode_start}, {episode_end}); "
        "improve the aggregate result, do not optimize for one episode.",
        "",
    ]
    tmpl = load_code_library_template()
    if tmpl:
        parts += [
            "CODE-LIBRARY STRUCTURE TEMPLATE (write / keep the target code in THIS "
            "structure — it is authoritative; the run() state machine is hard-coded from "
            "the graph at write time and does not read the graph at runtime):",
            "<code_library_template>", tmpl, "</code_library_template>", "",
        ]
    if graph_path and suite and task_pkg:
        parts += [build_graph_skill_context(
            graph_path=graph_path, suite=suite, task_pkg=task_pkg,
            task_name=task_name, targets=targets), ""]
    if vla_scope_context:
        parts += [vla_scope_context, ""]
    if task_id is not None:
        graph_name = Path(graph_path).name if graph_path else "(missing graph)"
        graph_task_id = "unknown"
        if graph_path:
            try:
                graph_task_id = json.loads(
                    Path(graph_path).read_text(encoding="utf-8")
                ).get("task_id", "unknown")
            except (OSError, TypeError, ValueError):
                graph_task_id = "unreadable"
        parts += [
            "TASK IDENTITY CONTRACT (set by the framework; do not reinterpret):",
            f"- expected task_id={task_id}",
            f"- graph task_id={graph_task_id}",
            f"- expected task package={task_pkg or f'task{task_id}'}",
            f"- expected graph file={graph_name}",
            f"- config.py must expose TASK_ID={task_id}",
            f"- _GRAPH_FILES must reference task{task_id}.json",
            "- never import code from another taskN package",
            "- never change target nouns to hide a TASK_ID / graph / package mismatch",
            "",
        ]
    if suite and task_id is not None:
        parts += [
            build_harness_context(suite=suite, task_id=task_id, task_name=task_name),
            "",
        ]
    parts += [
        f"TARGET FILES (edit only these): {', '.join(targets) or '(whole repo)'}",
        "",
        f"CURRENT CUMULATIVE DIFF (evolution so far):\n{diff or '(none yet)'}",
        "",
    ]
    if smoke_failure:
        parts += [
            f"⚠ SAME-ROUND PREFLIGHT FAILED (attempt {smoke_attempt + 1}/{smoke_max + 1}) — "
            f"your last edit did not pass the entry-point / identity / isolation checks:\n{smoke_failure}",
            "Fix the entry point, TASK_ID, graph wiring or cross-task import first, then the "
            f"policy logic. {smoke_max - smoke_attempt} retries left.",
            "",
        ]
    if instruction:
        parts += [
            "INSTRUCTION FOR THIS ROUND (from last round's ③④ self-review of the rollout and "
            f"the Gemini diagnosis — follow it):\n{instruction}",
            "",
        ]
    parts.append(
        f"Round {round_i} ① (writer): edit the target files, then summarize what / why / expected effect.")
    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# Codex self-review builder
# --------------------------------------------------------------------------- #
def build_codex_analyze_synth_prompt(*, task: str, targets: list[str], diagnosis: str,
                                     round_diff: str,
                                     round_i: int = 0,
                                     success_contract: str = "") -> str:
    """③④ Codex self-review + synthesis (read-only → next round's instruction)."""
    parts = [
        CODEX_ANALYZE_SYNTH_PREFIX, "",
        f"TASK: {task}", "",
    ]
    if success_contract:
        parts += [success_contract, ""]
    parts += [
        f"TARGET FILES (read the evolved versions on disk): {', '.join(targets)}", "",
        f"THIS ROUND'S CODE DIFF (before → after):\n{round_diff or '(none)'}", "",
        f"ROLLOUT RESULT (including the video diagnosis):\n{diagnosis or '(no rollout output)'}", "",
    ]
    parts.append(
        f"Round {round_i} ③④: find the rollout's root cause and turn it into one instruction for "
        "the next round (file / function / change / expected effect). If it is already correct, "
        "output CONVERGED.")
    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# graph-grounded video diagnosis (whole rollout + the graph's expected states)
# --------------------------------------------------------------------------- #
# ②.5 (harnesspai/evolution/diagnose/video.py). Gemini always sees the WHOLE video
# plus the graph — no per-phase slicing: the expert video is understood *against the
# graph* (per state node), then the whole rollout is checked against the same graph
# to localize the first anomalous node. Gemini only reports what went wrong — it
# gives no reward. Both use the ``graph_expectations_text`` rendering as ``{graph}``.

EXPERT_GRAPH_UNDERSTAND_PROMPT = (
    "This video is a **successful** expert demonstration of a robot manipulation task. Below is "
    "the task graph (the expected state machine); each node is a state the expert must reach, "
    "or an action it must perform, in order:\n\n"
    "{graph}\n\n"
    "**Go through the nodes above one by one** and describe how the expert reaches / performs "
    "each in the video: when it approaches, from which direction it contacts the target, when "
    "the gripper closes, how contact is held, when it lifts, moves, pushes/pulls, releases and "
    "retreats — and which graph node each of these belongs to; how the objects move. Give "
    "video frames or relative times where you can, and the order of the actions. Follow the "
    "graph order, one or two sentences per node, about 200 words in total. "
    "No code, and nothing beyond what the graph and the video show."
)

GRAPH_ANOMALY_PROMPT = (
    "TASK: {task}\n\n"
    "Task graph (expected state machine; the expert reaches these in order):\n{graph}\n\n"
    "Per-node description of the expert video (reference):\n{expert_desc}\n\n"
    "Attached is the **whole rollout video of this round**. Check it against the graph above: "
    "how far did this execution get, and where did it go wrong? Answer in markdown with this "
    "structure:\n\n"
    "### Per-node outcome\n"
    "One line per **state node** of the graph: "
    "`- <node id> <label>: reached / not reached — evidence (what you saw in the video)`\n\n"
    "### First anomalous node\n"
    "- Node: `<id + label of the first node not reached or anomalous>` (write \"none, task "
    "succeeded\" if every node was reached)\n"
    "- What happened: ... (what exactly the video shows)\n"
    "- Likely root cause: ... (spatial / temporal / force, and specific — e.g. \"gripper closed "
    "too late\", \"lifted before the grasp was secure\", \"approach angle hit the rim\", "
    "\"object slipped during transport\"; give the frame / time of the first deviation, the "
    "contact point and the force direction)\n"
    "- Suggested change: ... (which phase's behaviour to change, and how)\n\n"
    "Base this only on the video and the graph. No guessing, no code."
)


def build_video_diagnosis_section(report: str) -> str:
    """Wrap a ②.5 video-diagnosis report into the ``diagnosis`` string.

    The ③④ Codex self-review prompt reads the ``diagnosis`` field, so splicing the
    video report here reaches it with no prompt plumbing changes. Empty report → empty string (nothing added)."""
    if not report or not report.strip():
        return ""
    return (
        "\nVIDEO DIAGNOSIS (Gemini watched the expert video and this round's whole rollout "
        "video and judged them node by node against the graph — use it to localize "
        "spatial / timing errors the text trace cannot show):\n"
        "<video_diagnosis>\n"
        f"{report.strip()}\n"
        "</video_diagnosis>\n"
    )
