"""Prompts for the perception-debugging stage (SAM + Molmo + Gemini + codex).

Prompt families:

  * ``GEMINI_INVENTORY_PROMPT`` — Gemini enumerates EVERY visible object in the
    ready-frame (including distractors the task never mentions). The perception
    pass grounds this list ∪ the task nouns, and Gemini's ``likely_static`` hint
    seeds which objects codex may mark ``persistent``.

  * ``GEMINI_IDENTIFY_PROMPT`` — disambiguation step for visually similar task
    nouns (e.g. the alphabet-soup can vs the tomato-sauce can). SAM3 first
    segments every candidate instance mask; for a mask that several noun queries
    claim, Gemini looks at the cropped region and assigns it to exactly one
    candidate noun (or "unknown"). Replaces Molmo point-detection for the cases
    where Molmo returns the same pixel for two different queries.

  * ``GEMINI_READY_PROMPT`` — Gemini looks at the first few frames of a rollout
    mp4 and decides which frame is the first one where *all* task-relevant
    objects are fully rendered / visible (objects sometimes pop in a frame or
    two late). Returns the chosen frame index + which objects it can see.

  * ``PARSE_TASK_PROMPT`` — decompose an ``original`` LIBERO instruction into
    the two target lists the perception pass must ground: ``nouns`` (physical
    objects to point at) and ``relations`` (object–relation–landmark triples,
    e.g. chocolate-pudding right_of plate).

  * ``GEMINI_VERIFY_PROMPT`` — Gemini looks at the overlay image (Molmo points +
    SAM masks drawn on the ready-frame) plus the target list, and judges each
    noun / relation as pass/fail with a one-line reason. This is the sole
    convergence signal: a task is done when every item passes on every ep.

  * ``CODEX_EVOLVE_PROMPT`` — codex (``codex exec``) is told which items failed
    and why, and edits *only* that task's ``prompts.json`` (the Molmo/SAM query
    phrasings). It never touches perception code.

Gemini routes through the VLM gateway (see ``create_graph/gemini_watch.py``);
codex routes through ``codex_demo.run_codex``.
"""

from __future__ import annotations

# --------------------------------------------------------------------------- #
# ⓪ Gemini: enumerate EVERY visible object in the ready-frame
# --------------------------------------------------------------------------- #
# {task} is the original instruction (context only). The ready-frame is attached
# separately as an image_url. Used once per task to build the grounding set the
# perception pass points Molmo/SAM at (task nouns ∪ this list), so distractors
# (e.g. a red mug the task never mentions) are grounded too.
GEMINI_INVENTORY_PROMPT = """\
You are cataloguing a robot tabletop scene. List EVERY distinct physical object
that is clearly visible in the attached image — not only the ones the task
mentions. Include distractors (extra mugs, bowls, boxes), containers, and large
support surfaces the objects rest on (plate, stove, cabinet, table area, drawer,
basket) when they are visible and relevant as landmarks.

TASK INSTRUCTION (context only, do NOT limit yourself to it): {task}

For each object give a short lowercase noun phrase with disambiguating modifiers
(color / left-right / which one), a one-clause visual description, and whether it
is a STATIC landmark — something that stays put through the task and would remain
in place even if briefly occluded (plate, stove, cabinet, table, drawer, basket
count as static; a mug/box/bowl the robot will move does NOT).

Do not invent objects you cannot see. Do not list the robot arm/gripper.

Return STRICT JSON only (no markdown fences, no prose):
{{
  "objects": [
    {{"name": "...", "description": "...", "likely_static": true/false}}
  ]
}}
"""


# --------------------------------------------------------------------------- #
# ⓪b Gemini: identify a cropped candidate mask (disambiguate similar nouns)
# --------------------------------------------------------------------------- #
# Used when SAM3 returns candidate masks that several task nouns could claim
# (two look-alike cans, two mugs, ...). Each crop is one segmented instance;
# Gemini reads the crop (label text / color / shape) and assigns it to exactly
# one of the candidate nouns. {n_crops} crops are attached as images in order;
# {candidates} is a comma-separated closed set of noun names.
GEMINI_IDENTIFY_PROMPT = """\
You are identifying objects in a robot tabletop scene. The perception system
segmented {n_crops} candidate object regions (each image below is ONE cropped
region, in index order 0..{n_crops}-1). The scene is the INITIAL layout, before
the robot touched anything.

The task needs to tell these objects apart: {candidates}

For EACH crop, decide which ONE of the above candidates it actually is. Look at
the label TEXT printed on the object, its color, and its shape — these are the
ground-truth signals (e.g. a can reading "ALPHABET SOUP" is the alphabet-soup
can; a red can reading "TOMATO SAUCE" is the tomato-sauce can). If a crop shows
something that is NOT any of the candidates (a distractor, the table, a hand),
label it "unknown". Each candidate may be used at most once across the crops
unless two visually identical instances of the same candidate genuinely exist.

Return STRICT JSON only (no markdown fences, no prose):
{{
  "crops": [
    {{"index": 0, "name": "<one candidate or 'unknown'>", "confidence": 0.0-1.0, "reason": "one short clause citing label/color"}}
  ]
}}
"""


# --------------------------------------------------------------------------- #
# ① Gemini: which frame is "ready" (all objects fully visible)?
# --------------------------------------------------------------------------- #
# {task} is the original instruction; {n} is the number of candidate frames;
# {objects} is a comma-separated best-guess object list (may be empty).
GEMINI_READY_PROMPT = """\
You are inspecting the OPENING frames of a robot manipulation episode. At the
very start the simulator drops the objects onto the table, so in the earliest
frames some objects are still FALLING from above or have not appeared yet — the
scene is NOT settled. A frame or two later every object has landed and come to
rest, and only after that does the robot arm start moving.

TASK INSTRUCTION: {task}

You are given {n} candidate frames in order (index 0 = earliest). The objects
the task cares about are roughly: {objects}

Pick the BEST "ready" frame — the initial scene to run perception on. The best
frame is the one where:
  1. the MOST objects are visible (a frame missing objects that appear in a
     later frame is NOT ready — later objects are still dropping in early on);
  2. every object has fully landed and is at rest on the table (nothing is
     mid-air / still falling / half-drawn); AND
  3. the robot arm has NOT yet started manipulating (the scene is still the
     untouched initial layout — no object has been pushed, lifted, or moved).

Prefer a LATER frame over an earlier one when the later frame shows more settled
objects. Do NOT default to frame 0 — it is usually too early (objects still
falling). Choose the earliest frame that satisfies all three conditions, i.e.
right after the last object lands but before the arm moves.

Return STRICT JSON only (no markdown fences, no prose):
{{
  "ready_index": <int>,
  "visible_objects": ["...", "..."],
  "reason": "one short sentence citing what settled / what was still falling earlier"
}}
"""


# --------------------------------------------------------------------------- #
# ② parse the instruction into nouns + relations
# --------------------------------------------------------------------------- #
# {task} is the original instruction.
PARSE_TASK_PROMPT = """\
Decompose this robot manipulation instruction into the physical objects it
mentions and the spatial relations it asserts, so a perception system can ground
each one.

INSTRUCTION: {task}

Extract:
  - "nouns": every distinct physical object named or implied as a manipuland or
    landmark (short noun phrases, lowercase, e.g. "white mug", "left plate",
    "chocolate pudding", "moka pot", "bottom drawer"). Keep the disambiguating
    modifiers (color / left-right / which drawer). List each object once.
  - "relations": each spatial relation the goal state requires, as a triple
    {{"obj": <the moved/placed object>, "relation": <kind>, "landmark": <reference object>}}.
    "relation" kind is one of: on, in, left_of, right_of, next_to, between,
    front_of, behind. Include a relation only when the instruction asserts a
    final relative placement (e.g. "on the left plate" -> on/left_of the plate;
    "to the right of the plate" -> right_of the plate; "in the basket" -> in the
    basket). Container tasks (drawer/microwave/basket) use "in"; surfaces
    (plate/stove/box) use "on".

Return STRICT JSON only (no markdown fences, no prose):
{{
  "nouns": ["...", "..."],
  "relations": [{{"obj": "...", "relation": "...", "landmark": "..."}}]
}}
"""


# --------------------------------------------------------------------------- #
# ③ Gemini: verify the perception result on the ready-frame
# --------------------------------------------------------------------------- #
# {task} is the instruction; {targets_json} lists nouns + relations + what the
# perception pass currently reports for each (points/masks). The overlay image is
# attached separately as an image_url.
GEMINI_VERIFY_PROMPT = """\
You are verifying a perception system's output on ONE frame of a robot scene.
This frame is the INITIAL scene, BEFORE the robot has manipulated anything.

TASK INSTRUCTION: {task}

The attached image is the scene with the perception system's results drawn on it:
  - Each NOUN is marked with a colored dot at the pixel Molmo pointed to, labeled
    with the noun text.
  - Each RELATION shows the moved object's point (an 'x' marker) and the
    landmark's translucent SAM mask.
{has_labeled_clause}

Here is what the system reports (JSON):
{targets_json}

For EACH noun: judge whether the dot actually lands on the correct object named
by that noun (right object, right instance — e.g. the LEFT plate, not the right
one; the WHITE mug, not the other mug).
{has_labeled_check}

For EACH relation, remember the instruction describes a GOAL state that the robot
has NOT performed yet, so the asserted direction is usually NOT satisfied in this
initial frame. Do this:
  1) ALWAYS require correct LOCALIZATION: the moved object's 'x' must land on the
     correct object, and the landmark mask must cover the correct object. If
     either points at the wrong object / wrong instance / empty table / is
     missing, the relation FAILS.
  2) Then decide for yourself whether the asserted spatial direction is ALREADY
     TRUE in this initial frame (e.g. the instruction distinguishes left/right
     instances, or the object already sits on the landmark). If it is already
     true, ALSO require the direction to hold (report direction_checked=true). If
     it is a not-yet-achieved goal placement, DO NOT fail on direction — judge
     localization only (report direction_checked=false).

Be strict about localization. Return STRICT JSON only (no markdown fences, no prose):
{{
  "nouns": [{{"noun": "...", "pass": true/false, "reason": "..."}}],
  "relations": [{{"obj": "...", "relation": "...", "landmark": "...", "direction_checked": true/false, "pass": true/false, "reason": "..."}}],
  "all_pass": true/false
}}
"""


# --------------------------------------------------------------------------- #
# ③b codex: GENERATE a task-specific perception code file (perceive_taskN.py)
# --------------------------------------------------------------------------- #
# codex writes perceive_taskN.py from scratch (or rewrites it from failures).
# Perception decisions are made by SAM3 + Molmo only: look-alikes are told apart
# by Molmo pointing at the instance BY NAME, then SAM3 segmenting at that point.
# No pixel colour / size / aspect / position thresholds. {task} instruction;
# {nouns}/{relations} the parsed targets; {utils} the helper functions;
# {code_path} the target file; {failures_clause} empty on first gen.
CODEX_GEN_CODE_PROMPT = """\
You are writing a TASK-SPECIFIC perception module for one LIBERO task. The file
you write is the ONLY perception logic this task will use — it must reliably find
every task object in the scene.

TASK INSTRUCTION: {task}
TASK NOUNS (objects to localize): {nouns}
TASK RELATIONS (obj relation landmark): {relations}

HOW OBJECTS ARE IDENTIFIED: SAM3 + Molmo decide, not hand-written pixel rules.
  - Look-alike nouns (two cans, two mugs, ...): ask Molmo to point at each one BY
    NAME ("the alphabet soup", "the tomato sauce" — Molmo reads label text and
    appearance from the phrasing), then SAM3 point-prompt segments the object
    under that point. When Molmo misses, improve the PHRASING (more specific
    name, label text, distinguishing words) — that is the knob you tune.
  - Singleton objects / landmarks (basket, plate, stove): SAM3 text mask + Molmo
    point.
  - Object PARTS (drawer handle, knob, rim): Molmo points at the part by name,
    SAM3 point-prompt segments it.

REFERENCE KNOWLEDGE (which object is which — use it to choose phrasings):

EXPERT DESCRIPTION — a narration of the expert rollout that names each object
and what it looks like. Use it to write precise Molmo/SAM phrasings:
{expert_desc}

SUCCESS CRITERION (what "done" means): a verifier looks at the overlay (your
masks + points drawn on the frame) and judges each noun and relation as
pass/fail. The code is good enough when EVERY noun AND relation passes on ALL
episodes. On evolution rounds, the failure list below tells you exactly what is
still failing; fix those and stop.

ATTACHED IMAGES: the ready-frame the perception runs on, and (if available) the
gold-standard labeled frame with each object's bbox + name. LOOK AT THEM to
choose phrasings Molmo/SAM3 will actually hit.

IMPORTABLE HELPERS from harnesspai.evolution.stages.perception.perceive (use any that help):
{utils}

PERCEPTION SKILL LIBRARY (USE these — do NOT reinvent segmentation logic):
  from harnesspai.primitives.perception.molmo_sam import (
      ground_by_molmo_sam_point, segment_at_point, ground_single)

  - ``ground_by_molmo_sam_point(frame_rgb, nouns, molmo_fn, sam_point_fn,
    molmo_phrases={{noun: [phrasings]}})`` — Molmo points at each noun by name →
    SAM3 point-prompt mask. USE THIS for look-alike nouns.
  - ``segment_at_point(frame_rgb, point, sam_point_fn)`` — SAM3 point-prompt mask
    at one pixel (e.g. a Molmo point on a part).
  - ``ground_single(frame_rgb, name, molmo_phrases, sam_phrases, sam_text_fn,
    molmo_fn, located_min_score=...)`` — SAM3 text mask + Molmo point for a
    singleton / landmark.

  NO BUILT-IN THRESHOLDS: the skills hard-code no score cutoff. Any cutoff you
  need (e.g. ``located_min_score`` — the SAM score at which a mask counts as the
  object being there) is YOURS to choose: look at the ``sam_score`` values the
  overlays / ep summaries report, pick a value, and revise it in later rounds if
  the verifier shows it is wrong. Put each chosen value in one named constant at
  the top of the file with a one-line comment saying what you based it on.

ONE FILE, THREE VARIANTS: this single perceive_taskN.py must handle all three
LIBERO-PRO variants of this task — base, swap (positions perturbed), and task
(swapped object). It does NOT branch on variant; it reads which nouns the passed
`prompts` dict asks for and localizes THOSE (`prompts["nouns"]` keys +
`prompts["relations"]`). Pointing by name works across all three because it does
not depend on where an object is. The three variants' instructions + nouns:
{variant_targets}

The file MUST expose exactly this signature:
    def perceive(frame_rgb, sam_text_fn, molmo_fn, identify_fn, prompts, sam_point_fn=None) -> dict
where:
  - frame_rgb: HxWx3 uint8 RGB numpy array (the ready-frame)
  - sam_text_fn(rgb, text_prompt) -> list[{{"mask": np.ndarray(bool), "box",
    "score": float, "label": str}}]  (SAM3 text-prompted segmentation)
  - sam_point_fn(rgb, (x,y)) -> list[{{"mask", "score"}}]  (SAM3 point-prompt)
  - molmo_fn(pil_image, [object_strings]) -> {{obj: (x,y)}}  (point detection)
  - identify_fn: Gemini crop identification — BANNED at runtime; do NOT call it.
    Kept in the signature only for compatibility.
  - prompts: the task's prompts.json dict (has "nouns"/"relations"/"persistent";
    use it for phrasings / landmark sam_text)

Return dict shape (masks are kept for overlay rendering):
    {{
      "nouns": [{{"noun": str, "point": [x,y], "point_in_mask": bool,
                  "found": bool, "grounding": str, "mask": np.ndarray}}],
      "relations": [{{"obj","relation","landmark","obj_point","obj_located",
                      "landmark_mask": np.ndarray, "landmark_located": bool}}]
    }}

Hard constraints (these are NOT negotiable):
  - The file must be valid Python that imports cleanly (it is loaded
    dynamically). No code runs on import.
  - Exactly one `perceive` entry point with the signature above.
  - Identification is done ONLY by SAM3 + Molmo. Do NOT decide which object is
    which (or filter SAM masks) by hand-written pixel features: no mean-RGB /
    colour-channel thresholds, no mask area / size / bbox aspect / fill-fraction
    cutoffs, no image-position (left/right/y) rules, no hard-coded bbox regions.
    If two objects get confused, fix the Molmo/SAM PHRASING, not a threshold.
  - NEVER call ``identify_fn`` or any VLM (Gemini) at runtime.
  - MUST call the skill library functions above for ALL grounding.
  - For relations: report obj_located + landmark_located (direction is
    diagnostic only, judged elsewhere).
  - Pure functions + the one entry point. No global mutable state.
  - The labeled image tells you which object is which (to pick phrasings); it is
    NOT a position ground truth — positions differ under swap/task.

SCOPE (stay focused — do NOT over-investigate):
  - You may read: the code_path file (if it exists) and the failure list below.
  - The skills are in ``harnesspai/primitives/perception/molmo_sam.py`` — look
    there directly if you need to check signatures. There is NO
    ``lookup_noun_appearance`` — do not search for, import, or call it.
  - Do NOT run broad searches (rg/find/grep) across the repo. Do NOT browse
    asset XML, BDDL, other task dirs, evolution_runs, or transcripts.
  - Do NOT run the perception pipeline or SAM3/Molmo yourself. Write the file,
    do a `python -m py_compile` syntax check, and STOP. The harness validates
    and runs it.

{failures_clause}

Write the COMPLETE file to {code_path}. Then state in 2-3 lines which phrasings
you chose for each noun and why they should hit the right object across episodes.
"""
# codex runs with workspace-write in the repo; {prompts_path} is the ONLY file it
# may edit. {task}/{failures}/{current} give it the context.
CODEX_EVOLVE_PROMPT = """\
You are tuning the vision-model query phrasings for ONE LIBERO task's perception.

TASK INSTRUCTION: {task}

The perception system points Molmo at each NOUN (using the "nouns" query
phrasings) and segments each RELATION landmark with SAM text prompts (using the
"relations" phrasings). A verifier (Gemini) just judged the current phrasings and
some items FAILED.

The verifier only checks LOCALIZATION: whether each point/mask lands on the
CORRECT object (it decides on its own whether a relation's spatial direction is
even applicable in this pre-manipulation frame). So your job is purely to make
the point/mask hit the right object — not to satisfy any target placement.

FAILED ITEMS (with the verifier's reason for each):
{failures}

PER-PHRASING HIT RATES so far (which candidate actually produced a valid
point/mask, across episodes — use this to keep the winners and drop the losers):
{hit_stats}

CURRENT prompts.json contents:
{current}

Your job: EDIT ONLY the file at
  {prompts_path}
to improve the query phrasings so the failed items will pass. Do not edit any
other file. Do not run anything.

Rules for prompts.json:
  - "nouns" maps each noun -> a list of candidate phrasings tried in order until
    one produces a point on the right object. Add / reorder / rephrase candidates
    for the failed nouns. Molmo is color- and instance-sensitive: for
    silver/metal or ambiguous objects, add fallbacks (e.g. "the bowls", "the
    metal pot", or a positional phrasing like "the mug on the left"). Keep the
    dict key equal to the noun text.
  - "relations" maps each "<obj> <relation> <landmark>" key -> an object with
    "target_query" (phrasings to point at the moved object), "landmark_query"
    (phrasings to point at the landmark), and "sam_text" (SAM text prompts to
    segment the landmark mask). Improve whichever failed.
  - "persistent": a list of object names (matching noun / landmark text) that are
    STATIC landmarks — they stay put through the task and remain in place even if
    briefly occluded (e.g. plate, stove, cabinet, table, drawer, basket). The
    perception pass caches their location on first sight and reuses it when they
    are occluded in a later frame. Add such landmarks here; do NOT add objects the
    robot moves. Prefer the Gemini inventory's likely_static hint.
  - HARD LIMIT: every phrasing list (each noun, and each relation's target_query /
    landmark_query / sam_text) keeps AT MOST 5 candidates, ordered best-first by
    hit rate. Prune low-hit / error-prone phrasings — aim for a short list that is
    almost never wrong, not an exhaustive one.
  - "notes": append one short lesson you learned (kept across rounds).
  - Keep it STRICT JSON. Do not remove items that already pass.

After editing, state in 2-3 lines what you changed and why.
"""


# --------------------------------------------------------------------------- #
# ⑤ codex: BATCH-VERIFY by looking at overlays, THEN evolve the code (one call)
# --------------------------------------------------------------------------- #
# Replaces per-ep Gemini verify. codex receives all episode overlays (+ the
# labeled gold-standard image) + a per-ep summary of what the perception found,
# and must BOTH judge each ep pass/fail AND rewrite the code to fix failures.
# {n_eps} overlay images are attached (in order); {ep_summaries} is the JSON
# list of per-ep {variant,ep,task,nouns,overlay}; {expert_desc}/
# {variant_targets} as reference; {code_path} the file to rewrite.
CODEX_VERIFY_EVOLVE_PROMPT = """\
You are the VERIFIER + the CODE AUTHOR for one LIBERO task's perception.

You are given {n_eps} overlay images (one per episode, in order) showing what the
perception code found — each noun's point + mask drawn on the ready-frame. You
are ALSO given the gold-standard labeled image (each object's bbox + name) as the
LAST image. CROSS-CHECK each overlay against the labeled image.

For EACH episode, judge whether every noun's point lands on the CORRECT object
(matching the labeled image), and whether each relation's landmark mask covers the
correct object. A point on a wrong look-alike (even if plausible) is a FAIL.

Per-episode summaries (what the code found):
{ep_summaries}

Reference knowledge (object identity / appearance):
EXPERT DESCRIPTION: {expert_desc}
VARIANT TARGETS: {variant_targets}

First, output a VERDICT block (STRICT JSON), then REWRITE the code.

VERDICT — return this JSON FIRST (it is the convergence signal):
{{
  "verdicts": [
    {{"variant": "base|swap|task", "ep": <int>, "all_pass": true/false,
      "failures": [{{"noun_or_relation": "...", "reason": "..."}}],
      "reason": "one sentence"}}
  ]
}}

Then REWRITE the perception code at {code_path} to fix the failing episodes.
Rules (same as before): MUST call the skill library (ground_by_molmo_sam_point /
ground_single / segment_at_point). Identification is done ONLY by SAM3 + Molmo:
no colour / size / aspect / position thresholds, no VLM at runtime. When a point
lands on the wrong object, fix the Molmo/SAM PHRASING (more specific name, label
text). Look at the overlays to see WHERE the code pointed wrong. The labeled image
tells you which object is which.

SCOPE (stay focused — do NOT over-investigate):
  - You may read: the code_path file, and the ep_summaries + images above.
  - Perception helpers are in ``harnesspai/primitives/perception/`` and converged
    per-task strategies in ``harnesspai/memory/skill/data/perception/`` — look
    there directly (one file: molmo_sam.py) if you need to check signatures.
    The available skills are ``ground_by_molmo_sam_point``, ``ground_single``,
    ``segment_at_point``. There is NO
    ``lookup_noun_appearance`` — do not search for, import, or call it.
  - Do NOT run broad searches (rg/find/grep) across the repo. Do NOT browse
    other task directories, asset files, BDDL, evolution_runs, or transcripts.
  - Read the code, patch what's wrong, py_compile, then STOP.

Current code on disk at {code_path} — read it, patch what's wrong, then STOP.
"""


# --------------------------------------------------------------------------- #
# ⑥ codex: summarize a converged task-specific perceive_taskN.py into a skill
# --------------------------------------------------------------------------- #
# After a task converges, codex reads the final perceive_taskN.py + expert desc
# + variant targets, and writes a GENERALIZED skill module into the skill library
# that captures the reusable strategy (so future tasks can import it instead of
# re-evolving). {task} the converged task instruction; {nouns}/{relations}; the
# final code is at {code_path}; {expert_desc}/{variant_targets} as context; the
# skill goes to {skill_path}.
CODEX_SUMMARIZE_SKILL_PROMPT = """\
A perception task has CONVERGED — the code at {code_path} now reliably grounds
every task object across base/swap/task variants. Your job: generalize its
strategy into a REUSABLE skill module at {skill_path}.

TASK: {task}
NOUNS: {nouns}
RELATIONS: {relations}
VARIANTS: {variant_targets}
EXPERT: {expert_desc}

Read the converged code at {code_path}. Extract the REUSABLE perception strategy
(the Molmo/SAM phrasing patterns, the landmark grounding) and write it as a
generalized skill function in {skill_path}. The skill should:
  - Be task-AGNOSTIC (parameterized by nouns/phrasings, not hardcoded to this
    task's objects).
  - Expose a clear function signature (e.g. ``def ground_<strategy>(frame, nouns,
    phrasings, ...) -> dict``) that other tasks could call.
  - Reuse the skill library primitives (ground_by_molmo_sam_point,
    segment_at_point, ground_single from molmo_sam.py). Identification stays
    SAM3 + Molmo only — no colour / size / position thresholds.
  - Include a docstring explaining when to use this strategy (what kind of
    look-alike objects it handles).

Do NOT copy task-specific constants verbatim — generalize them into parameters.
Write the file, py_compile it, then STOP.
"""
