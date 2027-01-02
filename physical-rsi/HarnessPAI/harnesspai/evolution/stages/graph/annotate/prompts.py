"""Codex orchestration prompt, tool guide, and output schema for video annotation.

``TOOL_GUIDE`` lists every bash-callable annotation primitive with its exact
command line (the harness substitutes ``{python}`` with the absolute interpreter
that has capx installed, so codex's bash always resolves it correctly).

``ORCH_PROMPT`` is the single prompt handed to codex alongside the keyframe
images (``-i``) and the task prompt. It tells codex it is the agentic
orchestrator: watch the keyframes + read the task, call the tools to ground
nouns and spatial relations, and write ``annotation.json`` in the canonical
schema defined here.
"""

from __future__ import annotations


# --------------------------------------------------------------------------- #
# tool guide — exact bash invocations codex should use
# --------------------------------------------------------------------------- #
TOOL_GUIDE = """\
You have a set of bash-callable annotation tools. Each prints STRICT JSON to \
stdout and exits 0 on success (non-zero + a JSON error on stderr on failure). \
Use them via your shell. The exact command prefix is:

  {python} -m harnesspai.evolution.stages.graph.annotate.tools <subcommand> [options]

Available subcommands:

1. parse-task --task "<instruction>"
   Gemini decomposes the instruction text into grounding targets.
   Output: {{"nouns": ["bowl","cabinet"], "relations": [{{"obj":"bowl","relation":"on","landmark":"cabinet"}}]}}

2. gemini-watch --video <mp4_path>
   Gemini watches the FULL success video and returns a manipulation phase list + summary.
   Output: {{"phases": [{{"phase":"approach","object":"bowl","target":"","evidence":"..."}}], "summary":"..."}}

3. extract-frames --video <mp4_path> --out-dir <dir> --n <int>
   Uniformly sample N keyframes from the video, save as PNGs.
   Output: {{"frames": ["<path>", ...], "n": int, "total_frames": int}}

4. pick-ready --video <mp4_path> --out <png_path> --task "<instruction>" [--objects "a,b"] [--n 10]
   Gemini picks the first frame where every task object is fully visible; saves it.
   Output: {{"ready_index": int, "reason": "...", "visible_objects": [...], "ready_frame": "<path>"}}

5. segment --frame <png_path> --text "<object phrase>" --out-dir <dir> [--top-k 5]
   SAM3 segments all instances of the phrase; returns the top-K by score. Masks
   are saved as PNGs (paths returned). Use this to get a mask + bounding box.
   Output: {{"text":"the bowl","n_instances":int,"instances":[{{"mask_path":"...","box":[x1,y1,x2,y2],"score":0.9,"label":"..."}}]}}

6. point-at --frame <png_path> --objects "the bowl,the cabinet"
   Molmo returns a single point for each object phrase.
   Output: {{"objects":["the bowl","the cabinet"],"points":{{"the bowl":[x,y],"the cabinet":[x,y]}},"frame_size":[W,H]}}

7. verify --overlay <png_path> --task "<instruction>" --result <annotation_json_path>
   (Optional) Gemini judges whether the noun points / relation landmarks in the
   overlay are correct. Pass your annotation.json as --result.
   Output: {{"nouns":[{{"noun":"bowl","pass":true,"reason":"..."}}],"relations":[...],"all_pass":bool}}

Notes:
  - All image/video paths must be ABSOLUTE. The working directory is the task
    work dir; you may write files (frames, masks, annotation.json) under it.
  - Masks are returned as file paths (PNG). To draw an overlay later you only
    need the mask_path + box + point, not the raw pixels.
  - Point coordinates are in PIXELS (origin top-left, x right, y down), matching
    the frame size returned by point-at / segment boxes.
"""


# --------------------------------------------------------------------------- #
# output schema — the annotation.json codex must write
# --------------------------------------------------------------------------- #
SCHEMA = """\
{{
  "task": "<the original instruction>",
  "task_id": <int>,
  "suite": "libero_goal",
  "source": "codex_annotated_video",
  "gemini_summary": "<one-sentence summary of what the robot did, from gemini-watch>",
  "phases": [<the phases array from gemini-watch>],
  "action_graph": {{
    "start": "s0",
    "nodes": [
      {{"id":"s0","type":"state","label":"start"}},
      {{"id":"p0","type":"action","label":"perceive"}},
      {{"id":"a0","type":"action","label":"approach_<obj>"}},
      {{"id":"s1","type":"state","label":"at_<obj>"}},
      "...": "..."
    ],
    "edges": [["s0","p0"],["p0","a0"],["a0","s1"]]
  }},
  "nouns": [
    {{
      "name": "bowl",
      "point": [x, y],
      "box": [x1, y1, x2, y2],
      "mask_path": "<abs path to the SAM3 mask PNG, or null>",
      "score": 0.9,
      "source": "sam3+molmo"
    }}
  ],
  "spatial_relations": [
    {{
      "obj": "bowl",
      "relation": "on",
      "landmark": "cabinet",
      "obj_point": [x, y],
      "landmark_box": [x1, y1, x2, y2],
      "geometry_holds": true,
      "note": "<one short sentence>"
    }}
  ],
  "verdict": {{ "all_pass": true }}
}}
"""


# --------------------------------------------------------------------------- #
# the orchestration prompt handed to codex
# --------------------------------------------------------------------------- #
ORCH_PROMPT = """\
You are an autonomous robot-video annotation orchestrator. You are given a \
SUCCESSFUL robot rollout video of a LIBERO manipulation task, its task \
instruction, and a few sampled keyframe images (attached). Your job is to \
produce a richly annotated graph JSON that captures BOTH the action chain AND \
the important nouns + spatial relations, by calling the provided bash tools.

TASK INSTRUCTION: {task}
TASK ID: {task_id}
SUCCESS VIDEO (full mp4, for gemini-watch): {video_path}

The attached keyframe images are sampled from the success video. Read them to \
understand the scene, the manipuland object(s), and the target landmark(s).

=== ANNOTATION TOOLS (bash) ===
{tool_guide}

=== YOUR WORKFLOW (you decide the exact order; this is a sound default) ===
1. Call `parse-task` on the instruction to get the candidate nouns + spatial \
   relations. Also call `gemini-watch` on the full video to get the manipulation \
   phases + a one-line summary.
2. Call `pick-ready` to choose the frame where every task object is visible; \
   use that ready frame for all grounding. (If pick-ready is unreliable, fall \
   back to one of the attached keyframes and note which frame you used.)
3. For EACH important noun from parse-task (and any extra noun the phases/video \
   reveal as a manipulation target or landmark), call `segment` (SAM3) AND \
   `point-at` (Molmo) on the ready frame. Pick the SAM3 mask whose box best \
   contains the Molmo point (or the highest-score one if Molmo fails). Record \
   {{"name","point","box","mask_path","score","source"}}.
4. For EACH spatial relation, record {{"obj","relation","landmark","obj_point", \
   "landmark_box","geometry_holds","note"}}. obj_point = the obj's point; \
   landmark_box = the landmark's SAM3 box. Judge geometry_holds from pixel \
   positions (x right, y down): on/in = obj point inside landmark box; \
   left_of = obj x < landmark center x; right_of = obj x > center; \
   front_of = obj y > center; next_to = close by. If the relation describes the \
   GOAL state (not yet achieved in the ready frame), still record the \
   localization and set geometry_holds=false with a note.
5. Build the action_graph from the gemini-watch phases: a single linear chain \
   s0(start) -> p0(perceive) -> a0 -> s1 -> a1 -> ... -> sN(terminal). One \
   manipulation phase = one action node. Labels are lower_snake_case verb+object \
   (approach_bowl, grasp_bowl, lift_bowl, transport_bowl, place_bowl, \
   release_bowl, open_middle_drawer, turn_on_stove, ...). Use the REAL object \
   name from the task instruction, NOT the video model's guess.
6. (Optional) render is done by the harness after you finish — you do NOT need \
   to draw the overlay. You MAY call `verify` with your annotation.json if you \
   want a self-check, and include the verdict.

=== HARD RULES ===
- Use the REAL nouns from the task instruction (the video model may call a bowl \
  a "block" or a "silver object"). Cross-check parse-task + the keyframes.
- Every point/box/mask_path MUST come from a tool call. NEVER fabricate \
  coordinates or invent a mask_path. If a noun can't be grounded, set its \
  point/box/mask_path to null and score 0.0 with source "not_found".
- The action_graph must have EXACTLY ONE perceive node (p0) right after s0, then \
  state<->action alternation, ending in one terminal state. No perceive nodes \
  elsewhere.
- Important nouns = the manipuland(s) AND the landmark(s) the goal asserts a \
  spatial relation against (e.g. for "put the bowl on top of the cabinet": \
  nouns = [bowl, cabinet]; relation = bowl on cabinet).
- Output ONLY by writing the file `annotation.json` in the current working \
  directory, in the schema below. Do not print the JSON as your final message \
  (the harness reads the file). You may print progress notes.

=== OUTPUT SCHEMA (annotation.json) ===
{schema}

Begin now. Write `annotation.json` when done.
"""
