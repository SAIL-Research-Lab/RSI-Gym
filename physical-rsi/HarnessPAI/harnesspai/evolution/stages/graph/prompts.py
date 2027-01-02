"""Prompts for the two-stage VLM graph builder.

  * ``GEMINI_WATCH_PROMPT`` — sent to Gemini (configs/models.yaml ``vlm``) along with
    the expert video (``video_url``). Asks for a JSON list of manipulation
    phases. Gemini is the only model on the VLM gateway that takes mp4 input,
    so it owns the "watch the trajectory" step.

  * ``BUILD_PROMPT`` — sent to Codex along with Gemini's phase
    list + the task language. Codex also reads sampled keyframe PNGs via the
    ``Read`` tool. It owns the "design the graph" step and returns the final
    graph JSON.

Keep the graph schema description here in sync with
``evolution/stages/graph/builder.py`` (the validator) and the existing
``graph_library`` JSONs.
"""

from __future__ import annotations

# --------------------------------------------------------------------------- #
# ① Gemini: video -> structured phases
# --------------------------------------------------------------------------- #
GEMINI_WATCH_PROMPT = """\
You are watching an expert robot manipulation demonstration video. Your job is
to decompose what the robot does into an ordered list of manipulation PHASES,
so a downstream agent can turn it into an action-state graph.

Watch the full video carefully. Identify every distinct manipulation phase the
robot performs, in chronological order. For each phase determine:

  - "phase": one of {approach, grasp, lift, transport, place, release, open,
            close, turn_on, turn_off, push, pull, pour, stir, insert, other}
  - "object": the object the robot acts ON in this phase (short noun phrase,
            e.g. "alphabet soup", "black bowl", "bottom drawer"). "" if none.
  - "target": the destination / thing interacted toward (e.g. "basket",
            "cabinet", "stove", "plate"). "" if none.
  - "evidence": one short sentence citing what you see in the video
            (gripper closing, object lifting, object arriving at target, …).

Rules:
  - One phase per manipulator contact event. A pick-place is typically
    approach -> grasp -> lift -> transport -> place.
  - Long-horizon tasks (multiple objects, or pick-place + close) must list
    EVERY sub-sequence — do not collapse.
  - If the robot opens/closes/turns-on something without a pick-place, emit
    that single phase (open / close / turn_on).
  - Be objective: only report what you actually see. No assumptions.

Return STRICT JSON only (no markdown fences, no prose) of this shape:
{
  "phases": [
    {"phase": "approach", "object": "...", "target": "", "evidence": "..."},
    {"phase": "grasp",    "object": "...", "target": "", "evidence": "..."},
    ...
  ],
  "summary": "one-sentence summary of the whole task"
}
"""


# --------------------------------------------------------------------------- #
# ② Codex: phases (+ keyframes) -> graph JSON
# --------------------------------------------------------------------------- #
# {keyframes_block} is either "" or a paragraph telling Codex which PNGs to
# Read. {phases_json} is Gemini's JSON. {task} is the task language.
# The perception-node rule is documented fully in the build-action-graph skill
# (the build-action-graph rule); the prompt embeds the rule too
# so it is enforced even if the skill is not loaded.
BUILD_PROMPT = """\
You are designing a robot action-orchestration graph from an expert demonstration.
Follow the `build-action-graph` skill's methodology. Its key rule is repeated
below for emphasis.

TASK: {task}

You are given:
  (a) A structured phase list (JSON) produced by a video-understanding model
      that watched the expert video:
{phases_json}

{keyframes_block}

Your job: emit ONE graph as STRICT JSON (no markdown fences, no prose) in this
exact schema:

{{
  "start": "s0",
  "nodes": [
    {{"id": "s0", "type": "state",  "label": "start"}},
    {{"id": "p0", "type": "action", "label": "perceive"}},
    {{"id": "a0", "type": "action", "label": "approach_<object>"}},
    {{"id": "s1", "type": "state",  "label": "at_<object>"}},
    {{"id": "a1", "type": "action", "label": "grasp_<object>"}},
    {{"id": "s2", "type": "state",  "label": "grasped_<object>"}},
    {{"...": "..."}},
    {{"id": "sN", "type": "state",  "label": "<final_state>", "terminal": true}}
  ],
  "edges": [["s0","p0"], ["p0","a0"], ["a0","s1"], ["s1","a1"], ["a1","s2"], "..."]
}}

HARD RULE — perception node:
  There is EXACTLY ONE perceive node, placed right after the start state. It
  represents the agent observing/grounding the scene once before acting. After
  it the chain is plain state -> manipulate -> state alternation:
      s0(start) -> p0(perceive) -> a0(approach) -> s1(at_obj)
                              -> a1(grasp)    -> s2(grasped)
                              -> a2(lift)     -> s3(lifted)
                              -> a3(transport)-> s4(at_target)
                              -> a4(place)    -> s5(obj_placed, terminal)
  Do NOT put a perceive node between later states — only one, at the head.

Schema rules — follow EXACTLY:
  - ids: states s0..sN, the single perceive node p0, manipulation actions
    a0..a{{N-1}}, assigned in chain order. N = number of manipulation actions.
    The graph has 2N+2 nodes total (1 perceive + N manipulate + N+1 states).
  - "type" is exactly "state" or "action" (lowercase). the perceive node is
    type "action" with label "perceive".
  - First node: state "s0", label "start". Second node: action "p0", label
    "perceive". Last node: a state, "terminal": true. Exactly ONE terminal
    state and exactly ONE perceive node.
  - edges form a single linear chain s0->p0->a0->s1->a1->s2->...->terminal.
  - One phase = one manipulation action node. Do not collapse phases.
  - The video model OFTEN stops early (e.g. emits approach+grasp but misses the
    place/close/open that follows). The TASK sentence is AUTHORITATIVE for the
    task's goal. If the phase list clearly ends before that goal is reached
    (task says close/open/place/turn_on but phases stop at grasp/approach),
    INFER the missing tail phases from the TASK sentence and append them.
  - When the video model's object/target name conflicts with the TASK sentence,
    trust the TASK sentence (the video model may mis-name objects).
  - Long-horizon tasks chain every sub-sequence in order.
  - Manipulation action labels: lower_snake_case verb + object — approach_<obj>,
    grasp_<obj>, lift_<obj>, transport_<obj>, place_<obj>, release_<obj>,
    open_<obj>, close_<obj>, turn_on_<obj>, push_<obj>, pull_<obj>, pour_<obj>.
  - State labels describe the resulting world: at_<obj>, grasped_<obj>,
    lifted_<obj>, at_<target>, <obj>_placed, <obj>_opened, <obj>_closed,
    <obj>_on_<target>, etc.
  - Use the REAL object name from the task sentence, not the video model's
    guess (it may call alphabet soup "blue block"). Read the keyframes to confirm.

Do NOT include any field other than start/nodes/edges. Do NOT include numeric
thresholds, gates, or eef_body.

Return ONLY the JSON object.
"""

KEYFRAMES_BLOCK = """\
  (b) Sampled keyframe images from the expert video. Read each one with your
      Read tool to see what the scene / object / target look like before you
      finalize labels:
{paths}
"""
