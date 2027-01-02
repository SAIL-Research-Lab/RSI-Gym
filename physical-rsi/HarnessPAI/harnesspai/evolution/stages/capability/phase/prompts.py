"""Prompts + schemas for the VLA capability phase evaluation.

Two layers:

* :data:`PHASE_TRACE_PROMPT` — handed to **Gemini** (the video watcher). Given a
  rollout video and the task's graph phase list, Gemini returns a strict-JSON
  trace: which action node the robot reached / completed / failed at, plus a
  per-phase status + one-line evidence. This is the "Gemini 看视频分析" primitive.

* :data:`TOOL_GUIDE` / :data:`ORCH_PROMPT` / :data:`VERDICT_SCHEMA` — handed to
  **codex** (the orchestrator). Codex calls the ``phase-trace`` bash tool on a
  sample of success + failure videos, then writes ``phase_verdict.json`` mapping
  each graph action node to ``good`` / ``needs_code`` / ``mixed`` with the
  aggregated fail-point / completion rates + evidence.
"""

from __future__ import annotations


# --------------------------------------------------------------------------- #
# Gemini: video -> per-phase trace (anchored on the graph's action nodes)
# --------------------------------------------------------------------------- #
PHASE_TRACE_PROMPT = """\
You are a robot-manipulation video analyst. You are given ONE rollout video of a \
VLA (vision-language-action) policy executing a kitchen task, plus the task's \
canonical action graph — an ORDERED list of manipulation phases the robot is \
supposed to perform one after another.

TASK INSTRUCTION: {task}

ORDERED GRAPH PHASES (action nodes, in execution order):
{phase_list}

GROUND-TRUTH OUTCOME (from the simulator, do not dispute): {outcome}
  - "success" = the robot completed the whole task (reached the terminal state).
  - "failure" = the robot did NOT complete the task.

Your job: watch the video and trace the robot's execution onto the graph \
phases. For EACH phase decide a status:
  - "done"        : the robot clearly performed and completed this phase.
  - "partial"     : the robot attempted this phase but did not cleanly finish \
                    it (e.g. wobbled, re-grasped, recovered on a later attempt).
  - "failed"      : the robot attempted this phase and FAILED it, and this is \
                    where things went wrong (only one phase should be "failed" \
                    per failure video — the root-cause failure point).
  - "not_reached" : the robot never got this far (a later phase blocked progress).

Rules:
- Phases are ORDERED. A "not_reached" phase implies every phase after it is \
  also "not_reached". A "failed" phase is the blocking point; phases after it \
  are "not_reached".
- For a "success" video, every phase MUST be "done" or "partial" (no "failed"); \
  set "failed_at" to "none".
- For a "failure" video, identify the SINGLE root-cause phase where the robot \
  got stuck / did the wrong thing / failed to recover, mark it "failed", and \
  set "failed_at" to that phase's node id. If you cannot isolate one, pick the \
  last phase the robot clearly reached and mark it "failed".
- Evidence MUST reference what you actually saw in the video (the robot's \
  motion / object contact / final pose), not the phase name alone. One short \
  sentence per phase.

Return ONLY a strict JSON object (no prose, no markdown fences) of this shape:
{{
  "task": "<task instruction>",
  "outcome": "success" | "failure",
  "reached_node": "<id of the last phase the robot reached, e.g. a2; 's0' if none>",
  "failed_at": "<id of the failed phase, or 'none'>",
  "phase_status": [
    {{"node": "a0", "label": "approach_faucet_handle", "status": "done", "evidence": "..."}},
    {{"node": "a1", "label": "turn_on_faucet_handle", "status": "partial", "evidence": "..."}},
    {{"node": "a2", "label": "release_faucet_handle", "status": "not_reached", "evidence": "..."}}
  ],
  "summary": "<one sentence: what the robot did and where it broke>"
}}
Every phase in the ORDERED GRAPH PHASES list above MUST appear exactly once in \
"phase_status", in order.
"""


# --------------------------------------------------------------------------- #
# codex orchestrator: tool guide + prompt + verdict schema
# --------------------------------------------------------------------------- #
TOOL_GUIDE = """\
You have ONE bash-callable analysis tool. It prints STRICT JSON to stdout and \
exits 0 on success (non-zero + a JSON error on stderr on failure). Invoke it \
from your shell. The exact command prefix is:

  {python} -m harnesspai.evolution.stages.capability.phase.tools phase-trace --video <mp4> --graph <graph.json> --outcome <success|failure>

  - Watches the rollout video with Gemini, traced onto the task's graph phases.
  - Output: {{"task":..., "outcome":..., "reached_node":"a2", "failed_at":"a2|none",
    "phase_status":[{{"node":"a0","label":"...","status":"done|partial|failed|not_reached","evidence":"..."}},...],
    "summary":"..."}}

Notes:
  - All paths must be ABSOLUTE.
  - The tool calls Gemini on the VLM gateway (API_KEY is already in env). Each \
    call takes ~20-60s. If one video errors, move on to the next and note it.
  - "status" is one of done / partial / failed / not_reached.
"""


VERDICT_SCHEMA = """\
{{
  "task_id": <int>,
  "task_name": "<e.g. RinseSinkBasin>",
  "group": "composite_seen",
  "best_env": <int>,
  "best_env_rate": <float, 0-1>,
  "n_sampled": {{"success": <int>, "failure": <int>}},
  "traces": [
    {{"video": "<basename>", "outcome": "success|failure", "reached_node": "a2",
      "failed_at": "a2|none", "summary": "..."}}
  ],
  "phase_verdicts": [
    {{"node": "a0", "label": "approach_faucet_handle",
      "verdict": "good" | "needs_code" | "mixed",
      "needs_code": <bool>,
      "n_done": <int>, "n_partial": <int>, "n_failed": <int>, "n_not_reached": <int>,
      "n_total": <int>,
      "completion_rate": <float 0-1, done/total>,
      "fail_point_rate": <float 0-1, episodes failed_at THIS node / total failure eps>,
      "evidence": "<one short sentence synthesizing the trace evidence>"}}
  ],
  "needs_code_phases": ["a2", "a3"],
  "good_phases": ["a0", "a1"]
}}
"""


ORCH_PROMPT = """\
You are an autonomous VLA-capability evaluation orchestrator. You are given a \
RoboCasa composite task's action graph and a set of rollout videos from that \
task's BEST environment (highest-success scene_slot). Some videos are successes, \
some are failures. Your job: use the phase-trace tool to trace each video onto \
the graph, then AGGREGATE across videos into a per-phase verdict — which phases \
the VLA handles well (no code needed) and which it does poorly (needs code to \
take over).

TASK: {task}  (task_id={task_id}, name={task_name})
BEST ENV: env{best_env:02d}  (success rate {best_env_rate:.0%})
GRAPH FILE (the canonical phases, in order): {graph_path}

SUCCESS VIDEOS (trace these with --outcome success):
{success_videos}

FAILURE VIDEOS (trace these with --outcome failure):
{failure_videos}

=== ANALYSIS TOOL (bash) ===
{tool_guide}

=== YOUR WORKFLOW ===
1. Call `phase-trace` on EVERY video listed above (success + failure), passing \
   the correct --outcome. Collect each JSON result. If a call errors, retry \
   once; if it still errors, drop it and note the drop in "traces".
2. For EACH graph action node, tally across all traced videos: n_done, \
   n_partial, n_failed, n_not_reached (n_total = videos traced). Also count \
   n_fail_point = videos whose "failed_at" == this node.
3. Compute completion_rate = n_done / n_total and fail_point_rate = \
   n_fail_point / (number of FAILURE videos traced, 0 if none).
4. Assign each phase a verdict:
     - "needs_code" (VLA poor, code should take over): fail_point_rate >= 0.5 \
       (the dominant blocker — VLA reaches it and fails) OR (the phase was \
       "failed" in at least one video AND completion_rate < 0.3).
     - "good" (VLA handles it, no code needed): fail_point_rate == 0 AND \
       completion_rate >= 0.7.
     - "mixed": otherwise. IMPORTANT: a phase that is purely "not_reached" in \
       most videos (blocked by an upstream failure — the VLA never even got to \
       attempt it) is "mixed"/indeterminate, NOT "needs_code". Only count a \
       phase as needs_code if the VLA actually reached and failed it.
   Set needs_code = (verdict == "needs_code").
5. Synthesize one short evidence sentence per phase from the trace summaries \
   (what the robot did / where it broke), NOT just the label.
6. Build needs_code_phases / good_phases lists from the verdicts.

=== HARD RULES ===
- Every trace MUST come from a `phase-trace` tool call. NEVER fabricate a \
  reached_node / failed_at / status. If you have zero successful traces, still \
  write the file with empty traces and all-unknown verdicts (verdict "mixed", \
  needs_code false) and note the failure.
- The phase list comes from the GRAPH FILE; read it (it is also summarized in \
  the tool output). Do not invent phases.
- For a task where ALL sampled videos are failures (0% success env), the \
  failure-point analysis still works: the dominant failed_at phase is \
  needs_code, phases before it that are consistently "done" are good.

=== OUTPUT ===
Write `phase_verdict.json` in the current working directory, in this schema \
(human-readable, 2-space indent):
{schema}

Begin now. Call the tool on every video, then write `phase_verdict.json`.
"""
