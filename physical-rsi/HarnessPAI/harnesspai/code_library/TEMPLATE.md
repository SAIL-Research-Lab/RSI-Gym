# Code-library structure template (shared across benchmarks; injected into the code-evolution prompt)

> **This file is authoritative.** When it conflicts with any other framework document (e.g. the old
> `TASK_PLAN_FRAMEWORK.md`), **this file wins** — it describes the **code structure that is actually
> checked in and runs end to end** (`code_library/libero/spatial/task1/` is a 10/10 example of it on LIBERO-Spatial).

A task's code library is a python package: **fixed skeleton files** (every task has them, unchanged
across benchmarks) + **phase files derived from the graph** (their number/names/signatures change with the graph).
These are the files you (Claude ①) edit; the harness has already fed this task's graph-derived manifest + skill cards
into this round's prompt — **write exactly what it lists**.

On disk, task1's central file is historically named `placer.py` / `GraspPlacer`; **new code is uniformly named
`planning.py` / `Planner`** (more general, not tied to place semantics). The skeleton below uses `planning.py`/`Planner`;
when task1 example code is quoted, its historical name is noted.

---

## §0 Core principles (read these first)

1. **The graph is read once "at code-writing time" and then hard-coded into the code; runtime code never reads the graph again.**
   The harness puts the graph-derived action sequence (approach→grasp→lift→transport→place …) into the prompt.
   You **hard-code** this sequence into the single-pass state machine of `Planner.run()` — `run()` **must not contain**
   `load_graph` / `_action_nodes()` / runtime dynamic dispatch by label. A different task/graph = re-run
   evolution to generate a new piece of hard-coded code, **not** having the same code interpret the graph at runtime.
   **Under the `--only-needs-code-phases` paradigm** (the harness passed a VLA scope verdict), run() is hard-coded as an
   **alternating sequence of WAM autonomous segments + needs_code mixins**: consecutive good/mixed phases are merged into one
   `run_policy_phase(TASK_INSTRUCTION, stop_fn=handover)` segment, and only needs_code phases are
   standalone code mixins (see §4 ①②, §6.5); without a scope, each phase is still its own `run_policy_phase`.
   Neither variant reads the graph at runtime.

2. **Switching benchmark = switching graph → different phases/order/signatures are derived, the structural skeleton stays the same.**
   task1 is an instance on LIBERO-Spatial. On robocasa / robotwin / b1k the graph is different →
   the phase set, the run() sequence, and each phase method's signature all differ; but the **structure** below (the division of labour among planning/
   config/drivers, obs threading, `_pfl` frame logging, wiring of the three libraries, the §8 invariants) stays the same.

3. **Distinguish "graph-derived" from "fixed"**:
   - **Graph-derived (hard-coded from the graph)**: which phase mixins exist, the execution order inside run(),
     **each phase method's signature** (which data it needs → determines its positional parameters).
   - **Fixed (a cross-task convention, implementation not shared)**: the signature and responsibilities of the driver-layer `run_policy_phase`,
     the obs threading convention, the structure of config.py/drivers.py, the §8 invariants. Each task package still implements them independently.

4. **Benchmark-specific replaceable slots** (task1 is only an example; replace them when switching bench): perception stack (molmo/sam),
   VLA (pi0.5), env (LIBERO OffScreenRenderEnv), concrete objects/relations (bowl/plate/ramekin),
   the prompt text and tuning constants in config.py.

---

## §1 Directory layout

```
taskN/
  # ── fixed skeleton (division of labour unchanged across benchmarks) ──
  __init__.py     # package docstring (describes this task's structure; may re-export run_task)
  __main__.py     # python -m ...taskN  → run_task()
  taskN.py        # thin orchestrator run_task(): env/perception/VLA setup + grounding + IO + build_parser
  planning.py     # class Planner(mixes in all phase mixins): per-episode mutable state + hard-coded run() state machine
                  #   (on disk for task1 = placer.py / GraspPlacer)
  config.py       # data layer: prompt text / tuning constants / dataclasses / task table (no logic)
  drivers.py      # control layer: class DriverMixin.run_policy_phase() + inlined policy utilities (VLA driver)

  # ── phase files: derived from the graph's action nodes (below is the set for task1/spatial) ──
  grounding.py    # GroundingMixin.ground()/locate_held_*()  + many module-level perception functions
  approach.py     # ApproachMixin.approach()  + module-level motion primitives (servo_to/approach_target/carry_to_plate/place_release/_joint_control_to)
  grasp.py        # GraspMixin.grasp() + _lifted() stop_fn
  lift.py         # LiftMixin.lift()
  transport.py    # TransportMixin.transport()
  place.py        # PlaceMixin.place()
```

**Phase files are derived from the graph, not fixed**: with a different graph (with new actions such as `open_drawer`/`push`/`turn_on`),
the set of phase files changes (e.g. an extra `open_drawer.py`); the 6 skeleton files stay the same. The harness feeds
"which phase files to write + the signature of each" directly into the prompt — write exactly what it lists.

**There is no ctx outside `planning.py`**: data is passed via local variables in `run()` + positional parameters of the phase methods
(see §6/§7), not via a `self.ctx` dict.

---

## §2 `__init__.py` / `__main__.py`

```python
# __init__.py
"""taskN: grounded pick-and-place pipeline, split into graph phases (grounding /
approach / grasp / lift / transport / place). A stateful `Planner` owns per-episode
state and a single-pass run() state machine; each phase lives in its own mixin.
"""

# __main__.py
"""Enable `python -m harnesspai.code_library.libero.<suite>.taskN`."""
from .taskN import run_task

if __name__ == "__main__":
    raise SystemExit(run_task())
```

**⚠ Mandatory self-check (must be done after building the package; skipping it wastes a whole rollout round)**: after writing all files, **immediately** run these two commands to verify the entry point starts, before finishing the ① write step:
```bash
python -c "import harnesspai.code_library.libero.<suite>.taskN; print('import ok')"
python -m harnesspai.code_library.libero.<suite>.taskN --help
```
- The first verifies the package imports (all relative imports correct, no syntax errors, all dependency modules present)
- The second verifies `python -m ...taskN` starts (`__main__.py` exists and `run_task` is callable)
- **If either fails, fix the entry point before writing logic** — the rollout runs `python -m ...taskN`; if the entry point does not start, nothing runs at all (observed: task3 was missing `__main__.py`, so 0/15 all died on `ModuleNotFoundError`, wasting an entire evolution round)
- Every new task package must have: `__init__.py` + `__main__.py` (imports run_task) + `taskN.py` (defines run_task) — missing any one of them means it cannot start

---

## §3 `config.py` — data layer (important; to change behaviour, turn the knobs here first)

The structure has three categories; **what is invariant across benches is this layering**; the concrete names/values in brackets are the LIBERO-Spatial example,
and when switching bench they must be replaced with that bench's prompts / constants / object table.

**Rule: every tuning constant must carry a comment on "why this value / what pitfall was hit"** (hard-won comments are the knowledge base).

### (a) VLA prompt text — each with a "why it is worded this way" comment
```python
# approach has already parked the gripper right above the only visible bowl; a vague "pick up the bowl" makes pi0.5 think it
# is not in position yet and drift in place. Tell it explicitly "you are already above the only visible bowl, grasp downward".
NEUTRAL_PROMPT = ("the gripper is already above the only visible black bowl; grasp "
                  "that bowl, lift it, move it to the plate, and release it")
# The bowl is hollow; pinching the center = grasping air. approach already aims at the camera-near "rim", so have the policy pinch the RIM, not the center.
GRASP_PROMPT = ("... close the gripper firmly on the RIM -- do NOT aim at the hollow "
                "center ... Once the rim is pinched, lift straight up.")
GRASP_RETRY_PROMPT = ("the previous grasp missed. ... Lower onto the RIM ... lift straight up.")
PLACE_PROMPT = ("put the black bowl down so it sits centered on the plate, then release")
RETRY_PROMPT = ("the previous grasp went to the wrong location. ... Grasp the only "
                "visible black bowl directly below the gripper ...")
```

### (b) Tuning constants — with empirical comments
```python
RESIZE, REPLAN, WAIT, MAX_STEPS = 224, 5, 10, 300   # VLA input side length / steps taken per chunk / settle steps after reset / VLA-all budget
LIFT_MARGIN = 0.03            # how far eef must rise above grasp depth to count as "lifted". 8cm is too high (lifts slowly, exceeds budget); 5cm on the swap metal bowl
                              # triggers too late (finger spread decays monotonically as eef rises; by 0.05 it is already near the spread floor); 3cm triggers ~3 steps earlier.
GRIPPER_CLOSED = 0.06         # gripper qpos sum below this = closed
GRIPPER_HOLDING_SPREAD = 0.004# finger spread |q0-q1| floor: pinching a thin bowl rim holds the fingers apart (non-zero), pinching air gives ~0. Used to veto "lifted while grasping air".
GRASP_BOWL_Z_RISE = 0.025     # visual confirmation: after grasping, lift slightly for a few rounds; the best (max-z) reading must rise above this. 2.5cm avoids the cm-level noise of single-point depth back-projection.
GRASP_CONFIRM_LIFTS = 5       # number of rounds of slight lift + bowl relocalization after grasping
GRASP_CONFIRM_STEPS = 8       # env steps between rounds
GRASP_STEP_BUDGET = 200       # max policy steps for the grasp+lift stage
PLACE_STEP_BUDGET = 200       # max policy steps for the lower+release stage
APPROACH_IK_RESCUE_GAP = 0.03 # if the OSC descent stops more than this above the bowl rim, switch to straight-down IK (pi0.5 is a small-correction VLA and cannot cross a large z gap)
TRANSPORT_CLEARANCE = 0.20    # safe travel height during transport
RELEASE_CLEARANCE = 0.12      # stop this high above the plate; the final lower+release is handed to the VLA
OBSTACLE_MARGIN = 0.10        # margin kept above the tallest obstacle during transport
CARRY_VEL_FAST = 0.35         # OSC delta-P speed cap for short/regular transport
CARRY_VEL_SLOW = 0.18         # slower cap for long across-the-body transport (an off-center grasped bowl gets flung out)
CARRY_SLOW_XY_DIST = 0.28     # switch to slow speed when start->plate xy distance exceeds this
CARRY_SETTLE_STEPS = 20       # settle steps after lifting, before lateral motion (lets an off-center grasped bowl seat between the fingers)
```

### (c) dataclasses + task table + task-specific tail of the file
```python
@dataclass(frozen=True)
class Relation:            # kind + landmark(+negated), key property
    ...
@dataclass(frozen=True)
class TaskConfig:          # task_id + name
    ...
@dataclass
class Candidate:           # perception candidate: point/mask/score/direct
    ...
@dataclass
class GroundingResult:     # target_mask/other_mask/relation/confidence/reason/candidates; ok property
    ...

TASK_CONFIGS = {0: TaskConfig(0, "..."), 1: ...}     # id→name for every task in this suite
_GRAPH_FILES = {"<kind>:<landmark>": "<graph json filename>", ...}  # relation→graph file
_FALLBACK_GRAPH = "...json"
_LANDMARK_QUERIES = {"plate": ["the plate"], "cookie_box": ["the cookie box","the red box",...]}  # several molmo phrasings per landmark; the first hit wins
_DIRECT_QUERIES = {"next_to": "the black bowl next to the {landmark}", ...}
_RIM_FLIP_SKIP_LANDMARKS = {"cookie_box"}            # box-like/ungraspable landmarks skip the rim-avoid flip

__all__ = [...]            # explicitly export all of the above (phase files only import constants, never redefine them)

# ---- task-specific (end of file) ----
TASK_ID = 1
TASK_NAME = 'next_to_ramekin'
TASK = TaskConfig(TASK_ID, TASK_NAME)
CARRY_VLA_BUDGET = 400     # budget for handing off to the VLA to finish after carry gets stuck
```

---

## §4 `drivers.py` — control layer (important; shared control primitives are generally not changed)

The **signature and responsibilities of `run_policy_phase` are fixed across benches**; only the **image/state packing fields and the VLA client
protocol** are the pi0.5 example, and only those lines change when switching VLA/perception stack.

**`run_policy_phase` is an optional helper, not the single entry point for all actions.** The control strategy is **WAM-first, not
WAM-only**: final few-centimeter approach, visual alignment, grasping, operating handles/knobs, precise placement and release go
through `wam_step`/another VLA first; large-range base navigation, long-distance safe transport, explicit lift/retreat and collision recovery go
through `raw_action_step` / `cartesian_step` / `move_base` / IK / joint / gripper / trajectory first.
When WAM is unsafe, fails repeatedly, or coarse positioning is still needed, code primitives remain a legitimate fallback.
RoboCasa's `PandaOmron` has a mobile base; `move_base([forward, lateral, yaw], steps=...)`
is an official primitive. `env.task_name` always remains the environment registry ID; you must not smuggle
action-model language in by rewriting `task_name`. A RoboCasa task must explicitly pin
`task_description=TASK_INSTRUCTION` when constructing the low-level env, to fix the environment's language identity. The WAM call's `task_description`
has **two modes** (conditional on the `--only-needs-code-phases` paradigm):
① **WAM autonomous segment** (with a scope, consecutive good/mixed phases are merged into one segment): pass the **full
`TASK_INSTRUCTION`** to `run_policy_phase`; `stop_fn` only detects the next needs_code
handover point (eef approaching the grounded static target of that needs_code action's precondition state, or budget
exhausted → fallback hands directly to the mixin), and does **not** gate each good phase individually with align/close/corridor checks,
letting WAM itself decide intermediate actions such as grasp/transport/place; ② **inside a needs_code mixin**, when calling
`run_policy_phase`, pass the stage's immediate goal (e.g. "push the knob and twist it clockwise"),
describing the immediate local goal and the contact object. Without a scope (old paradigm), each `wam_step()` passes the stage's immediate goal.
Neither mode may rely on `task_prompt`, which can be rewritten by the shared driver/other episodes, as WAM's sole instruction source.

```python
from __future__ import annotations
import collections
import numpy as np
from .config import REPLAN, RESIZE


class DriverMixin:
    """Provides run_policy_phase. Expects self.env / client / image_tools /
    msgpack_numpy / hidden / fill / replay to be set by the runner."""

    def run_policy_phase(self, obs, prompt, step_budget, stop_fn):
        """Drive the VLA until env done, stop_fn triggers, or budget runs out.
        Returns (obs, reason, done)."""
        plan = collections.deque()
        for step in range(step_budget):
            # LIBERO agentview/wrist are upside down → [::-1, ::-1] (bench-specific, see §8)
            agent = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]).copy()
            wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
            agent[self.hidden] = self.fill          # paint out distractors before logging the frame + sending to the VLA
            self.replay.append(agent.copy())        # append a frame to replay on every step
            if not plan:                            # request again only when the chunk is used up
                agent_input = self.image_tools.convert_to_uint8(
                    self.image_tools.resize_with_pad(agent, RESIZE, RESIZE))
                wrist_input = self.image_tools.convert_to_uint8(
                    self.image_tools.resize_with_pad(wrist, RESIZE, RESIZE))
                state = np.concatenate((obs["robot0_eef_pos"],
                                        _quat_to_axis_angle(obs["robot0_eef_quat"]),
                                        obs["robot0_gripper_qpos"]))
                request = {"observation/image": agent_input,
                           "observation/wrist_image": wrist_input,
                           "observation/state": state, "prompt": prompt}
                self.client.send(self.msgpack_numpy.packb(request))
                plan.extend(unpack_actions(self.client.recv())[:REPLAN])
            action = plan.popleft()
            obs, _, done, _ = self.env.step(action.tolist())
            if done:
                return obs, "done", True
            if stop_fn is not None:
                stop, reason = stop_fn(obs, action, step)
                if stop:
                    return obs, reason, False
        return obs, "budget_exhausted", False


# ============ inlined library: policy ============
import math


def _validate_policy_image(name: str, image: np.ndarray) -> dict[str, object]:
    """Validate/summarize an RGB image before sending to the VLA; raise on bad shape/dtype."""
    ...  # requires (RESIZE, RESIZE, 3) uint8

def unpack_actions(reply, min_actions: int = REPLAN) -> np.ndarray:
    """Decode the VLA msgpack reply → (N,7) finite action array; raise on text/short/invalid."""
    ...

def _quat_to_axis_angle(quaternion: np.ndarray) -> np.ndarray:
    """eef quat(xyzw) → axis-angle(3,), the form the policy state vector expects."""
    ...
```

---

## §5 `taskN.py` — thin orchestrator (setup + grounding + IO)

Responsibilities: parse CLI → build env/perception/VLA → grounding → construct `Planner` → `planner.run(obs, landmark)`
→ write mp4 / phase_frames.json / diagnostics.jsonl. RoboCasa mp4s must use the synchronized three-view concatenated frames returned by the
low-level `RobocasaKitchenLowLevel.get_video_frames(clear=True)`,
in the fixed order `robot0_agentview_left | robot0_agentview_right | robot0_eye_in_hand`.
**The flow is not written here; it is written in Planner.run.**

RoboCasa low-level env construction has a **hard constraint that must not be removed**:
```python
low_level = RobocasaKitchenLowLevel(
    task_name=TASK_NAME,
    task_description=TASK_INSTRUCTION,
    host=args.env_host,
    port=args.env_port,
    max_steps=HORIZON,
)
```
`task_name` is the registry identity and `task_description` is the WAM/VLA language identity; both must
be explicitly pinned together. Removing `task_description=TASK_INSTRUCTION`, changing it to `None`, or relying only on the
`task_prompt` returned by the driver are all preflight hard failures, and the rollout is forbidden from starting.

Key snippet (LIBERO example; the env/perception/VLA spots are bench slots):
```python
from .config import SUPPORTED_SUITES, TASK_ID, TASK_NAME, WAIT
from .grounding import _molmo_client, ground_image, parse_runtime_relation, read_bddl_language
from .planning import Planner        # on disk for task1: from .placer import GraspPlacer

def run_task(argv=None) -> int:
    args = build_parser().parse_args(argv)
    # ... build OffScreenRenderEnv(camera_depths=True) / sam / molmo / pi0.5 websocket ...
    env.reset(); obs = env.set_init_state(states[episode])
    for _ in range(WAIT):                       # settle for a few steps after reset
        obs, _, _, _ = env.step([0.0]*6 + [-1.0])
    image = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])   # flip upright
    result = ground_image(image, relation, molmo, sam)                 # one-shot grounding
    planner = Planner(env, molmo, sam, client, image, result, episode,
                      record, args, image_tools, msgpack_numpy)        # 11 positional args
    placed, last_replay = planner.run(obs, landmark)
    # write mp4; if planner._pfl is non-empty → planner._pfl.dump(output/"phase_frames.json", n_total=len(last_replay))
    # write diagnostics.jsonl (one json line with success/termination/...)
    return 1 if placed else 0
```

**CLI contract**: `build_parser()` generic flags `--suite --episode-start --seed --video-out --dry-run`;
bench-specific flags `--molmo-url --pi05-url` (replaced when switching stack). `run_task` **returns 1 on success, 0 on failure**,
and produces `taskN_epE_{success|failure}.mp4` + `phase_frames.json` + `diagnostics.jsonl`.

---

## §6 `planning.py` — `Planner`: per-episode state + a **hard-coded** run() state machine

`Planner` mixes in all phase mixins and **owns only per-episode mutable state** (obs is threaded through method returns;
replay/record/hidden/fill are mutated in place on self). `run()` is a single-pass state machine **hard-coded from the graph** —
the sequence matches what §0 describes, and **the graph is not read at runtime**.
Under the `--only-needs-code-phases` paradigm, `run()` is hard-coded as an alternating sequence of "perceive/ground → WAM autonomous segment
(`run_policy_phase(TASK_INSTRUCTION, stop_fn=handover)`) → needs_code mixin"
(consecutive good phases are no longer each gated by align/close; WAM completes grasp/
transport/place autonomously with the whole-task prompt; handover detection see §6.5); without a scope, each phase is still its own `run_policy_phase`.
Both are hard-coded, and neither reads the graph at runtime.

```python
from .config import MAX_STEPS, NEUTRAL_PROMPT
from .grounding import _overlay, dilate_and_fill
try:
    from harnesspai.execution.phase_logger import PhaseFrameLogger
except Exception:
    PhaseFrameLogger = None
from .grounding import GroundingMixin
from .drivers import DriverMixin
from .approach import ApproachMixin
from .grasp import GraspMixin
from .lift import LiftMixin
from .transport import TransportMixin
from .place import PlaceMixin


class Planner(GroundingMixin, DriverMixin, ApproachMixin, GraspMixin,
              LiftMixin, TransportMixin, PlaceMixin):
    """Owns per-episode state + the run() state machine. obs threads through
    method args/returns; replay/record/hidden/fill mutate on self."""

    BOWL_RADIUS = 0.045

    def __init__(self, env, molmo, sam, client, image, result, episode, record,
                 args, image_tools, msgpack_numpy):        # ← 11 positional args (no graph)
        self.env = env; self.molmo = molmo; self.sam = sam; self.client = client
        self.image = image; self.result = result; self.episode = episode
        self.record = record; self.args = args
        self.image_tools = image_tools; self.msgpack_numpy = msgpack_numpy
        self.tag = f"[ep{episode}]"
        self.replay = []                          # frames appended every step; written to mp4 at the end
        self.hidden = np.zeros(image.shape[:2], dtype=bool)
        self.fill = (0, 0, 0)
        self.grasp_min_z = [0.0]                  # grasp-stage scratch

    def run(self, obs, landmark):
        """Hard-coded single pass: ground → approach →(no plate→VLA-all)→ grasp → lift →
        transport →(carry stuck→VLA finishes)→ place. Returns (placed, replay)."""
        if not self.result.ok:
            return False, [_overlay(self.image, self.result)]     # grounding failed: save the grounder view
        _, self.hidden, self.fill = dilate_and_fill(self.image, self.result.other_mask)
        self.replay = []
        self._pfl = PhaseFrameLogger(replay=self.replay) if PhaseFrameLogger else None
        try:
            if self._pfl: self._pfl.mark("ground")
            g = self.ground(obs, landmark)                        # dict: target/plate_world/obstacle_top_z/grasp_off
            if self._pfl: self._pfl.close("ground")
            target, plate_world = g["target"], g["plate_world"]
            obstacle_top_z, grasp_off = g["obstacle_top_z"], g["grasp_off"]

            if self._pfl: self._pfl.mark("approach")
            obs, approached, approach_log = self.approach(obs, target, grasp_off)
            if self._pfl: self._pfl.close("approach")
            if not approached:
                self.record["termination"] = "approach_failed"; return False, self.replay

            if plate_world is None:                               # no usable plate → VLA takes full control to finish
                obs, _, done = self.run_policy_phase(obs, NEUTRAL_PROMPT, MAX_STEPS, None)
                self.record["termination"] = "done" if done else "max_steps"
                return done, self.replay

            if self._pfl: self._pfl.mark("grasp")
            obs, greason, gdone = self.grasp(obs)
            if self._pfl: self._pfl.close("grasp")
            if gdone:                                             # VLA did the whole task in one go
                self.record["termination"] = "done"; return True, self.replay
            if greason != "grasped":
                self.record["termination"] = "grasp_failed"; return False, self.replay

            if self._pfl: self._pfl.mark("lift")
            obs, bowl_world_now, seated, env_done = self.lift(obs, target)
            if self._pfl: self._pfl.close("lift")
            if env_done:
                self.record["termination"] = "done"; return True, self.replay
            if not seated:
                self.record["termination"] = "grasp_failed"; return False, self.replay

            # bowl grasped off-center at the rim → compute the carry target from the bowl center re-segmented during lift: eef = P + (eef - bowl)
            eef_xy = np.asarray(obs["robot0_eef_pos"], float)[:2]
            bowl_center = bowl_world_now[:2] if bowl_world_now is not None else np.asarray(target[:2], float)
            bowl_vs_eef = eef_xy - bowl_center
            plate_eef_target = np.array([plate_world[0]+bowl_vs_eef[0],
                                         plate_world[1]+bowl_vs_eef[1], plate_world[2]])

            if self._pfl: self._pfl.mark("transport")
            obs, carried, vdone = self.transport(obs, plate_world, plate_eef_target, obstacle_top_z)
            if self._pfl: self._pfl.close("transport")
            if not carried:                                       # carry stuck → VLA has already finished transport+place
                return vdone, self.replay

            if self._pfl: self._pfl.mark("place")
            placed, obs = self.place(obs)
            if self._pfl: self._pfl.close("place")
            return placed, self.replay
        except Exception as exc:                                  # all exceptions are recorded as attempt_error
            self.record["termination"] = "attempt_error"
            self.record["error"] = f"{type(exc).__name__}: {exc}"
            return False, self.replay
```

> When a retry is needed (e.g. task9's retreat+nudge re-grasp), just wrap the approach/grasp/lift
> steps in a retry loop inside `run()` — **the sequence is still hard-coded; "the graph is not read at runtime" does not change**.

---

## §6.5 WAM autonomous segment handover-point detection (`--only-needs-code-phases` paradigm)

The WAM autonomous segment runs through consecutive good phases with the whole-task prompt; `stop_fn` decides **when** to hand control to the next
needs_code mixin. Detection signals, in priority order:

1. **`task_completed()`**: WAM finished the whole task in one go (including the needs_code phases) → accept directly, do not hand to the mixin.
2. **eef approaching a grounded static fixture target** (e.g. knob world): use proprioception
   (`robot0_base_to_eef_pos` / `robot_cartesian_pos`) + grounded perception geometry (knob_world comes from
   SAM3/Molmo/depth, **not** GT `site_xpos`) to compute `‖eef − knob_world‖ ≤ KNOB_APPROACH_DISTANCE`.
   Apply this check only to **static fixtures** (knobs/handles/panels, whose pose does not change with WAM actions) — dynamic objects (a kettle)
   move during the autonomous segment and cannot be used as a handover anchor.
3. **gripper aperture** (optional auxiliary): gripper state combined with the eef-proximity check indicates WAM has arrived and is ready to make contact.
4. **budget-exhausted fallback**: the autonomous segment reaches `WAM_AUTONOMOUS_BUDGET` without reaching the handover point → **still hand off** to the
   needs_code mixin (the mixin internally has `_coarse_servo_to` + `reground_knob` and can take over from any pose;
   it does not require WAM to stop at a precise position).
5. **re-ground at the autonomous segment boundary**: if the handover target is a non-static object that only appears **after** the WAM autonomous segment (rare),
   insert one re-ground for the mixin at the end of the autonomous segment; do not re-ground frequently in the middle of the autonomous segment (WAM is moving).

**Hard rule**: handover detection **must not** use GT object poses (`body_xpos` / `site_xpos` / `obj_body_id` /
`geom_xpos` / `get_joint_qpos`) — only proprioception + grounded perception geometry (§8). `stop_fn`
sets a `MIN_AUTONOMOUS_STEPS` floor to avoid false triggering at the start. Handover failure (the mixin cannot do it well either) → record the needs_code
phase's reason and leave it to evolution's dynamic promotion decision (if that needs_code phase also fails for N consecutive rounds → downgrade further or change the architecture).

---

## §7 phase mixin signatures — **derived from the graph** (which data each phase needs → determines its positional parameters)

**Key point**: these signatures are **not a generic fixed contract**. The graph determines which phases this task has and which data they need;
they are settled when writing the code and hard-coded into the signatures and the call sites in run(). With a different graph (different objects/relations/with or without obstacles),
the signatures change. Data is passed via **method positional parameters + run() local variables**, **not via `self.ctx`**.

The set of signatures derived for task1 (LIBERO-Spatial), as an **example**:
```python
# grounding.py  —— perceive node
class GroundingMixin:
    def ground(self, obs, landmark) -> dict:      # {target, plate_world, obstacle_top_z, grasp_off}
    def locate_held_bowl(self, o):                # mid-task relocalization of the held object's world xyz, or None

# approach.py
class ApproachMixin:
    def approach(self, obs, target, grasp_off):   # -> (obs, approached: bool, approach_log: str)

# grasp.py
class GraspMixin:
    def grasp(self, obs):                         # -> (obs, reason, gdone)  reason∈{grasped,done,budget_exhausted}
    def _lifted(self, o, action, step):           # stop_fn for run_policy_phase: -> (stop, reason)

# lift.py
class LiftMixin:
    def lift(self, obs, target):                  # -> (obs, bowl_world_now|None, seated: bool, env_done: bool)

# transport.py
class TransportMixin:
    def transport(self, obs, plate_world, plate_eef_target, obstacle_top_z):  # -> (obs, carried: bool, vdone)

# place.py
class PlaceMixin:
    def place(self, obs):                         # -> (placed: bool, obs)
```
**Fixed** (does not change with the graph): `DriverMixin.run_policy_phase(self, obs, prompt, step_budget,
stop_fn) -> (obs, reason, done)`.

Phase components only call sibling module-level primitives within the current task package (in approach: `servo_to/approach_target/
carry_to_plate/place_release/_joint_control_to`; in grounding: `mask_to_world/ground_plate/
bowl_rim_world`, etc.); **do not reimplement kinematics/back-projection inside components**.

---

## §8 Key invariants (maintain them when writing code)

- **The flow is hard-coded; the graph is not read at runtime**: `run()` contains no `load_graph`/`_action_nodes()`/dynamic dispatch by label.
- **obs is always taken back from the return value** (`obs, ... = self.phase(obs, ...)`); phases are threaded via return values + local variables.
- **Every phase appends frames to `self.replay`**; when calling `env.step` manually, **first `frame[self.hidden]=self.fill`, then append**.
- **RoboCasa video is fixed to a three-view concatenation**: the low-level `RobocasaKitchenLowLevel` recording frames are already synchronized and horizontally concatenated as
  `robot0_agentview_left | robot0_agentview_right | robot0_eye_in_hand`;
  `self.replay` must preferentially consume `env.get_video_frames(clear=True)`; writing a single agentview
  or wrist image directly into a RoboCasa MP4 is forbidden.
- **RoboCasa action-model language is fixed**: every `RobocasaKitchenLowLevel(...)` construction must include
  `task_description=TASK_INSTRUCTION`; do not rely on the shared driver's mutable `task_prompt`. This constraint is
  enforced by a static preflight check before rollout; on violation the whole round does not start.
- **`_pfl.mark/close` wraps every phase**; the label is the node name (multi-segment tasks include an object suffix; media_slicer relies on prefix matching).
- **On failure write `record["termination"]`** (approach_failed/grasp_failed/max_steps/done/…);
  exceptions are uniformly recorded in `run()`'s try/except as `attempt_error` + `error`.
- **Image flip**: LIBERO hdf5 agentview/wrist are upside down; before feeding the VLA/grounding, `[::-1, ::-1]`
  to flip them upright (**bench-specific**: remove it if the new env is not flipped).
- **Basket/container placement targets use the mouth (top rim), not the body centroid**: `basket_center_world` only takes the top-rim
  points `rim = points[points[:,2] >= percentile(points[:,2], BASKET_RIM_QUANTILE)]` (falls back to all points only when there are fewer than 5),
  and **both XY and Z use the rim median**, symmetric with `target_grasp_world`. Using the median XY of all points of the whole mask (body version) is **forbidden**:
  the oblique agentview folds the near wall into the all-points median, biasing the target ~5cm toward the camera with Z too low, so the object
  catches sideways on the basket rim while descending instead of dropping into the opening (observed: task2 ep51 body offset 5.3cm; task4 0/30 overall from the same cause). The body version is a known
  wrong implementation; new code/fixes always use the mouth version; the place servo itself (`basket + object_to_eef` 3D centering) needs no change.
- **Low-level motion/perception only reuses sibling module-level helpers within the current task package**; importing other taskN packages is forbidden. (For the RoboCasa composite→atomic one-way reuse exception, see the "RoboCasa-specific" item below.)
- **Constants go in `config.py`**; components only import them; to change behaviour, first turn the knobs in config, and add empirical comments.
- **GT (simulator ground truth) is only for judging and debugging, and must not enter the running code**: ground-truth object poses/states
  — `sim.data.body_xpos`/`body_xmat`/`geom_xpos`/`geom_xmat`/`xpos[body_id]`,
  `env.obj_body_id[name]`→`body_xpos`, `get_joint_qpos(obj.joints[0])` of articulated parts, `site_xpos`/`site_xmat` attached to movable
  bodies — may **only** be used for: ① task **final-state** success judgment (judging "whether the task is complete"
  — you may call the env's `check_success`/`_check_success`, or read final-state quantities such as whether the knob reached its angle or whether the object is in the
  target pose, to judge task completion; this is success judgment, not action input); ② offline diagnosis/debugging (comparing perception output
  with ground truth, computing gate dense reward, drawing `annotate_centers` annotations). It is **strictly forbidden** to use them as inputs to
  grounding/grasp/place **targets** or **intermediate-stage gating** — i.e. no `candidate.world = <GT pose>`
  and no using GT poses as a perception fallback; no using GT object poses to compute "in position / contained" for an **intermediate-stage**
  `stop_fn` or stage transition. **Key distinction**: using GT to judge "whether the task's final state is complete" (including stopping the policy early based on it) is allowed;
  using GT for intermediate-stage gating/stage transitions/grasp targets is forbidden. **Legitimate alternatives**: object poses always go through
  SAM/Molmo mask or point + depth back-projection (`mask_to_world_points(sim, mask, depth)` — here sim
  only provides camera intrinsic/extrinsic calibration, which is a known quantity, not GT); the robot's own `robot0_eef_pos`/`eef_quat`/
  `gripper_qpos`/joint `qpos` are proprioception (encoders), legitimate; static environment fixtures (tabletop,
  stove-area sites and other geometry that does not move with task actions) are priors, legitimate; `sim.data.ncon` contact detection is force sensing, legitimate.
  **Counterexamples (all have actually happened; do not repeat them)**: `stove_knob_world` reading the knob's ground truth directly from `sim.data.geom_xpos` as the grasp
  target; `_object_body_position` reading the bowl's `body_xpos` to compute release height; `goal_region_state` using GT
  `contained` as the placement-completion gate; `drawer_is_open` reading the drawer slide `qpos` to drive the drawer-opening state machine; robosuite
  insert's default `oracle-handle` mode skipping perception and reading handle geometry directly; `_body_world` reading the object's
  `body_xpos` as the main path for `target_center` — all are violations, treated as cheating in evaluation; when found, replace with a pure-perception implementation.
- **RoboCasa-specific: composite reuses atomic (one-way exception)**: when evolving composite_seen / composite_unseen
  tasks, if a phase's action/environment logic is the same as an atomic_seen task (atomic actions such as opening a drawer, counter↔stove transport,
  closing the blender lid, setup mug, turn on microwave / sink faucet), **import and reuse directly**
  the existing code of `harnesspai.code_library.robocasa.robocasa_atomic.<AtomicTask>` (grounding.py perception
  functions / drivers.py phase servos / phase mixins); **do not rewrite it**. Criterion: the phase verb+object matches
  the core action of some atomic task (composite `approach_drawer`+`open_drawer` ↔ atomic
  `OpenDrawer` → reuse the OpenDrawer package's grounding/approach/open_right_drawer). Only composite-specific
  combinations/orderings/new objects get new code. Reused code still obeys §8 (no privileged state); if the reused atomic code
  depends on GT (§8 counterexamples), copy it, clean it, then reuse it — the privileged reads must not be copied wholesale. This exception **only** allows
  composite→atomic one-way reuse; composite↔composite and atomic↔atomic mutual imports remain forbidden. At runtime the
  candidate workspace's PYTHONPATH=candidate_root:repo_root already exposes the main repo's robocasa_atomic
  package, so it can be imported directly, with no need to copy atomic code into the candidate.

---

## §9 How the three libraries connect (graph → skill → code)

Evolution does not write code out of thin air; it chains the three libraries together; the harness has already injected the corresponding knowledge into this round's prompt:

```
graph library                       skill library (shared across tasks)        code library
graph_library/.../<task>.json       skill_library/LIBERO/graphs/<archetype>/  code_library/.../taskN/  ← output destination
  action nodes(label/order/data)      nodes/<phase>/skills.md(problem→fix)       skeleton + phase files
        │ read once at write time→hard-code │ injected per current phase(shared by same-chain tasks) │ checked in only if rollout succeeds
        └────────► decides phases/sequence/signatures └──► decides which known pitfalls each phase must guard against ────►
```

1. **The graph sets the "skeleton"**: which phase files exist, the order in run(), each phase's signature — derived by the harness and fed to you; write exactly what it lists.
2. **Skills provide the "flesh"**: when you edit a phase, the prompt carries that phase's `skills.md` (a set of `problem→fix` cards,
   e.g. GR1 grasping the hollow center, GR2 budget-exhausted fallback). Skills **hang on graph nodes (phases) and are shared across tasks** — tasks on the same
   action chain (`<archetype>`) share the same `graphs/<archetype>/nodes/<phase>/` tree, so grasp experience learned on task A is injected
   into task B's grasp edits. **Write these guards/retries into the corresponding phase component**; do not miss any.
3. **Shared primitives** (driver / motion / perception helpers) live in `skill_library/LIBERO/shared/`, shared across chains and nodes;
   your `drivers.py` corresponds to them, but **do not import code across task packages** — the primitive docs are only a reference; each task writes its own code.
4. **Output destination**: you write/edit in the candidate directory; only **after** a rollout round **succeeds** does the harness copy the candidate into
   `code_library/.../taskN/` and check it in officially; failed candidates do not pollute the code library.

> In one sentence: **the graph sets the skeleton (which stages/files/signatures, hard-coded into the code), skills provide the flesh (per-stage empirical guards),
> code is checked in (only if it runs end to end). Runtime code only runs the hard-coded state machine and never reads the graph again.**
