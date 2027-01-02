"""Run ESI's controller or supplied commands on the selected Gym episode."""
import argparse
from contextlib import ExitStack
from importlib import import_module
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback
from uuid import uuid4

from adapters.asp.run import close_robot_job
from adapters.base import MethodAdapter
from adapters.runtime.codex_config import codex_headers, codex_limits, codex_settings
from clients.http import RequestError
from clients.robot import CartesianDelta, JointTarget, RobotClient, decode_arrays
from clients.tasks import task_identity
from services.common.artifacts import write_json
from services.common.execution_scope import TOKEN_ENV
from services.common.telemetry import utc_now
from .data import policy_frame_transform, policy_observation, policy_state


CODEX_TIMEOUT_EXIT_CODE = 75


def control_arguments(task, seed=None, *, vla=None):
    result = {"init_mode": "saved"}
    if vla is not None and "image_size" in vla["observation"]:
        result["camera_width"], result["camera_height"] = vla["observation"]["image_size"]
    result.update(task_identity(task))
    if seed is not None:
        result["seed"] = seed
    return result


def _commands(batches):
    command_types = {"joint_target": JointTarget, "cartesian_delta": CartesianDelta}
    for batch in batches:
        commands = []
        for command in decode_arrays(batch):
            fields = dict(command)
            kind = fields.pop("type")
            if kind not in command_types:
                raise ValueError(f"unknown arm command type: {kind!r}")
            commands.append(command_types[kind](**fields))
        yield commands


def start_vla(stack, method, root):
    from rpent.utils.daemon import ProcessDaemon, pick_free_port

    policy = method["policy"]
    port = pick_free_port()
    env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(method["vla_gpu"])}
    if method["vla"]["runtime"] == "openpi":
        from hybrid_rollout.robodojo.pi05_server.client import Pi05Client

        source = Path(method["openpi_source"])
        workspace = Path.cwd()
        client_path = source / "packages/openpi-client/src"
        ready = root / "policy-server.json"
        daemon = ProcessDaemon("ESI Pi0.5", [
            method["vla_python"], "-u", "-m", "hybrid_rollout.robodojo.pi05_server.server",
            "--port", str(port), "--checkpoint", policy["checkpoint"], "--identity-output", str(ready)],
            env_overrides={**env, "JAX_PLATFORMS": "cuda", "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
                           "PYTHONPATH": os.pathsep.join((str(workspace), str(source / "src"),
                                                         str(client_path), os.environ.get("PYTHONPATH", "")))},
            log_path=str(root / "policy.log"), cwd=str(workspace))
        stack.callback(daemon.stop)
        daemon.start()
        deadline = time.monotonic() + 300
        while not ready.is_file():
            if daemon.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError(f"OpenPI did not start. See {root / 'policy.log'}")
            time.sleep(.25)
        student = Pi05Client(port, policy["checkpoint"])
        stack.callback(student.close)

        def predict(observation, prompt):
            return student.infer({**observation, "instruction": prompt}, root / "policy_prediction.npz")[0]

        return predict, student.metadata["action_horizon"]

    from rpent.robots.components.pi05_vla_client import Pi05VLAClient
    from rpent.utils.rpc import make_rpc_client, wait_for_ready

    embodiment = policy["embodiment"]
    daemon = ProcessDaemon("ESI Pi0.5", [
        method["vla_python"], "-u", "-m", "rpent.robots.components.pi05_vla_server",
        "--embodiment", embodiment, "--port", str(port), "--parent-watch",
        "--model-path", policy["checkpoint"], "--norm-stats-path", policy["norm_stats"]],
        env_overrides={**env, "JAX_PLATFORMS": "cpu"},
        log_path=str(root / "policy.log"))
    stack.callback(daemon.stop)
    daemon.start()
    rpc = make_rpc_client(f"http://127.0.0.1:{port}")
    stack.callback(rpc.close)
    wait_for_ready(rpc, daemon=daemon)
    student = Pi05VLAClient(rpc, embodiment=embodiment)

    def predict(observation, prompt):
        return student.predict({**observation, "task_descriptions": prompt})

    return predict, student.status()["action_chunk"]


def cartesian_control(session, vla, max_steps):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from hybrid_rollout.robodojo.robodojo_server.action_edit_kinematics import pose, transform
    from hybrid_rollout.robodojo.robodojo_server.joint_motion import DEFAULTS, pose_error

    binding = vla["observation"]
    arm = binding["arm"]
    scale = np.asarray(vla["action"]["scale"])
    gripper_open = vla["action"]["gripper_open"]
    preview_z_scale = 0.13 if session.description["task"]["benchmark"] == "libero-pro" else 1.0

    def command(observation, action):
        delta = action[:6] * scale
        if (frame := policy_frame_transform(observation["arms"][arm], binding)) is not None:
            axes = frame[:3, :3].T
            delta = np.r_[axes @ delta[:3], axes @ delta[3:]]
        return CartesianDelta(delta[:3], delta[3:], arm=arm,
                              gripper_opening=float((1.0 + gripper_open * action[6]) / 2.0))

    def poses(observation):
        state = observation["arms"][arm]
        return {"left": dict(frame=state["frame"], position=state["position"].tolist(),
                             quaternion_wxyz=state["quaternion"][[3, 0, 1, 2]].tolist(),
                             gripper_opening=float(state["gripper_position"]))}

    def current_transform(observation):
        current = poses(observation)["left"]
        return transform(current["position"], current["quaternion_wxyz"])

    def preview(observation, actions):
        target = current_transform(observation)
        trajectory = []
        for action in np.clip(actions, -1.0, 1.0):
            delta = command(observation, action)
            target[:3, 3] += delta.translation * (1.0, 1.0, preview_z_scale)
            target[:3, :3] = Rotation.from_rotvec(delta.rotation).as_matrix() @ target[:3, :3]
            opening = delta.gripper_opening
            trajectory.append({"left": dict(**pose(target), gripper_opening=opening,
                                             gripper_closed=opening < .5)})
        return trajectory

    def step(observation, action):
        action = np.clip(action, -1.0, 1.0)
        return session.step(command(observation, action), policy_action=action.tolist())

    def correct(targets, observation, apply_step, minimum_steps, _decision, _request_id):
        start = observation["step_count"]
        end = min(max_steps, start + DEFAULTS.max_steps)
        for index, waypoint in enumerate(targets):
            target = waypoint["left"]
            goal = transform(target["position"], target["quaternion_wxyz"])
            opening = target.get("gripper_opening", float(not target["gripper_closed"]))
            while observation["step_count"] < end:
                actual = current_transform(observation)
                translation = goal[:3, 3] - actual[:3, 3]
                rotation = Rotation.from_matrix(goal[:3, :3] @ actual[:3, :3].T).as_rotvec()
                if (frame := policy_frame_transform(observation["arms"][arm], binding)) is not None:
                    axes = frame[:3, :3]
                    translation, rotation = axes @ translation, axes @ rotation
                remaining = max(1, start + minimum_steps - observation["step_count"]
                                - (len(targets) - index - 1))
                delta = np.concatenate((translation, rotation)) / (scale * remaining)
                action = np.r_[delta, gripper_open * (2 * opening - 1)]
                try:
                    observation = apply_step(action)
                except RequestError as error:
                    if error.status != 400 or not (error.detail or "").startswith("IK failed for "):
                        raise
                    return dict(status="execution_refused", error=error.detail,
                                final_arrival_verified=False)
                distance, angle = pose_error(current_transform(observation), goal)
                arrived = distance <= DEFAULTS.arrival_m and angle <= DEFAULTS.arrival_rad
                if any(observation[key] for key in ("task_success", "terminated", "truncated")):
                    return dict(status="native_terminal",
                                final_arrival_verified=arrived and index == len(targets) - 1)
                if arrived and remaining == 1:
                    break
            else:
                return dict(status="step_budget", final_arrival_verified=False)
        return dict(status="targets_reached_not_grasp_verified", final_arrival_verified=True)

    return dict(step=step, poses=poses, preview=preview, correct=correct, arms=("left",))


def joint_control(session, vla, max_steps):
    import numpy as np
    from hybrid_rollout.robodojo.robodojo_server.short_motion import GymShortMotion

    binding = vla["observation"]
    arms = dict(zip(("left", "right"), binding["arms"]))
    observation_spec = session.description["observation"]
    arm_models = observation_spec["robot"]["arm_models"]
    layout = {}
    offset = 0
    for arm, name in arms.items():
        end = offset + len(observation_spec["arms"][name]["joint_names"]) + 1
        layout[arm] = slice(offset, end)
        offset = end
    motion = GymShortMotion(session, arms, lambda obs: policy_state(obs["arms"], binding), max_steps)

    def poses(observation):
        result = {}
        for arm, name in arms.items():
            state = observation["arms"][name]
            value = state["native_end_effector_pose"]
            result[arm] = dict(frame="environment_origin", position=value[:3].tolist(),
                               quaternion_wxyz=value[3:].tolist(), gripper_opening=float(state["gripper_position"]))
        return result

    def preview(_observation, actions):
        trajectory = [{} for _ in actions]
        for arm, name in arms.items():
            values = actions[:, layout[arm]]
            targets = session.control.call("env.forward_kinematics", name, values[:, :-1])
            for point, value, opening in zip(trajectory, targets, values[:, -1]):
                point[arm] = dict(position=value[:3].tolist(), quaternion_wxyz=value[3:].tolist(),
                                  gripper_opening=float(opening), gripper_closed=bool(opening < .5))
        return trajectory

    def step(observation, action):
        commands = []
        for arm, name in arms.items():
            values = action[layout[arm]]
            opening = float(values[-1])
            if opening:
                # Invert the benchmark's physical-opening calibration. Zero retains native preload.
                model = arm_models[name]
                native_low, native_high = model["gripper_scale"]
                low, high = model["gripper_limits"]
                if model["gripper_sign"] == 1:
                    joint = native_low + opening * (native_high - native_low)
                    opening = (joint - low) / (high - low)
                else:
                    joint = native_high - opening * (native_high - native_low)
                    opening = (high - joint) / (high - low)
                opening = float(np.clip(opening, 0.0, 1.0))
            commands.append(JointTarget(values[:-1], arm=name, gripper_opening=opening))
        transition = session.step(*commands, policy_action=action.tolist())
        motion.record_step(observation, action, transition[0])
        return transition

    return dict(step=step, poses=poses, preview=preview, correct=motion.execute, arms=tuple(arms))


def _check_joint_prefix(session, arms, prefix):
    """Reject a bad student prefix before sending any of its steps to the simulator."""
    import numpy as np
    from hybrid_rollout.robodojo.io import InputError

    models = session.description["observation"]["robot"]["arm_models"]
    offset = 0
    for arm in arms:
        limits = np.asarray(models[arm]["joint_limits"], dtype=np.float64)
        end = offset + len(limits)
        values = np.asarray(prefix[:, offset:end], dtype=np.float64)
        invalid = ~np.isfinite(values) | (values < limits[:, 0]) | (values > limits[:, 1])
        if invalid.any():
            index, joint = np.argwhere(invalid)[0]
            raise InputError(f"Student step {index + 1} exceeds {arm} joint {joint + 1} limits. "
                             "Choose a valid prefix or a different mode.")
        offset = end + 1  # Each arm's gripper uses separate opening calibration.


def run_policy(stack, session, root, config, services, *, explore, admission=None):
    method, binding = config["method"], config["llm"]
    vla, policy = method["vla"], method["policy"]
    rpent = Path(__file__).resolve().parents[2] / "physical-rsi/RPent"
    sys.path.append(str(rpent))
    root.mkdir(parents=True, exist_ok=True)
    placement = Path(config["output_dir"]) / "vla-placement.json" if config.get("output_dir") else None
    if vla["runtime"] == "openpi" and placement and placement.is_file():
        from .placement import reserve_startup
        with reserve_startup(placement, method["vla_gpu"], root) as gpu:
            infer, chunk_size = start_vla(stack, {**method, "vla_gpu": gpu}, root)
    else:
        infer, chunk_size = start_vla(stack, method, root)
    if admission is not None:
        admission.close()
    home = root / "codex"
    home.mkdir()
    settings = codex_settings()
    os.environ.update(CODEX_HOME=str(home), ROLLOUT_CODEX_STATE_DIR=str(home),
                      ROLLOUT_AUTH_PROFILE="galbot", ROLLOUT_MODEL=binding.get("upstream_model", settings["model"]),
                      ROLLOUT_REASONING_EFFORT=settings["reasoning_effort"])
    from hybrid_rollout.robodojo.settings import PROVIDER
    from hybrid_rollout.robodojo.io import InputError
    from hybrid_rollout.robodojo.skill_auto_infer.cycle import GymEpisode
    teacher_module = method.get("teacher_module", "hybrid_rollout.robodojo.skill_auto_infer.run")
    CodexPolicy = import_module(teacher_module).CodexPolicy

    base_url = services.get("llm", binding["base_url"])
    (home / "config.toml").write_text(
        codex_limits(settings) + f'[model_providers.{json.dumps(PROVIDER)}]\nname = "Physical RSI"\n'
        f'base_url = {json.dumps(base_url)}\nwire_api = "responses"\n'
        f'http_headers = {codex_headers(binding["model"])}\n', encoding="utf-8")

    def predict(observation, prompt):
        return infer(policy_observation(observation, vla["observation"]), prompt)

    max_steps = session.control.call("env.get_env_meta")["max_episode_steps"]
    controls = {"cartesian_delta": cartesian_control, "joint_target": joint_control}
    control = controls[vla["action"].get("type", "cartesian_delta")]
    class CheckedEpisode(GymEpisode):
        def infer_subtask(self, arguments):
            if not isinstance(arguments, dict) or not {"observation_id", "current_intent", "subtask"} <= arguments.keys():
                raise InputError("Pass observation_id, current_intent and subtask to pi05_infer")
            return super().infer_subtask(arguments)

        def execute(self, response=None, **extra):
            # Dispatch expands the tool object with **arguments. Reject an
            # extra wrapper through the normal input-error path before acting.
            if extra:
                raise InputError("Pass only response to gym_execute, without an args wrapper")
            if not isinstance(response, dict) or "decision_id" not in response:
                raise InputError("Use the latest decision_id")
            if response.get("mode") not in ("student", "eef", "edit", "stop"):
                raise InputError("Set mode to student, eef, edit, or stop")
            steps = response.get("steps")
            if (control is joint_control and response["mode"] == "student"
                    and response["decision_id"] == self.prediction_id
                    and type(steps) is int and 1 <= steps <= min(len(self.proposal), self.student_steps)):
                _check_joint_prefix(session, vla["observation"]["arms"], self.proposal[:steps])
            return super().execute(response)

    rollout = CheckedEpisode(session, predict, chunk_size=chunk_size, route=policy["route"],
                             **control(session, vla, max_steps))
    platform_prompt = MethodAdapter.platform_prompt
    if explore:
        platform_prompt += f"\n\n{MethodAdapter.training_prompt}"
    credential = os.environ.pop(TOKEN_ENV, None)
    try:
        teacher = CodexPolicy(rollout.output / "codex_workspace", method.get("codex", "codex"), timeout=1800,
                              toolkit=rollout, platform_prompt=platform_prompt)
    finally:
        if credential is not None:
            os.environ[TOKEN_ENV] = credential
    stack.callback(teacher.close)
    teacher.run(rollout)
    if rollout.phase != "done":
        raise RuntimeError("ESI controller ended before rollout completion")
    task = session.description["task"]
    suite, name = task["suite"], task["task_name"]
    summary = dict(episode_id=session.episode_id, step_id=rollout.tick,
                   success=rollout.observation["task_success"], reason=rollout.reason,
                   control_dt=session.description["action"]["control_period_s"],
                   evaluation_case=dict(benchmark=task["benchmark"], suite=suite, task=name, variant="standard",
                                        case_id=f"{suite}/{name}/{session.seed}", seed=session.seed))
    write_json(session.output / "summary.json", summary)
    write_json(session.output.parent / "policy_identity.json", policy)
    return dict(archive=str(session.output.parent), steps_executed=rollout.tick,
                task_success=summary["success"], checkpoint_sha256=policy["checkpoint_sha256"],
                metrics={**rollout.counters, "native_score": rollout.info.get("task_score")})


def run(request):
    from .robot import RolloutSession

    config = json.loads(Path(request["config"]).read_text(encoding="utf-8"))
    method = config["method"]
    batches = method.get("command_batches")
    task, seed = request["task"], request["seed"]
    automatic = batches is None
    vla = method.get("vla") if automatic else None
    if automatic and vla is None:
        raise ValueError("This benchmark has no Gym VLA binding; set method.command_batches for raw rollout")
    sandbox = config.get("sandbox", {})
    services = sandbox.get("services", {}) if sandbox.get("backend") == "harbor" else {}
    root = Path(request["output_dir"])
    job = request.get("robot_job")
    admission = None
    with ExitStack() as stack:
        client = RobotClient(services.get("robot", config["services"]["robot"]))
        if job is None:
            if automatic and vla["runtime"] == "openpi" and config.get("output_dir"):
                placement = Path(config["output_dir"]) / "vla-placement.json"
                if placement.is_file():
                    from .placement import wait_for_capacity
                    admission = wait_for_capacity(placement, stack)
            control = client.start_control({**control_arguments(task, seed, vla=vla),
                                            "no_videos": not config.get("video", True)})
            stack.callback(close_robot_job, client, control)
        else:
            control = client.bind_control(job)
        session = RolloutSession(control, root / "attempt_0" / "sim", seed,
                                 record_observations=not automatic or job is None,
                                 episode_id=uuid4().hex if automatic else None)
        if automatic:
            result = run_policy(stack, session, root, config, services, explore=request["explore"],
                                admission=admission)
        else:
            result = {"archive": str(session.output.parent), **session.collect(_commands(batches))}
    if automatic and job is None:
        write_json(root / "sample.json", {"attempts": [
            {"archive": result["archive"], "finished_at": utc_now(), "state": "completed"}]})
        write_json(session.output.parent / "component_reset.json",
                   {"all_owned_processes_exited": True, "ports_released": True})
    write_json(request["result_path"], result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args(argv)

    def interrupt(*_):
        raise KeyboardInterrupt("ESI episode cancelled")

    signal.signal(signal.SIGTERM, interrupt)
    request = json.loads(args.request.read_text(encoding="utf-8"))
    try:
        run(request)
    except TimeoutError as error:
        # The job's cleanup in run() must finish before the launcher retries.
        if request.get("explore") and request.get("robot_job") is None:
            from hybrid_rollout.robodojo.account_pool import failure_kind

            if failure_kind(f"{type(error).__name__}: {error}") == "codex_transport_failed":
                traceback.print_exc()
                return CODEX_TIMEOUT_EXIT_CODE
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
