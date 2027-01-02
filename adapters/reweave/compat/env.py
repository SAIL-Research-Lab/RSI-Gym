"""Translate Gym assignments, controls and observations to the two native RPC contracts."""
import json

import numpy as np
from scipy.spatial.transform import Rotation

from adapters.asp.env import EnvRPC, dual_arm_observation
from adapters.runtime.critic_features import critic_fields
from clients.tasks import task_identity

from . import job_arguments
from .vla import libero_observation


def layout(request):
    task, seed = request["task"], request["seed"]
    if task["benchmark"] == "libero-pro":
        from reweave.benchmarks.libero.evaluation import libero_horizon_contract

        limits = libero_horizon_contract(task["suite"])
        return {"suite": task["suite"], "task": int(task["task_id"]), "seed": seed,
                "reset_state_id": seed, "max_episode_steps": limits["max_episode_steps"],
                "wait_steps": limits["wait_steps"]}

    init = task["initialization"]
    layout_set, index = init["layout_overrides"].get(str(seed), (init["layout_seed"], seed))
    return {"task": task["task_name"], "layout_set": layout_set, "layout": index,
            "max_episode_steps": min(task["horizon"], request["method"]["max_episode_steps"]), "wait_steps": 0}


def identity(meta):
    """Select only initialization fields measured by the native transcript."""
    if "layout_set" in meta:
        return f"robodojo:{meta['task']}", {key: meta[key] for key in ("task", "layout_set", "layout")}
    return (f"libero:{meta['suite']}:{meta['task']}",
            {key: meta[key] for key in ("suite", "task", "seed", "reset_state_id")})


def initialization_args(meta):
    _, fields = identity(meta)
    return [arg for key, value in fields.items() for arg in ("--" + key.replace("_", "-"), str(value))]


def validate_receipt(meta, receipt, episode):
    task, fields = identity(meta)
    robot = task.partition(":")[0]
    config = receipt["run_configuration"]
    if config["robot_name"] != robot or any(config[key] != value for key, value in fields.items()):
        raise ValueError("ReWeave transcript does not match the assigned environment")
    if robot == "robodojo":
        cell = json.loads((episode / "result.json").read_bytes())
        if (cell.get("valid") is not True or cell.get("success_source") != "environment.is_success"
                or cell.get("success") is not receipt["official_success"]
                or any(cell.get(key) != value for key, value in fields.items())):
            raise ValueError("RoboDojo result does not match the frozen trial")


def critic_features(history, observation, info, *, reset):
    from reweave.benchmarks.libero.privileged_state import _enrich_temporal_state

    if reset:
        history.clear()
    facts = _enrich_temporal_state(critic_fields(info, observation["task_success"]), history)
    facts.pop("privileged.task.success", None)
    goal = "privileged.task.goal."
    for suffix in ("", "_available"):
        key = goal + "progress" + suffix
        if key in facts:
            facts[goal + "predicate_fraction" + suffix] = facts.pop(key)
    joints = {joint["name"]: joint for joint in info["scene_state"]["joints"]}
    for key, value in list(facts.items()):
        if key.startswith("privileged.joint.") and key.endswith(".name"):
            prefix = key.removesuffix("name")
            facts[prefix + "unit"] = joints[value]["unit"]
            if prefix + "normalized" in facts:
                facts[prefix + "fraction_from_lower_limit"] = facts.pop(prefix + "normalized")
    return facts


class LiberoRPC(EnvRPC):
    """Expose robot sensors to the online policy. Scene facts go only to the critic."""

    def __init__(self, request, meta):
        self.task = request["task"]
        self.meta = meta
        self.capture = request.get("capture", False)
        self.history = {}
        self.obs = None
        super().__init__(request, arguments=job_arguments(self.task))

    def _observe(self, obs, info, *, reset):
        self.obs = obs
        self.renders = {}
        arm = obs["arms"]["primary"]
        self.base = np.asarray(arm["world_from_frame"])
        pose = np.asarray(arm["native_end_effector_pose"])
        self.position, self.quaternion = pose[:3], pose[3:]
        self.fingers = arm["gripper_joint_positions"]
        self.policy = libero_observation(obs["cameras"], pose, self.fingers, self.task["instruction"])
        self.info = {} if self.capture else {
            "critic_evidence": critic_features(self.history, obs, info, reset=reset)}
        return self.policy, self.info

    def reset(self):
        # Native constructor and toolkit both request the same initial state.
        if self.obs is not None:
            if self.obs["step_count"]:
                raise RuntimeError("one Gym trial cannot reset after taking actions")
            return self.policy, self.info
        # Bundle capture only reads the scene. V000 owns the one reset and all wait steps.
        obs, info = (self.control.call("env.raw_obs"), {}) if self.capture else super().reset()
        if obs["step_count"] != 0:
            raise ValueError("expected an unstepped LIBERO scene")
        return self._observe(obs, info, reset=True)

    def step(self, action):
        if self.capture:
            raise RuntimeError("bundle capture must not consume Gym steps")
        command = np.asarray(action, dtype=np.float64)
        if command.shape != (7,) or not np.all(np.isfinite(command)):
            raise ValueError("expected a finite 7D LIBERO control command")
        obs, reward, terminated, truncated, info = self.control.call("env.step_native", np.clip(command, -1, 1))
        if obs["step_count"] != self.obs["step_count"] + 1:
            raise RuntimeError("Gym did not acknowledge exactly one control step")
        policy, evidence = self._observe(obs, info, reset=False)
        success = bool(obs["task_success"])
        stop = terminated or truncated or obs["step_count"] >= self.meta["max_episode_steps"]
        return policy, reward, success, bool(stop and not success), evidence

    def camera(self, camera_name, height, width):
        camera = self.obs["cameras"][camera_name]
        if camera["rgb"].shape[:2] == (height, width):
            return camera
        key = camera_name, height, width
        if key not in self.renders:
            self.renders[key] = self.control.call("env.render_camera", *key)
        return self.renders[key]

    def call(self, method, args=(), kwargs=None, *, timeout_s=None):
        if method == "env.get_env_meta":
            actual = self.control.call(method)
            if (any(actual[key] != value for key, value in task_identity(self.task).items())
                    or actual["seed"] != self.meta["seed"]):
                raise ValueError("Gym job does not match the assigned LIBERO task and seed")
            if actual["max_episode_steps"] < self.meta["max_episode_steps"]:
                raise ValueError("Gym horizon is shorter than the ReWeave action budget")
            return self.meta
        if method == "env.reset":
            return self.reset()
        if method == "env.step":
            return self.step(*args)
        if method == "env.get_task_language":
            return self.task["instruction"]
        if method == "env.get_cartesian_control_spec":
            controller = self.control.call("env.describe")["action"]["parameters"]["controller"]
            spec = {key: np.broadcast_to(controller[key], (6,)).tolist()
                    for key in ("input_min", "input_max", "output_min", "output_max")}
            return {**spec, "world_from_control": np.eye(3).tolist()}
        if method == "env.raw_obs":
            raw = {"robot0_eef_pos": self.position, "robot0_eef_quat": self.quaternion,
                   "robot0_gripper_qpos": self.fingers}
            # The upstream tool flips rows once. Gym already returns metric depth.
            for name, camera in self.obs["cameras"].items():
                raw[name + "_image"] = camera["rgb"][::-1]
                raw[name + "_depth"] = camera["depth"][::-1]
            return raw
        if method in ("env.render_camera", "env.get_camera_meta"):
            options = dict(kwargs or {})
            depth = options.pop("depth", False)
            camera = self.camera(**options)
            if method == "env.render_camera":
                rgb = camera["rgb"][::-1]
                return (rgb, camera["depth"][::-1]) if depth else rgb
            pose = np.asarray(camera["pose"])
            local = np.eye(4)
            local[:3, :3] = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
            local[:3, 3] = pose[:3]
            return {"intrinsic_K": camera["intrinsics"].tolist(),
                    "extrinsic_cam2world": (self.base @ local).tolist()}
        if method == "env.close":
            return None
        raise ValueError(f"unsupported ReWeave LIBERO operation: {method}")


class RoboDojoRPC(EnvRPC):
    """Bind a Gym control while keeping ReWeave snapshot identifiers local."""

    arms = {"left": "primary", "right": "secondary"}
    _reads = {"retain_observation", "read_sensor_snapshot", "read_rgb", "back_project_ref",
              "segment_ref", "locate_ref", "predict_ref"}
    _planning = {"env.solve_ik_pose", "env.plan_position_path", "env.plan_joint_path", "env.plan_pose_path"}

    def __init__(self, request, snapshots):
        self.snapshots = snapshots
        self.identity = {**task_identity(request["task"]), "seed": request["seed"]}
        self.capture = request.get("capture", False)
        self.success = None
        super().__init__(request, arguments=job_arguments(request["task"]))

    def _publish(self, raw):
        obs = dual_arm_observation(raw, self.arms, self.instruction)
        for side, arm in self.arms.items():
            # Keep the measured aperture independent of the gripper target.
            obs["state"][f"{side}_gripper_measured_opening"] = raw["arms"][arm]["gripper_position"]
        self.success = bool(raw["task_success"])
        return self.snapshots.publish(obs, raw["step_count"])

    def call(self, method, args=(), kwargs=None, *, timeout_s=None):
        if method == "env.get_env_meta":
            meta = self.control.call(method)
            if any(meta[key] != value for key, value in self.identity.items()):
                raise ValueError("Gym job belongs to a different task or seed")
            self.step_limit = meta["max_episode_steps"]
            task = self.control.call("env.describe")["task"]
            init = task["initialization"]
            return {"task": task["task_name"], "layout_set": init["layout_seed"], "layout": init["layout_id"],
                    "env_cfg_type": task["env_configuration"], "num_envs": 1, "device_id": 0,
                    "max_episode_steps": self.step_limit, "observation_transport": "server_snapshot"}
        if method == "env.reset":
            if self.capture:
                raw = self.control.call("env.raw_obs")
                if raw["step_count"] != 0:
                    raise ValueError("initial Harness capture requires an untouched Gym scene")
            else:
                raw, _ = self.reset()
            self.instruction = self.control.call("env.get_task_language")
            return self._publish(raw)
        if method == "env.get_task_language":
            return self.instruction
        if method == "env.is_success":
            return self.success
        if method == "env.get_obs":
            return self.snapshots.compact()
        if method in self._planning:
            options = dict(kwargs)
            side = options["arm"]
            options["arm"] = self.arms[side]
            result = self.control.call(method, **options)
            if result["status"] == "Success" and method != "env.solve_ik_pose":
                return {**result, "arm": side, "linear_axis": options.get("linear_axis")}
            return result
        if method in {"env.step", "env.step_trajectory"}:
            if method == "env.step_trajectory":
                # Use Gym's metered step for one window. Zero holds the previous gripper target.
                window = dict(kwargs)
                window["arm"] = self.arms[window["arm"]]
                grip = window.pop("gripper")
                if grip:
                    window["gripper_opening"] = 0.0 if grip > 0 else 1.0
                args = ({"trajectory": window},)
            # Invalidate before I/O. Never replay a command after an ambiguous ACK.
            self.snapshots.invalidate()
            raw, reward, terminated, truncated, info = self.control.call("env.step", *args)
            snapshot = self._publish(raw)
            error = info.get("environment_error")
            if truncated and raw["step_count"] < self.step_limit:
                error = error or "Gym truncated the episode before its configured step limit"
            return snapshot, reward, bool(terminated or self.success), {
                **{key: info[key] for key in ("trajectory_substeps", "trajectory_dt_s") if key in info},
                "status": {"step": raw["step_count"], "step_limit": self.step_limit},
                "environment_error": error}
        if method == "env.close":
            return  # The enclosing context owns training jobs. Evaluation jobs belong to Gym.
        if method.startswith("env.") and method[4:] in self._reads:
            return getattr(self.snapshots, method[4:])(**(kwargs or {}))
        raise NotImplementedError(f"unsupported ReWeave operation: {method}")
