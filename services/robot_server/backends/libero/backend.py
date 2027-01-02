"""Thin task/reset/control wrapper over the original LIBERO environment."""
from functools import cached_property
from pathlib import Path
from xml.etree import ElementTree

from ..base import controller_action, meter_environment, metered_reset
from ..mujoco import MuJoCoBenchmarkWrapper, pose7
from .scene import scene_state
import numpy as np
from gymnasium import spaces
from robosuite.controllers import load_controller_config

_CONTROLLERS = {"joint_position": "JOINT_POSITION", "ee_delta": "OSC_POSE"}


def _reserve_offscreen(xml, size):
    """Allocate a large enough render buffer at reset, before the first high-res view."""
    root = ElementTree.fromstring(xml)
    visual = root.find("visual")
    if visual is None:
        visual = ElementTree.SubElement(root, "visual")
    settings = visual.find("global")
    if settings is None:
        settings = ElementTree.SubElement(visual, "global")
    for key in ("offwidth", "offheight"):
        settings.set(key, str(max(size, int(settings.get(key, 0)))))
    return ElementTree.tostring(root, encoding="unicode")


def _bddl_expression(value):
    return "(" + " ".join(map(_bddl_expression, value)) + ")" if isinstance(value, list) else value


class LiberoProWrapper(MuJoCoBenchmarkWrapper):
    embodiment = "libero"
    robot_model = "panda"
    base_frame = "robot_base"
    joint_names = {"primary": tuple(f"robot0_joint{i}" for i in range(1, 8))}
    end_effector_links = {"primary": "panda_hand"}

    @property
    def environment_instructions(self):
        return (
            "LIBERO-Pro: primary has seven joints; calibrated RGB-D cameras are agentview and robot0_eye_in_hand. "
            "Public arm and camera poses use robot_base. Do not assume the world frame from native "
            "examples; express motion targets in the frame required by the current tool.\n"
            "CaP programs only: read the goal via get_task_context().language and public metadata via "
            "libero.get_task_metadata() / libero.get_controller_metadata(). Joint targets are absolute "
            "radians: ArmCommand('joint_position', joints, embodiment='libero'); the adapter converts "
            "them to native controller inputs. CaP grippers use 0=closed, 1=open; prefer open_gripper() "
            "/ close_gripper(). For hand-built trajectories use dt_s=0.05, measured joint names, "
            "the full measured expected_start state and embodiment='libero'."
        )

    def runtime_env(self):
        env = super().runtime_env()
        if env.get("LIBERO_CONFIG_PATH"):
            env["LIBERO_CONFIG_PATH"] = str(Path(env["LIBERO_CONFIG_PATH"]).expanduser().resolve())
        return env

    def get_task(self, suite, task_name):
        names = self._registry._get_suite(suite).get_task_names()
        try:
            task = names.index(task_name)
        except ValueError as exc:
            raise ValueError(f"unknown libero-pro task: {suite}/{task_name}") from exc
        return self._registry.resolve(suite, task)

    @cached_property
    def _registry(self):
        from cap_harness.libero.registry import LiberoSuiteRegistry
        return LiberoSuiteRegistry()

    def warm(self):
        from libero.envs import OffScreenRenderEnv  # noqa: F401

    def environment_key(self, task, spec):
        # The offscreen size is fixed when MuJoCo creates the rendering context.
        return (*super().environment_key(task, spec), spec.benchmark_options.get("render_size"))

    def create_environment(self, task, spec):
        from libero.envs import OffScreenRenderEnv

        size = spec.benchmark_options.get("render_size")
        self.task, self.spec = task, spec
        self.control_frequency = 20.0
        self.control_period_s = 1.0 / self.control_frequency
        try:
            controller = _CONTROLLERS[spec.control_mode]
        except KeyError as exc:
            raise ValueError(f"unsupported LIBERO control mode: {spec.control_mode}") from exc
        self.controller_config = load_controller_config(default_controller=controller)
        self.arms = ("primary",)
        self.camera_names = ("agentview", "robot0_eye_in_hand")
        self.action_parameters = {"controller": self.controller_config, "gripper": "-1=open, +1=close"}
        self.native_env = meter_environment(OffScreenRenderEnv(
            bddl_file_name=str(task.bddl_path), camera_depths=True,
            camera_heights=spec.camera_height, camera_widths=spec.camera_width,
            camera_names=list(self.camera_names), control_freq=self.control_frequency,
            controller=controller, horizon=spec.max_steps))
        if size is not None:
            # Only this instance's hard resets are affected. Never patch robosuite globally.
            env = self.native_env.env
            previous = getattr(env, "_xml_processor", None)
            env.set_xml_processor(lambda xml: _reserve_offscreen(previous(xml) if previous else xml, size))
        low, high = self.native_env.env.action_spec
        self.action_space = spaces.Box(np.asarray(low), np.asarray(high), dtype=np.float64)
        self.action_parameters.update(arm_action_dimensions=(len(low),), controllable_gripper_arms=self.arms)
        if spec.control_mode == "joint_position":
            from cap_harness.libero.codec import LiberoActionCodec

            self.action_parameters.update(encoding="scaled_joint_delta", gripper_holds_intermediate=False)
            self._joint_codec = LiberoActionCodec(control_frequency=self.control_frequency,
                action_spec=(self.action_space.low, self.action_space.high))
        return self.native_env

    def reset(self, *, seed, options=None):
        self.seed = seed
        mode = (options or {}).get("init_mode", self.spec.init_mode)
        if mode not in {"saved", "seeded"}:
            raise ValueError(f"unsupported LIBERO init_mode: {mode}")
        self.init_state_index = None
        if mode == "saved":
            states = list(self.registry.get_init_states(self.task))
            if not states:
                raise ValueError("saved initialization requires saved states")
            self.init_state_index = seed
        benchmark_options = self.spec.benchmark_options
        settle_steps = benchmark_options.get("settle_steps", 0)
        gripper_mode = benchmark_options.get("settle_gripper_mode", "hold")
        if gripper_mode not in ("hold", "open"):
            raise ValueError(f"unsupported settle_gripper_mode: {gripper_mode}")
        extra_steps = settle_steps if benchmark_options.get("exclude_settle_from_horizon") else 0
        self.native_env.env.horizon = self.spec.max_steps + extra_steps
        with metered_reset():
            self.native_env.seed(seed)
            self.raw_observation = self.native_env.reset()
            if self.init_state_index is not None:
                raw = self.native_env.set_init_state(states[self.init_state_index])
                if raw is not None:
                    self.raw_observation = raw
            for _ in range(settle_steps):
                action = np.zeros(self.action_space.shape, dtype=self.action_space.dtype)
                action[-1] = -1.0
                if gripper_mode == "hold":
                    opening = np.clip(self.raw_observation["robot0_gripper_qpos"][0] / 0.04, 0, 1)
                    action[-1] = 1.0 - 2.0 * opening
                self.raw_observation, _, _, _ = self.native_env.step(
                    np.clip(action, self.action_space.low, self.action_space.high))
        observation, info = self._reset_result(init_state_index=self.init_state_index)
        if self.spec.benchmark_options.get("include_contacts") is True:
            info.update(contact_scope="all_body_pairs", contacts=self._contact_pairs())
        return observation, self._scene_info(info)

    def encode_joints(self, joint_targets, gripper_targets, *, current_joints):
        return self._joint_codec.encode_joint_targets(joint_targets, gripper_targets, current_joints=current_joints)

    def step(self, action):
        self.raw_observation, reward, done, info = self.native_env.step(controller_action(action, self.action_space))
        self.terminated, self.truncated = bool(done), False
        info = dict(info)
        if self.spec.benchmark_options.get("include_contacts") is True:
            info["contacts"] = self._contact_pairs()
        return self.observe(), float(reward), self.terminated, self.truncated, self._scene_info(info)

    def _scene_info(self, info):
        options = self.spec.benchmark_options
        include_state = options.get("include_scene_state") is True
        if include_state or options.get("include_scene_objects") is True:
            info["scene_objects"] = self._scene_objects()
        if include_state:
            info["scene_state"] = scene_state(self.native_env.env, info["scene_objects"])
        return info

    def _scene_objects(self):
        """Snapshot the world poses of the task's objects and fixtures."""
        env = self.native_env.env
        return [
            {"name": name, "body": env.sim.model.body_id2name(body), "frame": "world",
             "position": env.sim.data.body_xpos[body].tolist(),
             "quaternion_wxyz": env.sim.data.body_xquat[body].tolist()}
            for name, body in env.obj_body_id.items()
        ]

    def _contact_pairs(self):
        sim = self.native_env.sim
        pairs = set()
        for index in range(sim.data.ncon):
            contact = sim.data.contact[index]
            if contact.efc_address >= 0:
                bodies = sorted(int(sim.model.geom_bodyid[geom]) for geom in (contact.geom1, contact.geom2))
                pairs.add(tuple(bodies))
        return [
            {"body_a": sim.model.body_id2name(first) or f"body:{first}",
             "body_b": sim.model.body_id2name(second) or f"body:{second}"}
            for first, second in sorted(pairs)
        ]

    def _robot_state(self, base_from_world):
        from transforms3d.quaternions import quat2mat

        raw = self.raw_observation
        world_from_eef = np.eye(4)
        world_from_eef[:3, :3] = quat2mat(np.asarray(raw["robot0_eef_quat"])[[3, 0, 1, 2]])
        world_from_eef[:3, 3] = raw["robot0_eef_pos"]
        state = {"joint_positions": np.asarray(raw["robot0_joint_pos"], dtype=np.float64),
                 "eef_pose": pose7(base_from_world @ world_from_eef),
                 "gripper_joint_positions": np.asarray(raw["robot0_gripper_qpos"], dtype=np.float64),
                 "gripper_position": float(np.clip(raw["robot0_gripper_qpos"][0] / 0.04, 0, 1))}
        if "robot0_joint_vel" in raw:
            state["joint_velocities"] = np.asarray(raw["robot0_joint_vel"], dtype=np.float64)
        if self.spec.benchmark_options.get("include_native_eef_pose"):
            # World XYZ + XYZW. Going through a rotation matrix loses the original
            # sign of the quaternion, which matters for LIBERO's axis-angle encoding.
            state["native_end_effector_pose"] = np.concatenate(
                (raw["robot0_eef_pos"], raw["robot0_eef_quat"]))
        return {"primary": state}

    def feedback(self, task, *, environment=None):
        feedback = super().feedback(task, environment=environment)
        feedback["task"].update(init_state_count=task.init_state_count,
            embodiment=self.embodiment, variant="pro", control_modes=list(_CONTROLLERS),
            camera_names=["agentview", "robot0_eye_in_hand"],
            initialization={"modes": ["saved", "seeded"], "default": "saved",
                "saved_state_index": "seed", "seeded_uses_saved_state": False})
        if environment is None:
            from bddl.parsing import scan_tokens

            forms = scan_tokens(filename=task.bddl_path)
            goal = next((form[1] for form in forms if isinstance(form, list)
                         and len(form) > 1 and form[0] == ":goal"), None)
            if goal is not None:
                feedback["task"]["goal"] = _bddl_expression(goal)
        else:
            feedback["task"]["object_names"] = sorted(key[:-4] for key in self.raw_observation
                if key.endswith("_pos") and "robot0" not in key and "to_robot" not in key)
        return feedback
