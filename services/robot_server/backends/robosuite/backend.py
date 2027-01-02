"""Thin task/reset/control wrapper over original robosuite environments."""
from functools import cached_property

from ..base import controller_action, meter_environment
from ..mujoco import MuJoCoBenchmarkWrapper, pose7, transform

_CONTROLLERS = {"joint_position": "JOINT_POSITION", "ee_delta": "OSC_POSE"}


class RobosuiteWrapper(MuJoCoBenchmarkWrapper):
    embodiment = "robosuite"
    base_frame = "robot0_base"

    @property
    def environment_instructions(self):
        return (
            "Robosuite: arm count and camera configuration vary by task; use the current environment "
            "description instead of assuming LIBERO's single-arm setup. Public arm and camera poses "
            "use robot0_base. In dual-arm tasks, distinguish the target arm and its state.\n"
            "CaP programs only: use robosuite.get_task_metadata() / robosuite.get_controller_metadata() "
            "for arm names, cameras, controllable grippers and limits; do not send gripper commands "
            "to fixed-tool arms. Joint targets are absolute radians, converted by the adapter to native "
            "controller inputs. Use embodiment='robosuite' for constructed commands/trajectories. "
            "CaP grippers use 0=closed, 1=open; prefer open_gripper() / close_gripper(). Hand-built "
            "trajectories require dt_s=0.05, measured joint names and the full measured expected_start "
            "state. Synchronized trajectories must name every controlled arm with equal waypoint counts."
        )

    def get_task(self, suite, task_name):
        task = self._registry.resolve(suite)
        if task_name != task.task_name:
            raise ValueError(f"unknown robosuite task: {suite}/{task_name}")
        return task

    @cached_property
    def _registry(self):
        from cap_harness.robosuite.registry import RobosuiteTaskRegistry
        return RobosuiteTaskRegistry()

    def environment_key(self, task, spec):
        # Construction seeds the legacy global RNG; reset alone cannot reproduce that state.
        return None

    def create_environment(self, task, spec):
        import robosuite
        import numpy as np
        from gymnasium import spaces
        from robosuite.controllers import load_controller_config

        if spec.init_mode != "saved":
            raise ValueError(f"unsupported robosuite init_mode: {spec.init_mode}")
        self.task, self.spec = task, spec
        self.control_frequency = 20.0
        self.control_period_s = 1.0 / self.control_frequency
        try:
            controller = _CONTROLLERS[spec.control_mode]
        except KeyError as exc:
            raise ValueError(f"unsupported robosuite control mode: {spec.control_mode}") from exc
        self.controller_config = load_controller_config(default_controller=controller)
        self.arms = tuple(task.arms)
        self.robot_model = "panda" if len(self.arms) == 1 else "dual_panda"
        self.joint_names = {arm: tuple(f"panda_joint{i}" + ("_2" if index else "") for i in range(1, 8))
                            for index, arm in enumerate(self.arms)}
        self.end_effector_links = {arm: "panda_hand" + ("_2" if index else "")
                                   for index, arm in enumerate(self.arms)}
        self.camera_names = tuple(task.camera_names)
        arguments = {"robots": list(task.robots), "controller_configs": self.controller_config,
            "initialization_noise": None, "has_renderer": False, "has_offscreen_renderer": True,
            "use_camera_obs": True, "use_object_obs": True, "camera_names": list(task.camera_names),
            "camera_heights": spec.camera_height, "camera_widths": spec.camera_width,
            "camera_depths": True, "control_freq": self.control_frequency,
            "horizon": spec.max_steps, "ignore_done": False, "reward_shaping": True}
        if task.env_configuration is not None:
            arguments["env_configuration"] = task.env_configuration
        # Native construction may consume the legacy RNG before explicit reset.
        np.random.seed(spec.seed)
        if task.task_name == "cube_restack":
            from cap_harness.robosuite.environments import CubeRestack
            native = CubeRestack(**arguments)
        else:
            native = robosuite.make(task.environment, **arguments)
        self.native_env = meter_environment(native)
        self.action_parameters = {"controller": self.controller_config, "gripper": "-1=open, +1=close",
            "arm_action_dimensions": tuple(robot.action_dim for robot in native.robots),
            "controllable_gripper_arms": tuple(arm for arm, robot in zip(self.arms, native.robots, strict=True)
                                              if robot.gripper.dof)}
        low, high = native.action_spec
        self.action_space = spaces.Box(np.asarray(low), np.asarray(high), dtype=np.float64)
        if spec.control_mode == "joint_position":
            from cap_harness.robosuite.codec import RobosuiteActionCodec

            self.action_parameters.update(encoding="scaled_joint_delta", gripper_holds_intermediate=False)
            self._joint_codec = RobosuiteActionCodec(self.arms, control_frequency=self.control_frequency,
                action_spec=(self.action_space.low, self.action_space.high),
                arm_action_dimensions=self.action_parameters["arm_action_dimensions"])
        return self.native_env

    def encode_joints(self, joint_targets, gripper_targets, *, current_joints):
        return self._joint_codec.encode_joint_targets(joint_targets, gripper_targets, current_joints=current_joints)

    def step(self, action):
        action = controller_action(action, self.action_space)
        self.raw_observation, reward, done, info = self.native_env.step(action)
        self.terminated = bool(done and self.check_success())
        self.truncated = bool(done and not self.terminated)
        return self.observe(), float(reward), self.terminated, self.truncated, dict(info)

    def _robot_state(self, base_from_world):
        import numpy as np

        states, env = {}, self.native_env
        for arm, robot in zip(self.arms, env.robots, strict=True):
            state = {"joint_positions": np.asarray(robot._joint_positions, dtype=np.float64),
                     "joint_velocities": np.asarray(robot._joint_velocities, dtype=np.float64),
                     "eef_pose": pose7(base_from_world @ transform(env.sim, "site",
                                                                  robot.gripper.important_sites["grip_site"]))}
            if robot.gripper.dof:
                opening = env.sim.data.qpos[robot._ref_gripper_joint_pos_indexes]
                state["gripper_position"] = float(np.clip(opening[0] / 0.04, 0, 1))
            states[arm] = state
        return states

    def feedback(self, task, *, environment=None):
        feedback = super().feedback(task, environment=environment)
        feedback["task"].update(environment=task.environment, robots=list(task.robots),
            arms=list(task.arms), camera_names=list(task.camera_names),
            env_configuration=task.env_configuration, horizon=task.horizon,
            initialization={"modes": ["saved"], "default": "saved",
                            "strategy": "seeded", "saved_state_index": None})
        return feedback

    def check_success(self):
        return self.native_env._check_success()
