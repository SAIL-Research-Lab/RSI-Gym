"""AsP environment operations over public Episode sensors and actions."""
from dataclasses import asdict
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation


def prepare_tools(episode, *, cartesian_ik=None):
    """Prepare the interactive operations and their registry for this Episode."""
    return RobotTools(episode, cartesian_ik=cartesian_ik), dict


def _panda_ik(episode):
    """Use the Panda IK provider with the arm frames declared by the environment."""
    from cap_harness.contracts import Pose, RobotState
    from cap_harness.providers.pyroki.client import PyRokiProvider
    from services.tooling.providers import build_services

    provider = build_services({"pyroki": PyRokiProvider})["pyroki"]
    sensors = episode.env.observation_spec()

    def solve(arm, target, seed, observation):
        binding = sensors.arms[arm]
        mount = observation[binding["base_transform"]]
        local_from_frame = Rotation.from_matrix(mount[:3, :3].T)
        frame = f"{arm}_base"

        def local_pose(position, quaternion):
            orientation = local_from_frame * Rotation.from_quat(quaternion[[1, 2, 3, 0]])
            return Pose(local_from_frame.apply(position - mount[:3, 3]),
                        orientation.as_quat()[[3, 0, 1, 2]], frame)

        measured = local_pose(observation[binding["eef_position"]],
                              observation[binding["eef_quaternion"]])
        velocity = observation.get(binding.get("joint_velocities"), np.zeros_like(seed))
        opening = np.asarray(observation.get(binding.get("gripper_position"), 1.0)).item()
        state = RobotState(joint_positions={arm: seed}, joint_velocities={arm: velocity},
                           end_effector_poses={arm: measured}, gripper_positions={arm: opening},
                           joint_names={arm: binding["joint_names"]}, base_frame=frame,
                           embodiment=sensors.robot["embodiment"])
        result = provider.solve_ik(local_pose(target[:3], target[3:]), state, arm=arm)
        if not result.ok:
            raise ValueError(f"IK failed for {arm}: {result.error.message}")
        return result.joint_positions

    return solve


class RobotTools:
    """Read declared sensors and translate physical commands into controller inputs."""

    def __init__(self, episode, *, cartesian_ik=None):
        self.episode = episode
        self.cartesian_ik = cartesian_ik
        self.panda_ik = None
        self.sensors = episode.env.observation_spec()
        self.actions = episode.env.action_spec()
        feedback = episode.wrapper.feedback(episode.spec.task, environment=episode.env)
        self.task = feedback["task"]
        # Retry resets create fresh tools; only step advances this episode.
        self.success = feedback["environment"]["task_success"]

    def register_tools(self, registry):
        """Bind the environment operations used by the control worker."""
        for name in ("get_env_meta", "get_task_language", "describe", "raw_obs",
                     "reset", "step", "render_camera", "get_camera_meta", "forward_kinematics"):
            registry[f"env.{name}"] = getattr(self, name)
        if self.actions.control_mode == "ee_delta":
            registry["env.step_native"] = self.step_native
        for name in ("plan_arm_path", "solve_ik_pose", "plan_position_path", "plan_pose_path", "plan_joint_path"):
            if planner := getattr(self.episode.wrapper, name, None):
                registry[f"env.{name}"] = planner

    def get_env_meta(self):
        return {**{key: self.task[key] for key in ("benchmark", "suite", "task_name")},
                "seed": self.episode.spec.seed, "max_episode_steps": self.episode.spec.max_steps}

    def describe(self):
        from services.robot_server.backends.base import BenchmarkWrapper

        return {"task": self.task, "observation": asdict(self.sensors), "action": asdict(self.actions),
                "camera_rendering": type(self.episode.wrapper).render_camera is not BenchmarkWrapper.render_camera}

    def get_task_language(self):
        return self.task["instruction"]

    def _arm(self, binding, observation):
        result = {"frame": binding["pose_frame"]}
        if result["frame"] != "world" and "world_from_base" in self.sensors.robot:
            result["world_from_frame"] = np.asarray(observation[self.sensors.robot["world_from_base"]])
        for field in ("joint_positions", "joint_velocities", "gripper_position", "gripper_joint_positions",
                      "native_base_pose", "native_end_effector_pose", "native_gripper_command"):
            if field in binding:
                result[field] = np.asarray(observation[binding[field]])
        if "eef_position" in binding:
            result["position"] = np.asarray(observation[binding["eef_position"]])
            quaternion = np.asarray(observation[binding["eef_quaternion"]])
            rotation = Rotation.from_quat(quaternion[[1, 2, 3, 0]])
            result.update(quaternion=rotation.as_quat(), rotation_vector=rotation.as_rotvec())
        return result

    def _observation(self, observation):
        state = self.episode.state
        remaining_s = -1 if state.deadline is None else max(0.0, round(state.deadline - monotonic(), 1))
        return {
            "arms": {name: self._arm(binding, observation) for name, binding in self.sensors.arms.items()},
            "cameras": {name: {**{field: observation[binding[field]] for field in
                ("rgb", "depth", "intrinsics", "pose", "world_from_camera") if field in binding},
                "frame": binding["pose_frame"]}
                for name, binding in self.sensors.cameras.items()},
            "task_success": self.success, "terminated": state.terminated,
            "truncated": state.truncated, "step_count": state.step_count,
            "episode_time_remaining_s": remaining_s}

    def raw_obs(self):
        return self._observation(self.episode.env.observe())

    def reset(self):
        # Episode construction and retry resets remain owned by the worker.
        return self.raw_obs(), self.episode.info

    @staticmethod
    def _vector(values, shape, name):
        vector = np.asarray(values, dtype=float)
        if vector.shape != shape or not np.isfinite(vector).all():
            raise ValueError(f"{name} must be finite and have shape {shape}")
        return vector

    def _cartesian_target(self, arm, command, current, observation):
        binding = self.sensors.arms[arm]
        if command["type"] == "cartesian_target":
            position = self._vector(command["position"], (3,), "position")
            quaternion = self._vector(command["quaternion"], (4,), "quaternion")
            current_quaternion = np.asarray(observation[binding["eef_quaternion"]])
            orientation = Rotation.from_quat(current_quaternion[[1, 2, 3, 0]])
            translation = position - observation[binding["eef_position"]]
            rotation = (Rotation.from_quat(quaternion) * orientation.inv()).as_rotvec()
        else:
            translation = self._vector(command["translation"], (3,), "translation")
            rotation = self._vector(command["rotation"], (3,), "rotation")
        if not translation.any() and not rotation.any():
            return current
        if self.cartesian_ik is not None:
            return self.cartesian_ik(arm, translation, rotation, observation)
        if self.panda_ik is None:
            self.panda_ik = _panda_ik(self.episode)
        quaternion = np.asarray(observation[binding["eef_quaternion"]])
        orientation = Rotation.from_rotvec(rotation) * Rotation.from_quat(quaternion[[1, 2, 3, 0]])
        target = np.r_[observation[binding["eef_position"]] + translation, orientation.as_quat()[[3, 0, 1, 2]]]
        return self.panda_ik(arm, target, current, observation)

    def step(self, commands):
        """Execute one step of arm commands or an advertised native controller action."""
        episode = self.episode
        if episode.state.terminated or episode.state.truncated or self.success:
            raise ValueError("reset the episode before executing more actions")
        if isinstance(commands, dict):
            if not self.actions.parameters.get("native_action_types"):
                raise ValueError("native actions are unavailable for this episode")
            transition = episode.env.step(commands)
        else:
            transition = self._step_arms(commands)
        return self._step_result(transition)

    def _step_arms(self, commands):
        episode = self.episode
        if not isinstance(commands, list) or not commands:
            raise ValueError("step requires a nonempty list of arm commands")

        observation = episode.env.observe()
        arms = self.actions.arms
        gripper_arms = self.actions.parameters["controllable_gripper_arms"]
        joints, grippers = {}, {}
        addressed = set()
        for command in commands:
            if not isinstance(command, dict):
                raise ValueError("an arm command must be a mapping")
            arm = command.get("arm")
            if arm is None and len(arms) == 1:
                arm = arms[0]
            if arm not in arms or arm in addressed:
                raise ValueError(f"step requires distinct, available arms, got {arm!r}")
            addressed.add(arm)
            kind = command["type"]
            current = np.asarray(observation[self.sensors.arms[arm]["joint_positions"]])
            if kind == "joint_target":
                joints[arm] = self._vector(command["joint_target"], current.shape, "joint_target")
            elif kind in {"cartesian_delta", "cartesian_target"}:
                joints[arm] = self._cartesian_target(arm, command, current, observation)
            else:
                raise ValueError(f"unknown arm command type: {kind!r}")

            if (opening := command.get("gripper_opening")) is not None:
                opening = float(opening)
                if arm not in gripper_arms or not 0.0 <= opening <= 1.0:
                    raise ValueError(f"gripper_opening requires a controllable gripper on {arm!r} and a value in [0, 1]")
                grippers[arm] = opening

        return episode.env.step_joints(joints, grippers, observation=observation)

    def step_native(self, action):
        """Execute one end-effector delta directly in controller space."""
        if self.success:
            raise ValueError("reset the episode before executing more actions")
        return self._step_result(self.episode.env.step(action))

    def _step_result(self, transition):
        observation, reward, terminated, truncated, info = transition
        self.success = not self.episode.state.limit_reached and self.episode.wrapper.check_success()
        return self._observation(observation), reward, terminated, truncated, {**info, "task_success": self.success}

    def forward_kinematics(self, arm, joint_targets):
        solve = getattr(self.episode.wrapper.native_env, "forward_kinematics", None)
        if solve is None:
            raise ValueError("forward kinematics is unavailable for this benchmark")
        return solve(arm, joint_targets)

    def render_camera(self, camera_name, height=1024, width=1024):
        if any(type(value) is not int or not 1 <= value <= 2048 for value in (height, width)):
            raise ValueError("camera dimensions must be integers between 1 and 2048")
        camera = self.episode.wrapper.render_camera(camera_name, height=height, width=width)
        return {**camera, "frame": self.sensors.cameras[camera_name]["pose_frame"]}

    def get_camera_meta(self, camera_name, height=None, width=None):
        camera = self.raw_obs()["cameras"][camera_name]
        actual_height, actual_width = camera["rgb"].shape[:2]
        height, width = height or actual_height, width or actual_width
        if (height, width) != (actual_height, actual_width):
            camera = self.render_camera(camera_name, height, width)
        return {key: camera[key] for key in ("intrinsics", "pose", "frame")}
