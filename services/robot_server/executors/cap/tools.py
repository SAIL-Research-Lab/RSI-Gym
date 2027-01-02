"""Robot tools called by CaP programs: observations, actions, trajectories, grippers and native IK."""
from collections.abc import Mapping

import numpy as np

from cap_harness.artifacts import ToolTrace, TracedProvider
from cap_harness.contracts import (
    ArmCommand, CameraObservation, ExecutionResult, IKResult, Observation, Pose,
    RobotAction, RobotPlanningContext, RobotState, StepResult,
    SynchronizedTrajectory, TaskContext, Trajectory, register_embodiment,
)
from cap_harness.errors import ApiError, ErrorCode
from cap_harness.geometry import matrix_to_quaternion_wxyz

from services.robot_server.type import StepLimitReached


_METADATA_TOOLS = ("get_task_metadata", "get_controller_metadata")


class _EpisodeTrace(ToolTrace):
    """Use ASPIRE's spans and overlays in the platform-owned episode directory."""

    def __init__(self, adapter):
        recording = adapter.episode.recording
        super().__init__(recording.root, recording.serializer, recording.timing, adapter.control_frequency)
        self.adapter = adapter
        self.tool_index = 0

    @property
    def step_count(self):
        return self.adapter.episode.state.step_count

    @property
    def last_observation(self):
        return self.adapter.last_observation

    def keyframe(self, label):
        episode = self.adapter.episode
        episode.recording.keyframe(episode, label, tool_index=self.tool_index)


def prepare_tools(episode, *, control, services, configure):
    """Prepare the CaP API and its registry with the benchmark's public extensions."""
    from cap_harness.api import CapApi
    from cap_harness.providers.curobo.client import CuRoboProvider
    from cap_harness.providers.graspnet.client import ContactGraspNetProvider
    from cap_harness.providers.pyroki.client import PyRokiProvider
    from cap_harness.providers.sam3.client import Sam3Provider
    from cap_harness.registry import ToolRegistry, register_public_extensions
    from services.tooling.providers import build_services

    robot_tools = RobotTools(episode, control=control)
    providers = build_services({"sam3": Sam3Provider, "graspnet": ContactGraspNetProvider,
                                "pyroki": PyRokiProvider, "curobo": CuRoboProvider}, names=services)
    options = configure(robot_tools, providers)
    options.setdefault("grasp_providers", {"contact-graspnet": providers["graspnet"]})
    # Wrap the configured providers so benchmark-specific IK and planners are traced too.
    trace = _EpisodeTrace(robot_tools)
    for group in ("grasp_providers", "ik_providers", "trajectory_planning_providers",
                  "integrated_pose_planning_providers"):
        if group in options:
            options[group] = {name: TracedProvider(provider, trace, name.replace("-", "_"))
                              for name, provider in options[group].items()}
    extensions = register_public_extensions(robot_tools.embodiment,
        (f"{robot_tools.embodiment}.{name}" for name in _METADATA_TOOLS))
    api = CapApi(robot_tools, segmentation_provider=TracedProvider(providers["sam3"], trace, "sam3"),
                 recorder=trace, **options)

    def create_registry():
        registry = ToolRegistry(public_extension_allowlist=extensions)
        registry.default_motion_strategy = api.default_motion_strategy
        registry.trace = trace
        return registry

    return api, create_registry


def _terminal_error(truncated):
    return ApiError(ErrorCode.TRUNCATED if truncated else ErrorCode.TERMINATED,
                    "episode ended during motion execution")


def native_provider_error(exc, code, message, *, details):
    text = str(exc).lower()
    markers = ("cuda out of memory", "cuda error: out of memory",
               "cuda_error_out_of_memory", "cudaerrormemoryallocation")
    if isinstance(exc, (RuntimeError, MemoryError)) and any(marker in text for marker in markers):
        code, message = ErrorCode.PROVIDER_UNAVAILABLE, "CUDA out of memory"
        details["failure_kind"] = "cuda_out_of_memory"
    elif isinstance(exc, MemoryError) and code == ErrorCode.IK_FAILED:
        raise exc
    return ApiError(code, message, details=details)


def _result(step, count, final=None, *, errors=None, diagnostics=None):
    """Retain typed step failures and terminal flags when finishing an operation."""
    return ExecutionResult(ok=step.ok and not (step.terminated or step.truncated),
        steps_executed=count, final_observation=step.observation if step.ok else final,
        terminated=step.terminated, truncated=step.truncated, final_errors=errors or {},
        diagnostics=diagnostics or {},
        error=step.error or (_terminal_error(step.truncated) if step.terminated or step.truncated else None))


class NativeIKProvider:
    """Wrap a benchmark's numeric IK function in the native CaP result format."""

    def __init__(self, solve, world_from_base):
        self.solve = solve
        self.world_from_base = world_from_base

    def solve_ik(self, target_pose, robot_state, *, arm="primary"):
        if target_pose.frame != robot_state.base_frame:
            return IKResult(ok=False, arm=arm, embodiment=robot_state.embodiment,
                error=ApiError(ErrorCode.INVALID_REQUEST,
                    "target pose frame does not match the robot base frame",
                    details={"target_frame": target_pose.frame, "base_frame": robot_state.base_frame}))
        if arm not in robot_state.joint_positions:
            return IKResult(ok=False, arm=arm, embodiment=robot_state.embodiment,
                error=ApiError(ErrorCode.NOT_FOUND, f"robot state has no arm {arm!r}"))
        try:
            world_from_target = self.world_from_base() @ target_pose.as_matrix()
            target = np.concatenate((world_from_target[:3, 3],
                                     matrix_to_quaternion_wxyz(world_from_target[:3, :3])))
            joints = self.solve(arm, target, robot_state.joint_positions[arm])
            return IKResult(ok=True, joint_positions=joints, arm=arm,
                            embodiment=robot_state.embodiment, diagnostics={"provider": "native_ik"})
        except (RuntimeError, ValueError, IndexError, MemoryError) as exc:
            return IKResult(ok=False, arm=arm, embodiment=robot_state.embodiment,
                error=native_provider_error(exc, ErrorCode.IK_FAILED,
                    "Native IK could not find a feasible solution for the requested pose",
                    details={"provider": "native_ik", "arm": arm, "target_frame": target_pose.frame,
                        "target_position_m": target_pose.position.tolist(),
                        "target_quaternion_wxyz": target_pose.quaternion_wxyz.tolist(), "error": str(exc)}))


class RobotTools:
    """Implement the robot functions exposed to programs against one running Episode."""

    def __init__(self, episode, *, control=None):
        self.episode = episode
        self.last_observation = None
        self.wrapper = episode.wrapper
        self.benchmark = self.wrapper.benchmark
        if control is None:
            from services.tooling import benchmark_config

            control = benchmark_config(self.benchmark, "cap", episode=episode)["control"]
        self.control = control
        action_spec = episode.env.action_spec()
        self.sensors = episode.env.observation_spec()
        if action_spec.control_mode != "joint_position":
            raise ValueError("CaP joint tools require joint_position control")
        self.arms, self.control_period_s = action_spec.arms, action_spec.control_period_s
        self.control_frequency = 1.0 / self.control_period_s
        self.gripper_holds_intermediate = action_spec.parameters["gripper_holds_intermediate"]
        self.controllable_gripper_arms = tuple(action_spec.parameters["controllable_gripper_arms"])
        required = {"joint_positions", "joint_velocities", "eef_position", "eef_quaternion"}
        for arm in self.arms:
            binding = self.sensors.arms[arm]
            missing = required - binding.keys()
            if "gripper_position" not in binding and not binding.get("fixed_tool", False):
                missing.add("gripper_position")
            if missing:
                raise ValueError(f"CaP requires observation fields for {arm}: {sorted(missing)}")
        frames = {self.sensors.arms[arm]["pose_frame"] for arm in self.arms}
        if len(frames) != 1:
            raise ValueError("CaP requires arm poses in one common reference frame")
        self.base_frame = frames.pop()
        if not self.sensors.cameras:
            raise ValueError("CaP requires at least one calibrated RGB-D camera")
        for name, camera in self.sensors.cameras.items():
            if {"rgb", "depth", "intrinsics", "pose"} - camera.keys() or camera["pose_frame"] != self.base_frame:
                raise ValueError(f"CaP requires calibrated RGB-D in {self.base_frame!r} for camera {name!r}")
        dimensions = {len(self.sensors.arms[arm]["joint_names"]) for arm in self.arms}
        if len(dimensions) != 1:
            raise ValueError("CaP requires the same joint dimension for each arm")
        self.embodiment = self.sensors.robot["embodiment"]
        register_embodiment(self.embodiment, dimensions.pop())
        self._snapshot_step, self._snapshot = None, None

    @property
    def current_time_s(self):
        return self.episode.state.step_count * self.control_period_s

    @property
    def action_bounds(self):
        space = self.episode.env.action_space
        return space.low, space.high

    @property
    def camera_names(self):
        return tuple(self.sensors.cameras)

    def _observation(self):
        index = self.episode.state.step_count
        if self._snapshot_step != index:
            self._snapshot = self.episode.env.observe()
            self._snapshot_step = index
        return self._snapshot

    def get_robot_state(self):
        observation = self._observation()
        return RobotState(
            joint_positions={arm: observation[binding["joint_positions"]]
                             for arm, binding in self.sensors.arms.items()},
            joint_velocities={arm: observation[binding["joint_velocities"]]
                              for arm, binding in self.sensors.arms.items()},
            end_effector_poses={arm: Pose(observation[binding["eef_position"]],
                                         observation[binding["eef_quaternion"]], frame=self.base_frame)
                                for arm, binding in self.sensors.arms.items()},
            # A fixed tool has no jaw sensor; CaP's required scalar is a constant,
            # and controllable_gripper_arms prevents issuing it a gripper command.
            gripper_positions={arm: float(np.asarray(observation[binding["gripper_position"]]).item())
                               if "gripper_position" in binding else 1.0
                               for arm, binding in self.sensors.arms.items()},
            joint_names={arm: binding["joint_names"] for arm, binding in self.sensors.arms.items()},
            base_frame=self.base_frame, timestamp_s=self.current_time_s, embodiment=self.embodiment)

    def get_task_context(self):
        task = self.episode.info["task"]
        total, used = self.episode.spec.max_steps, self.episode.state.step_count
        return TaskContext(suite=task["suite"], task_id=task.get("task_id", 0),
            task_name=task["task_name"], language=task["instruction"], family=task["family"],
            metadata={"task_ref": task["task_ref"], **task["initialization"],
                      "episode_max_steps": total, "episode_steps_used": used,
                      "episode_steps_remaining": max(0, total - used)})

    def get_observation(self):
        observation = self._observation()
        cameras = {}
        for name, binding in self.sensors.cameras.items():
            pose = observation[binding["pose"]]
            cameras[name] = CameraObservation(rgb=observation[binding["rgb"]],
                depth_m=observation[binding["depth"]], intrinsics=observation[binding["intrinsics"]],
                frame=f"camera/{name}", camera_pose=Pose(pose[:3], pose[3:], frame=binding["pose_frame"]),
                timestamp_s=self.current_time_s, camera_axes=binding.get("camera_axes", "opencv"))
        self.last_observation = Observation(cameras=cameras, robot_state=self.get_robot_state(),
            task_context=self.get_task_context(), timestamp_s=self.current_time_s)
        return self.last_observation

    def get_planning_context(self):
        description, observation = self.sensors.robot, self._observation()
        if {"model", "end_effector_links"} - description.keys():
            raise ValueError("this benchmark does not describe a robot model for external planning")
        return RobotPlanningContext(embodiment=self.embodiment, model=description["model"],
            joint_names={arm: binding["joint_names"] for arm, binding in self.sensors.arms.items()},
            base_transforms={arm: observation[binding["base_transform"]]
                             for arm, binding in self.sensors.arms.items()},
            end_effector_links=description["end_effector_links"])

    def get_task_metadata(self):
        task = dict(self.episode.info["task"])
        return {**task, "language": task["instruction"], "seed": self.episode.spec.seed,
                "init_mode": self.episode.spec.init_mode,
                **{key: value for key, value in self.episode.info.items() if key != "task"}}

    def get_controller_metadata(self):
        spec = self.episode.env.action_spec()
        low, high = self.action_bounds
        return {**self.sensors.robot.get("controller_metadata", {}),
            "action_dimension": len(low), "action_lower_bounds": tuple(low),
            "action_upper_bounds": tuple(high), "arm_names": self.arms,
            "camera_names": self.camera_names, "base_frame": self.base_frame,
            "control_frequency_hz": self.control_frequency, "control_period_s": self.control_period_s,
            "control_mode": spec.control_mode, "controller": spec.control_mode.upper(),
            "controllable_gripper_arms": self.controllable_gripper_arms,
            "gripper_semantics": {"normalized": "0=closed, 1=open", "native": spec.parameters["gripper"]},
            "supported_action_modes": (spec.control_mode,)}

    def step(self, action):
        if action.embodiment != self.embodiment or action.arms.keys() - set(self.arms):
            raise ValueError("action must match the episode embodiment and arms")
        joint_targets, gripper_targets = {}, {}
        for arm, command in action.arms.items():
            joint_targets[arm] = command.target
            if command.gripper_position is not None:
                if arm not in self.controllable_gripper_arms:
                    return StepResult(ok=False, error=ApiError(ErrorCode.UNSUPPORTED,
                        f"arm {arm!r} has no controllable gripper"))
                gripper_targets[arm] = command.gripper_position
        return self._step_joints(joint_targets, gripper_targets)

    def _step_joints(self, joint_targets, gripper_targets):
        try:
            observation, reward, terminated, truncated, _ = self.episode.env.step_joints(
                joint_targets, gripper_targets)
            self._snapshot_step, self._snapshot = self.episode.state.step_count, observation
            return StepResult(ok=True, observation=self.get_observation(),
                reward=reward if self.control.report_step_reward else None, terminated=terminated, truncated=truncated,
                diagnostics={"control_period_s": self.control_period_s,
                             "step_index": self.episode.state.step_count})
        except StepLimitReached:
            raise
        except Exception as exc:
            return StepResult(ok=False, error=ApiError(ErrorCode.ADAPTER_FAILED,
                f"episode step failed: {type(exc).__name__}: {exc}",
                details={"exception_type": type(exc).__name__}))

    def execute_trajectory(self, trajectory):
        if not isinstance(trajectory, (Trajectory, SynchronizedTrajectory)):
            raise ValueError("trajectory must be a Trajectory or SynchronizedTrajectory")
        if self.control.single_arm_trajectory and not isinstance(trajectory, Trajectory):
            raise ValueError("controller requires a single-arm Trajectory")
        if trajectory.embodiment != self.embodiment:
            raise ValueError("trajectory embodiment does not match the episode")
        if not np.isclose(trajectory.dt_s, self.control_period_s, atol=1e-9, rtol=0):
            raise ValueError("trajectory dt_s must equal the environment control period")
        if isinstance(trajectory, Trajectory):
            positions = {trajectory.arm: trajectory.joint_positions}
            names = {trajectory.arm: trajectory.joint_names}
            grippers = None if trajectory.gripper_positions is None else {trajectory.arm: trajectory.gripper_positions}
            count = len(trajectory.joint_positions)
        else:
            positions, names, grippers = trajectory.joint_positions, trajectory.joint_names, trajectory.gripper_positions
            count = trajectory.waypoint_count
        if not set(positions).issubset(self.arms):
            raise ValueError("trajectory contains an unavailable arm")
        if (self.control.synchronized_all_arms and isinstance(trajectory, SynchronizedTrajectory)
                and set(positions) != set(self.arms)):
            raise ValueError("synchronized trajectory must name every controller arm")
        state, expected = self.get_robot_state(), trajectory.expected_start
        start_tolerance, tolerance, hold_ticks = self.control.trajectory_limits
        stale = set(expected.arms) != set(state.arms)
        if not stale:
            stale = any(tuple(expected.joint_names[arm]) != tuple(state.joint_names[arm])
                        or np.max(np.abs(expected.joint_positions[arm] - state.joint_positions[arm])) > start_tolerance
                        or abs(expected.gripper_positions[arm] - state.gripper_positions[arm]) > start_tolerance
                        for arm in state.arms)
        if stale:
            return ExecutionResult(ok=False, steps_executed=0,
                error=ApiError(ErrorCode.STALE_PLAN, "trajectory start no longer matches measured robot state"))
        for arm in positions:
            if tuple(names[arm]) != tuple(state.joint_names[arm]):
                raise ValueError(f"trajectory joint_names do not match arm {arm!r}")

        def command(index):
            return RobotAction({
                arm: ArmCommand("joint_position", values[index],
                    None if grippers is None else float(grippers[arm][index]),
                    embodiment=self.embodiment)
                for arm, values in positions.items()})

        def joint_errors(observation):
            return {arm: float(np.max(np.abs(observation.robot_state.joint_positions[arm] - values[-1])))
                    for arm, values in positions.items()}

        steps, final = 0, None
        for index in range(count):
            step = self.step(command(index))
            if not step.ok or step.observation is None:
                result = _result(step, steps, final)
                return result if not step.ok else ExecutionResult(ok=False, steps_executed=steps,
                    final_observation=final, error=ApiError(ErrorCode.EXECUTION_FAILED, "trajectory step has no observation"))
            steps += 1
            final = step.observation
            if step.terminated or step.truncated:
                return _result(step, steps, final, errors=joint_errors(final))
        for attempt in range(hold_ticks + 1):
            errors = joint_errors(final)
            if not self.control.check_last_hold and attempt == hold_ticks:
                break
            if max(errors.values()) <= tolerance:
                return ExecutionResult(ok=True, steps_executed=steps, final_observation=final,
                    final_errors=errors, diagnostics={"control_period_s": self.control_period_s,
                        "joint_error_rad": errors["primary"] if self.control.scalar_joint_error else errors})
            if attempt == hold_ticks:
                break
            step = self.step(command(count - 1))
            if not step.ok or step.observation is None:
                return ExecutionResult(ok=False, steps_executed=steps, final_observation=final,
                    error=step.error or ApiError(ErrorCode.EXECUTION_FAILED, "trajectory settle has no observation"))
            steps += 1
            final = step.observation
            if step.terminated or step.truncated:
                return _result(step, steps, final, errors=joint_errors(final))
        return ExecutionResult(ok=False, steps_executed=steps, final_observation=final, final_errors=errors,
            error=ApiError(ErrorCode.TIMEOUT, "final trajectory waypoint did not converge",
                           details={"joint_error_rad": errors}))

    def set_grippers(self, positions):
        if not isinstance(positions, Mapping) or set(positions) != set(self.arms):
            return ExecutionResult(ok=False, steps_executed=0,
                error=ApiError(ErrorCode.INVALID_REQUEST, "positions must name every available arm"))
        if set(positions) - set(self.controllable_gripper_arms):
            return ExecutionResult(ok=False, steps_executed=0,
                error=ApiError(ErrorCode.UNSUPPORTED, "an arm has no controllable gripper"))
        try:
            targets = {arm: float(value) for arm, value in positions.items()}
        except (TypeError, ValueError):
            targets = {}
        if not targets or any(not np.isfinite(value) or not 0 <= value <= 1 for value in targets.values()):
            return ExecutionResult(ok=False, steps_executed=0,
                error=ApiError(ErrorCode.INVALID_REQUEST, "gripper positions must be finite and in [0, 1]"))
        return self._set_grippers(targets)

    def _set_grippers(self, targets):
        steps, final = 0, None
        recent = {arm: [] for arm in targets}
        synchronized = self.control.gripper_mode == "synchronized"
        for _ in range(self.control.gripper_steps if synchronized else 1):
            step = self._step_joints({}, targets)
            if not step.ok:
                return _result(step, steps, final)
            steps += 1
            final = step.observation
            if step.terminated or step.truncated:
                return _result(step, steps, final)
            errors = {arm: abs(final.robot_state.gripper_positions[arm] - target) for arm, target in targets.items()}
            completion = {}
            for arm, target in targets.items():
                recent[arm].append(final.robot_state.gripper_positions[arm])
                if errors[arm] <= self.control.gripper_tolerance:
                    completion[arm] = "target_reached"
                elif (target == 0 and len(recent[arm]) >= 5
                      and max(recent[arm][-5:]) - min(recent[arm][-5:]) <= 0.005):
                    completion[arm] = "stalled"
            if not synchronized or len(completion) == len(targets):
                return _result(step, steps, final, errors=errors if synchronized else None,
                               diagnostics={"completion": completion} if synchronized else None)
        return ExecutionResult(ok=False, steps_executed=steps, final_observation=final, final_errors=errors,
            error=ApiError(ErrorCode.TIMEOUT, "grippers did not reach their targets",
                details={"targets": targets, "positions": dict(final.robot_state.gripper_positions),
                         "step_limit": self.control.gripper_steps}))

    def set_gripper(self, position, *, arm="primary"):
        if arm not in self.arms:
            return ExecutionResult(ok=False, steps_executed=0,
                error=ApiError(ErrorCode.NOT_FOUND, f"unknown arm {arm!r}"))
        if arm not in self.controllable_gripper_arms:
            return ExecutionResult(ok=False, steps_executed=0,
                error=ApiError(ErrorCode.UNSUPPORTED, f"arm {arm!r} has no controllable gripper"))
        try:
            target = float("nan") if isinstance(position, (bool, np.bool_)) else float(position)
        except (TypeError, ValueError):
            target = float("nan")
        if not np.isfinite(target) or not 0 <= target <= 1:
            return ExecutionResult(ok=False, steps_executed=0,
                error=ApiError(ErrorCode.INVALID_REQUEST, "gripper position must be finite and in [0, 1]"))
        if self.control.gripper_mode == "synchronized":
            return self._set_grippers({arm: target})
        actual = self.get_robot_state().gripper_positions[arm]
        if self.control.gripper_mode == "position" and abs(actual - target) <= self.control.gripper_tolerance:
            return ExecutionResult(ok=True, steps_executed=0, final_observation=self.get_observation(),
                diagnostics={"target_position": target, "final_position": actual,
                             "tolerance": self.control.gripper_tolerance})
        final, recent = None, []
        max_steps = self.control.gripper_steps
        for index in range(max_steps):
            step = self._step_joints({}, {arm: target})
            if not step.ok or step.observation is None:
                return ExecutionResult(ok=False, steps_executed=index, final_observation=final,
                    terminated=step.terminated, truncated=step.truncated,
                    error=step.error or ApiError(ErrorCode.EXECUTION_FAILED, "gripper step has no observation"))
            final = step.observation
            if step.terminated or step.truncated:
                return _result(step, index + 1, final)
            if self.control.gripper_mode == "position":
                actual = final.robot_state.gripper_positions[arm]
                recent.append(actual)
                completion = None
                if abs(actual - target) <= self.control.gripper_tolerance:
                    completion = "target_reached"
                elif target == 0 and len(recent) >= 5 and max(recent[-5:]) - min(recent[-5:]) <= 0.005:
                    completion = "stalled"
                if completion:
                    diagnostics = {"target_position": target, "final_position": actual, "completion": completion}
                    diagnostics.update({"stall_window_steps": 5} if completion == "stalled"
                                       else {"tolerance": self.control.gripper_tolerance})
                    return ExecutionResult(ok=True, steps_executed=index + 1,
                                           final_observation=final, diagnostics=diagnostics)
        if self.control.gripper_mode == "ticks":
            return _result(step, max_steps, final)
        return ExecutionResult(ok=False, steps_executed=max_steps, final_observation=final,
            error=ApiError(ErrorCode.TIMEOUT, "gripper did not reach its target within the step limit",
                details={"target_position": target, "final_position": actual, "max_steps": max_steps}))

    def close_gripper(self, *, arm="primary"):
        return self.set_gripper(0.0, arm=arm)
