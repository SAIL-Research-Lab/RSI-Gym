"""Native end-link planning and control windows for a single RoboDojo arm."""
from copy import deepcopy

import numpy as np


def _poses(values):
    targets = np.array(values, dtype=float, copy=True)
    if targets.ndim != 2 or not len(targets) or targets.shape[1] != 7 or not np.isfinite(targets).all():
        raise ValueError("expected finite world poses (N, 7) in xyz/wxyz order")
    norms = np.linalg.norm(targets[:, 3:], axis=1)
    if np.any(norms < 1e-8) or not np.isfinite(norms).all():
        raise ValueError("each pose needs a nonzero quaternion")
    targets[:, 3:] /= norms[:, None]
    return targets


class ArmMotion:
    """Use the native planner's samples without resampling to policy frequency."""

    def __init__(self, env, robot, limits):
        self.env = env
        self.robot = robot
        self.manager = env.robot_manager
        self.limits = limits

    def _in_bounds(self, joints, tolerance=0.0):
        return (np.all(joints >= self.limits[:, 0] - tolerance)
                and np.all(joints <= self.limits[:, 1] + tolerance))

    def _timing(self):
        planner = self.manager.planner[self.robot.robot_name]
        dt = float(self.manager.dt)
        interval = self.env.obs_manager.collect_interval
        if not np.isfinite(dt) or dt <= 0 or dt != planner.dt:
            raise ValueError("planner and physics timesteps must match")
        if not np.isfinite(interval) or interval < 1 or int(interval) != interval:
            raise ValueError("control period must contain whole physics steps")
        return planner, dt, int(interval)

    def solve_ik(self, pose):
        target = _poses([pose])[0]
        result = self.manager.solve_ik(target_pose=target.tolist(), env_idx=0, robot=self.robot)
        if result.get("status") != "Success":
            return {"status": "Fail", "error": result.get("error", "full-pose IK failed")}
        joints = np.asarray(result["joint_value"], dtype=float)
        if joints.shape != (len(self.limits),) or not self._in_bounds(joints):
            return {"status": "Fail", "error": "IK returned invalid or out-of-bounds joint positions"}
        return {"status": "Success", "joint_value": joints.tolist()}

    def plan_joints(self, joints):
        target = np.asarray(joints, dtype=float)
        if target.shape != (len(self.limits),) or not np.isfinite(target).all():
            raise ValueError("expected one finite target per arm joint")
        if not self._in_bounds(target):
            return {"status": "Fail", "error": "joint goal exceeds articulation limits"}
        return self._plan([target], lambda planner, current, goal: planner.plan_joint(current, goal.tolist()))

    def plan_poses(self, poses, *, linear_axis=None, position_only=False):
        targets = _poses(poses)
        if linear_axis is not None and (linear_axis != "x" or len(targets) != 1 or position_only):
            raise ValueError("linear planning requires one full pose and the native X5 axis 'x'")

        def segment(planner, current, target):
            options = {"real_robot_pose": list(self.robot.entity_origin_pose)}
            if position_only:
                options["constraint_pose"] = [1., 1., 1., 0., 0., 0.]
            if linear_axis is None:
                return planner.plan_path(current, target.tolist(), **options)

            from curobo.types import ToolPoseCriteria

            criteria = ToolPoseCriteria.linear_motion(axis=linear_axis, project_distance_to_goal=True)
            update = planner.motion_planner.update_tool_pose_criteria
            try:
                update(dict.fromkeys(planner.tool_frames, criteria))
                return planner.plan_path(current, target.tolist(), **options)
            finally:
                update(planner._default_tool_pose_criteria)

        return self._plan(targets, segment)

    def _samples(self, positions, velocities):
        points, speeds = np.asarray(positions, dtype=float), np.asarray(velocities, dtype=float)
        if (points.ndim != 2 or not len(points) or points.shape[1] != len(self.limits)
                or speeds.shape != points.shape or not np.isfinite(speeds).all()
                or not self._in_bounds(points, tolerance=1e-5)):
            raise ValueError("invalid or out-of-bounds trajectory samples")
        return points, speeds

    def _plan(self, targets, solve):
        planner, dt, interval = self._timing()
        current = self.manager.get_joint(self.robot, env_idx_list=[0])[0]
        positions, velocities = [], []
        for index, target in enumerate(targets):
            result = solve(planner, current, target)
            if not result or result.get("status") != "Success":
                return {"status": "Fail", "error": "native trajectory planning failed", "pose_index": index}
            points, speeds = self._samples(result["position"], result["velocity"])
            # Adjacent plans usually include the same endpoint twice.
            skip = int(index > 0 and np.allclose(current, points[0], atol=1e-7))
            positions.append(points[skip:])
            velocities.append(speeds[skip:])
            current = points[-1]
        return {"status": "Success", "planner_dt_s": dt, "control_period_s": dt * interval,
                "joint_positions": np.concatenate(positions).tolist(),
                "joint_velocities": np.concatenate(velocities).tolist()}

    def _hold_targets(self):
        """Hold uncommanded joints at the last target, even if the measured arm lags."""
        previous = self.manager.control_manager.prev_control[0]
        holds = {}
        for robot in self.manager.robot_list:
            if robot.type != "target":
                continue
            for name, read in ((robot.arm_name, self.manager.get_joint),
                               (robot.gripper_name, self.manager.get_end_effector_real_val)):
                key = self.manager.process_name(name)
                target = previous.get(key, {}).get("position")
                if target is None:
                    target = read(robot, env_idx_list=[0])[0]
                holds[key] = {"position": list(target), "velocity": [0.] * len(target)}
        return holds

    def execute_window(self, positions, velocities, gripper_opening=None):
        """Apply at most one control period, including an unpadded final window."""
        env, manager = self.env, self.manager
        queue = manager.control_manager
        _, dt, interval = self._timing()
        points, speeds = self._samples(positions, velocities)
        if len(points) > interval:
            raise ValueError("trajectory exceeds one control window")
        if env.end_flag[0] or env.take_action_cnt[0] >= env.step_lim:
            raise ValueError("episode has ended")
        if queue.get_empty([0]) != [0]:
            raise RuntimeError("native control queue is not empty")
        if env.physx_monitor_enabled:
            env._check_physx_broken_envs()

        path = manager.plan_ee(env_idx=0, arm_tag=self.robot.arm_name,
                               result={"status": "Success", "position": points, "velocity": speeds})
        if path is None or len(path) != len(points):
            raise RuntimeError("arm controller changed the trajectory length")
        if gripper_opening is not None:
            if not 0 <= gripper_opening <= 1:
                raise ValueError("gripper_opening must be in [0, 1]")
            grip = manager.plan_endeffector_joint(env_idx=0, arm_tag=self.robot.arm_name,
                                                 target_val=[gripper_opening], control_step_num=len(points))
            if grip is None or len(grip) != len(points):
                raise RuntimeError("gripper controller changed the trajectory length")
            for command, update in zip(path, grip):
                command.update(update)

        holds = self._hold_targets()
        support = env.support_arm_action[0] if hasattr(env, "support_arm_action") else None
        sequence = []
        for command in path:
            control = deepcopy(holds)
            if support:
                control.update(support.pop(0))
            control.update(command)
            sequence.append(control)

        # Match EvalEnv.take_action_batch's physics checks and reward boundary.
        queue.push([0], [sequence])
        env.take_action_cnt[0] += 1
        for _ in sequence:
            env.step([0])
            if env.physx_monitor_enabled:
                env._check_physx_broken_envs()
                env._check_endpose_finite([0])
        if queue.get_empty([0]) != [0]:
            raise RuntimeError("native trajectory did not drain in one control window")
        env.reward_manager.step(env_idx_list=[0])
        if getattr(env, "interact", False):
            if hasattr(env, "query_support_arm_traj"):
                env.query_support_arm_traj(env_idx=0)
            if hasattr(env, "check_support_arm_stable"):
                env.check_support_arm_stable(env_idx=0)
        env.is_episode_end()
        return {"trajectory_substeps": len(points), "trajectory_dt_s": dt}
