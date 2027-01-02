"""CaP planning over RoboDojo's X5 cuRobo models and public RGB-D scenes."""
from copy import deepcopy

import numpy as np

from cap_harness.contracts import PlanResult, SynchronizedPlanResult, Trajectory
from cap_harness.errors import ApiError, ErrorCode

from services.robot_server.executors.cap.tools import native_provider_error

from .environment import _as_numpy, _matrix_to_pose7, _pose7_to_matrix


def _transform_points(points, transform):
    return np.asarray(points) @ transform[:3, :3].T + transform[:3, 3]


def _gripper_spheres():
    """X5 link6-local finger sweep over the 0–44 mm jaw travel, dimensions in mm."""
    for x, radius, ys, zs in (
        (81, 24, range(-66, 67, 22), (-15, 15)),
        (106, 22, range(-60, 61, 20), (-10, 10)),
        (128, 19, range(-54, 55, 18), (-6, 6)),
        (149, 12, range(-48, 49, 8), (0,)),
    ):
        for y in ys:
            for z in zs:
                yield (x / 1000, y / 1000, z / 1000, radius / 1000)


_FINGERS = np.array(list(_gripper_spheres()))


def _resample(values, source_dt, control_dt, dilation):
    if len(values) == 1:
        return values
    times = np.arange(len(values)) * source_dt / dilation
    target_times = np.arange(int(np.ceil(times[-1] / control_dt)) + 1) * control_dt
    return np.column_stack([np.interp(target_times, times, column) for column in values.T])


class NativeCuroboProvider:
    def __init__(self, wrapper):
        self.wrapper = wrapper
        self._planners = {}
        self._attachments = {}

    def _native(self, arm):
        environment = self.wrapper.native_env
        robot = environment._target_robots[environment.arms.index(arm)]
        return environment, robot, environment.native_env.robot_manager.ik_solver[robot.robot_name]

    def _planner(self, arm, interpolation_dt, maximum_dt):
        key = arm, interpolation_dt, maximum_dt
        if key not in self._planners:
            from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
            from curobo._src.collision.attachment_manager import AttachmentManager

            _, _, native = self._native(arm)
            robot = deepcopy(native.robot_cfg)
            kinematics = robot["robot_cfg"]["kinematics"]
            # A disabled sphere slot becomes a conservative observed payload only
            # for the current plan. The original IK model is left untouched.
            for link in ("cap_gripper", "cap_payload"):
                kinematics.setdefault("extra_links", {})[link] = {
                    "parent_link_name": native.ee_link, "link_name": link,
                    "joint_name": f"{link}_joint", "joint_type": "FIXED",
                    "fixed_transform": [0, 0, 0, 1, 0, 0, 0]}
            kinematics["extra_collision_spheres"] = {"cap_payload": 1}
            kinematics["collision_link_names"] = [*kinematics["collision_link_names"], "cap_gripper", "cap_payload"]
            kinematics["collision_spheres"]["cap_gripper"] = [
                {"center": sphere[:3].tolist(), "radius": float(sphere[3])} for sphere in _FINGERS]
            kinematics.setdefault("self_collision_ignore", {})["cap_gripper"] = [
                native.ee_link, "link5", "camera", "camera_base", "cap_payload"]
            kinematics.setdefault("self_collision_ignore", {})["cap_payload"] = [
                native.ee_link, "cap_gripper", "camera", "camera_base"]
            config = MotionPlannerCfg.create(robot=robot, scene_model=None,
                collision_cache={"mesh": 1}, device_cfg=native.device_cfg,
                num_ik_seeds=32, num_trajopt_seeds=4, self_collision_check=True,
                use_cuda_graph=native.use_cuda_graph, max_batch_size=1, max_goalset=1)
            config.trajopt_solver_config.interpolation_dt = interpolation_dt
            if maximum_dt is not None:
                config.trajopt_solver_config.maximum_trajectory_dt = maximum_dt
            planner = MotionPlanner(config)
            self._attachments[planner] = AttachmentManager(planner.kinematics)
            self._planners[key] = planner
        return self._planners[key]

    def _planner_from_public(self, arm):
        environment, robot, native = self._native(arm)
        transform = np.linalg.inv(_pose7_to_matrix(robot.entity_origin_pose)) @ environment.world_from_base()
        transform[:3, 3] += native.frame_bias
        return transform

    def _robot_spheres(self, arm, state):
        environment, robot, native = self._native(arm)
        joints = native._build_joint_state(state.joint_positions[arm])
        spheres = _as_numpy(native.motion_planner.compute_kinematics(joints).robot_spheres).reshape(-1, 4)
        spheres = spheres[spheres[:, 3] > 0]
        # Native collision geometry omits the fingers. Include their swept
        # envelope for RGB-D self filtering and the stationary arm's obstacles.
        tcp = state.end_effector_poses[arm].as_matrix()
        link = self._planner_from_public(arm) @ tcp @ np.linalg.inv(environment._link_from_tcp(robot))
        hand = np.column_stack((_transform_points(_FINGERS[:, :3], link), _FINGERS[:, 3]))
        return np.concatenate((spheres, hand))

    def _scene(self, arm, state, scene):
        from curobo.scene import Scene, Sphere
        from cap_harness.providers.curobo.service import _filter_robot_points, _voxelized_scene_mesh

        if scene is None or scene.frame != state.base_frame:
            raise ValueError("planning requires a public RGB-D scene in the robot base frame")
        points = scene.point_cloud.points
        # One metre about either X5 base encloses its reach while excluding room
        # walls and invalid far depth returns from the voxel allocation.
        transforms = {name: self._planner_from_public(name) for name in state.arms}
        inside = np.zeros(len(points), dtype=bool)
        for transform in transforms.values():
            inside |= np.linalg.norm(_transform_points(points, transform), axis=1) <= 1.
        selected = transforms[arm]
        points = _transform_points(points[inside], selected)
        # Voxel surfaces can extend a full cell diagonal toward the robot. Carve
        # that expansion plus the planner's 1 cm activation band and 5 mm noise.
        padding = np.sqrt(3) * scene.voxel_size_m + .015
        points = _filter_robot_points(points, self._robot_spheres(arm, state), padding_m=padding)
        if not len(points):
            raise ValueError("the public planning scene contains no non-robot points in range")
        mesh = _voxelized_scene_mesh(points, voxel_size_m=scene.voxel_size_m)
        # cuRobo accepts flat triangle indices; trimesh's scene merger needs (N, 3).
        mesh.faces = np.asarray(mesh.faces).reshape(-1, 3)
        obstacles = []
        for other in state.arms:
            if other == arm:
                continue
            spheres = self._robot_spheres(other, state)
            spheres[:, :3] = _transform_points(spheres[:, :3], selected @ np.linalg.inv(transforms[other]))
            obstacles.extend(Sphere(name=f"{other}_{index}", radius=float(sphere[3]),
                pose=[*sphere[:3].tolist(), 1., 0., 0., 0.]) for index, sphere in enumerate(spheres))
        _, _, native = self._native(arm)
        table = Scene.create(native.scene_model).cuboid
        world = Scene(mesh=[mesh], sphere=obstacles, cuboid=table).get_mesh_world(merge_meshes=True)
        return world, {"scene_points": len(points), "stationary_arm_spheres": len(obstacles),
                       "self_filter_padding_m": padding}

    def _attach_payload(self, planner, arm, state, scene, gripper_position):
        target = scene.target_point_cloud
        if target is None or gripper_position is None or gripper_position > .5:
            return False
        if not len(target.points):
            raise ValueError("the held target point cloud is empty")
        import torch
        points = _transform_points(target.points, self._planner_from_public(arm))
        lower, upper = points.min(axis=0), points.max(axis=0)
        centre = (lower + upper) / 2
        radius = float(np.linalg.norm(upper - lower) / 2 + scene.voxel_size_m)
        # Bounding sphere covers the observed object, including its interior.
        environment, robot, native = self._native(arm)
        link = (self._planner_from_public(arm) @ state.end_effector_poses[arm].as_matrix()
                @ np.linalg.inv(environment._link_from_tcp(robot)))
        centre = _transform_points(centre, np.linalg.inv(link))
        sphere = torch.as_tensor([[*centre, radius]], device=planner.default_joint_state.position.device,
                                 dtype=planner.default_joint_state.position.dtype)
        self._attachments[planner].update(sphere, native._build_joint_state(state.joint_positions[arm]),
                                         link_name="cap_payload")
        return True

    def _plan(self, state, goal, *, arm, pose, gripper_position=None, scene=None, context=None,
              time_dilation_factor=None, interpolation_dt_s=None, maximum_trajectory_dt_s=None):
        diagnostics = {"provider": "native_curobo", "arm": arm, "stage": "request"}
        attachment = None
        if arm not in state.joint_positions:
            return PlanResult(ok=False, error=ApiError(ErrorCode.NOT_FOUND, f"unknown arm: {arm}"))
        if pose and goal.frame != state.base_frame:
            return PlanResult(ok=False, error=ApiError(ErrorCode.INVALID_REQUEST,
                "target pose frame does not match the robot base frame",
                details={"target_frame": goal.frame, "base_frame": state.base_frame}))
        try:
            environment, robot, native = self._native(arm)
            dt = environment.control_period_s
            interpolation_dt = dt if interpolation_dt_s is None else float(interpolation_dt_s)
            dilation = 1. if time_dilation_factor is None else float(time_dilation_factor)
            if not np.isfinite(interpolation_dt) or interpolation_dt <= 0 or not 0 < dilation <= 1:
                raise ValueError("interpolation_dt_s must be positive and time_dilation_factor in (0, 1]")
            if maximum_trajectory_dt_s is not None and (
                    not np.isfinite(maximum_trajectory_dt_s) or maximum_trajectory_dt_s < interpolation_dt):
                raise ValueError("maximum_trajectory_dt_s must be finite and at least interpolation_dt_s")
            diagnostics["stage"] = "initialization"
            planner = self._planner(arm, interpolation_dt, maximum_trajectory_dt_s)
            attachment = self._attachments[planner]
            diagnostics["stage"] = "scene"
            world, info = self._scene(arm, state, scene)
            diagnostics.update(info, source_dt_s=interpolation_dt, time_dilation_factor=dilation)
            from cap_harness.providers.curobo.service import _purge_scene_mesh_cache
            _purge_scene_mesh_cache(planner)
            planner.update_world(world)
            diagnostics["payload_attached"] = self._attach_payload(planner, arm, state, scene, gripper_position)
            diagnostics["stage"] = "planning"
            start = native._build_joint_state(state.joint_positions[arm])
            goal_state = None
            if pose:
                local_tcp = self._planner_from_public(arm) @ goal.as_matrix()
                local_link = local_tcp @ np.linalg.inv(environment._link_from_tcp(robot))
                target = _matrix_to_pose7(local_link)
                diagnostics["target_position_m"] = goal.position.tolist()
                diagnostics["target_quaternion_wxyz"] = goal.quaternion_wxyz.tolist()
                result = planner.plan_pose(goal_tool_poses=native._build_goal_pose(target[:3], target[3:]),
                    current_state=start, max_attempts=5, enable_graph_attempt=1)
            else:
                goal = np.asarray(goal, dtype=float)
                if goal.shape != state.joint_positions[arm].shape or not np.isfinite(goal).all():
                    raise ValueError("joint goal must be a finite vector matching the arm")
                diagnostics["target_joints_rad"] = goal.tolist()
                goal_state = native._build_joint_state(goal)
                result = planner.plan_cspace(goal_state=goal_state,
                    current_state=start, max_attempts=5, enable_graph_attempt=1)
            if result is None or not native._is_success(result.success):
                from cap_harness.providers.curobo.service import _planning_failure_detail
                detail = _planning_failure_detail(result, planner=planner, current=start, goal_state=goal_state)
                return PlanResult(ok=False, error=ApiError(ErrorCode.PLANNING_FAILED,
                    detail.pop("message"), details={**diagnostics, **detail}))
            path = result.get_interpolated_plan()
            values = native._extract_trajectory(path.position, batched=False, traj_joint_names=path.joint_names)
            if values is None or values.ndim != 2 or not np.isfinite(values).all() or not len(values):
                raise RuntimeError("native cuRobo returned an invalid trajectory")
            source_dt = interpolation_dt if path.dt is None else float(_as_numpy(path.dt).reshape(-1)[0])
            diagnostics["source_dt_s"] = source_dt
            values = _resample(values, source_dt, dt, dilation)
            grippers = None if gripper_position is None else np.full(len(values), gripper_position)
            return PlanResult(ok=True, trajectory=Trajectory(values, dt, state.joint_names[arm],
                "native_curobo", True, state, arm=arm, gripper_positions=grippers,
                embodiment=state.embodiment), diagnostics=diagnostics)
        except ValueError as exc:
            code = ErrorCode.INVALID_REQUEST if diagnostics["stage"] == "request" else ErrorCode.PLANNING_FAILED
            return PlanResult(ok=False, error=ApiError(code, str(exc), details=diagnostics))
        except Exception as exc:
            return PlanResult(ok=False, error=native_provider_error(exc, ErrorCode.PLANNING_FAILED,
                "Native cuRobo planning failed", details={**diagnostics, "error": str(exc),
                                                         "exception_type": type(exc).__name__}))
        finally:
            if attachment is not None:
                attachment.detach()

    def plan_to_joints(self, robot_state, target_joints, *, arm="primary", **options):
        return self._plan(robot_state, target_joints, arm=arm, pose=False, **options)

    def plan_to_pose(self, robot_state, target_pose, *, arm="primary", **options):
        return self._plan(robot_state, target_pose, arm=arm, pose=True, **options)

    def plan_synchronized_motion(self, *args, **kwargs):
        return SynchronizedPlanResult(ok=False, error=ApiError(ErrorCode.UNSUPPORTED,
            "Native X5 planning moves one arm at a time with the other arm held as an obstacle"))
