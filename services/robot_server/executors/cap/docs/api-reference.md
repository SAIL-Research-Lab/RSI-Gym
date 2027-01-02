# Gym CaP API reference

Adapted from ASPIRE's CaP API Reference for Physical-RSI-Gym.
Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

## Public tools

The platform injects these functions in every strategy module. An asterisk marks keyword-only arguments.
The Advances column describes environment control time. Backend availability depends on the benchmark.
See [runtime.md](runtime.md) for the Python subset and package layout.

## How to read return values

There is no universal status field. In particular, `get_observation()` returns an observation directly.
`getattr(observation, "ok", False)` would reject every valid observation.

- **Direct values without status fields** — `TaskContext`, `Observation`, `RobotState`, `PointCloud`, `ObjectGeometry`, `GraspCandidate`. Read their public fields directly. For `select_grasp`, check for `None` first.
- **Results with status fields** — `SegmentationSet`, `GraspSet`, `LocalizationResult`, `IKResult`, `PlanResult`, `SynchronizedPlanResult`, `StepResult`, `ExecutionResult`. Check `.ok` before consuming the result. On failure inspect `.error.code`, `.error.message` and `.error.details`.

## Tool signatures

| Layer | Tool signature | Returns | Advances | Behavior |
| --- | --- | --- | --- | --- |
| `shared_atomic` | `get_task_context()` | `TaskContext` | No | Read the authoritative task identity and language. |
| `shared_atomic` | `get_observation(camera_names=None)` | `Observation` | No | Read calibrated public cameras and robot state, optionally filtered by camera name. |
| `shared_atomic` | `get_robot_state()` | `RobotState` | No | Read joint, gripper, end-effector, frame, and timestamp state. |
| `shared_atomic` | `segment_text(camera_name, text)` | `SegmentationSet` | No | Segment objects in one current camera image using a text prompt. |
| `shared_atomic` | `segment_points(camera_name, points_px)` | `SegmentationSet` | No | SAM3 accepts exactly one image pixel per call. Pass `[[x, y]]` with finite coordinates inside the image. |
| `shared_atomic` | `mask_to_point_cloud(mask, camera_name, target_frame=None)` | `PointCloud` | No | Project a public depth mask into a named frame. `None` resolves to the observation's `robot_state.base_frame`. |
| `shared_atomic` | `crop_point_cloud(point_cloud, lower_xyz, upper_xyz)` | `PointCloud` | No | Keep points inside inclusive framed XYZ bounds, preserving aligned colors. |
| `shared_atomic` | `estimate_geometry(point_cloud)` | `ObjectGeometry` | No | Estimate a framed center, orientation, and extents from a point cloud. |
| `shared_atomic` | `generate_grasps(camera_name, mask, *, backend='contact-graspnet', max_candidates=5)` | `GraspSet` | No | Generate up to `max_candidates` framed candidates with the selected configured backend. |
| `shared_atomic` | `solve_ik(target_pose, seed_joints=None, *, arm='primary', backend=None)` | `IKResult` | No | Solve one arm pose with the named IK backend. `None` selects the benchmark default (`curobo` on RoboDojo). |
| `shared_atomic` | `plan_motion(goal, start_joints=None, *, arm='primary', strategy=None, target_point_cloud=None)` | `PlanResult` | No | Plan to a pose or joint goal using a `MotionStrategy`. |
| `shared_atomic` | `plan_synchronized_motion(targets, strategy=None)` | `SynchronizedPlanResult` | No | Plan same-tick motion for every arm in the current embodiment. |
| `shared_atomic` | `step(action)` | `StepResult` | One tick | Apply one normalized `RobotAction`. Reward and sensitive diagnostics are removed. |
| `shared_atomic` | `execute_trajectory(trajectory, stop_on_termination=True)` | `ExecutionResult` | Many ticks | Execute a fixed-rate single- or multi-arm trajectory. |
| `shared_atomic` | `set_gripper(position, *, arm='primary')` | `ExecutionResult` | Many ticks | Drive one normalized gripper target, where `0` is closed and `1` is open. On LIBERO, Robosuite and RoboCasa only `0.0` and `1.0` are accepted. Check the benchmark instructions. |
| `shared_atomic` | `set_grippers(positions)` | `ExecutionResult` | One tick | Command every arm's normalized gripper target in the same control tick. |
| `shared_high_level` | `localize_object(query, *, camera_name=None, target_frame=None)` | `LocalizationResult` | No | Compose text segmentation, RGB-D projection, and geometry estimation. `camera_name` defaults to the benchmark's wide camera (`cam_head` on RoboDojo) and `target_frame` to the robot base frame. |
| `shared_high_level` | `select_grasp(grasps, strategy='top_down')` | `GraspCandidate \| None` | No | Select `top_down` or `highest_score` from a successful grasp set. |
| `shared_high_level` | `move_to_joints(target, tolerance=0.01, max_steps=120, *, arm='primary')` | `ExecutionResult` | Many ticks | Servo repeatedly to an absolute joint target until the measured state converges. |
| `shared_high_level` | `move_to_pose(target_pose, tolerance=0.01, max_steps=120, *, arm='primary', strategy=None)` | `ExecutionResult` | Many ticks | Plan, execute, and verify one framed end-effector pose. `max_steps` caps the **planned** waypoint count as well as execution. A plan longer than it fails with `planned trajectory exceeds max_steps` and `steps_executed` 0, without moving the arm. |
| `shared_high_level` | `move_synchronized(targets, tolerance=0.01, max_steps=120, strategy=None)` | `ExecutionResult` | Many ticks | Plan, execute, and verify synchronized targets for all arms. |
| `shared_high_level` | `open_gripper(*, arm='primary')` | `ExecutionResult` | Many ticks | Set the normalized gripper target to `1`. |
| `shared_high_level` | `close_gripper(*, arm='primary')` | `ExecutionResult` | Many ticks | Close with adapter contact-aware completion when available. |
| `shared_high_level` | `go_home(*, arm='primary')` | `ExecutionResult` | Many ticks | Servo to the arm home captured or configured by the harness. |

## Observations and perception

- Read the current goal from `get_task_context().language`. Read state from `get_robot_state()` or `get_observation().robot_state`.
- Each call to `get_task_context()` returns the current step budget in `.metadata` under `episode_max_steps`, `episode_steps_used` and `episode_steps_remaining`.
- `get_observation().cameras[name]` exposes `.rgb`, `.depth_m`, `.intrinsics`, `.camera_pose`, `.frame` and `.camera_axes`. Pass the **camera name string** to tools that accept `camera_name`.
- `SegmentationSet.segmentations` holds segments with `.mask`, `.score`, `.label` and `.box_xyxy`. Use a segmentation or its mask from the same camera. A point cloud has a `.points` array (N × 3), optional `.colors` and a `.frame`.
- `ObjectGeometry.pose` describes the fitted axes. `ObjectGeometry.extents` is a required NumPy array of shape `(3,)` with positive lengths in metres. Read it with `geometry.extents.tolist()`. For optional arrays, test `is None` explicitly. Multi-element arrays cannot serve as boolean conditions or the left operand of `or`.
- `GraspSet.grasps` holds candidates with `.pose` and `.score`. Selection can return `None`. Selection does not check joint limits or collisions.

The following example illustrates the argument order. Supply the query and camera name at runtime.

```python
def inspect_mask(camera_name, query):
    segments = segment_text(camera_name, query)
    if segments.ok and segments.segmentations:
        segment = segments.segmentations[0]
        cloud = mask_to_point_cloud(segment, camera_name)
        grasps = generate_grasps(camera_name, segment, max_candidates=5)
        return cloud, grasps
```

## State, motion and constructors

- `RobotState` exposes `.base_frame`, `.embodiment`, `.joint_positions[arm]`, `.joint_names[arm]`, `.end_effector_poses[arm]` and `.gripper_positions[arm]`. Joint dimensions depend on the robot. Lengths use metres, angles use radians.
- `Pose(position, quaternion_wxyz, frame)` uses a three-vector and a WXYZ quaternion. Use a pose or an absolute joint vector as the goal of `plan_motion`. Its optional `target_point_cloud` is in the robot base frame.
- `MotionStrategy()` uses the active benchmark defaults. Supply keyword overrides for `ik_solver`, `trajectory_planner`, `pose_planner`, `time_dilation_factor`, `interpolation_dt_s` or `maximum_trajectory_dt_s`. Unsupported providers return typed errors.
- A successful `IKResult` contains `.joint_positions`. A successful `PlanResult` contains `.trajectory`. Pass the planned trajectory to `execute_trajectory` before changing the start state. Direct joint servo calls do not plan collision-aware paths.
- `ArmCommand(mode, target, gripper_position=None, embodiment=...)` and `RobotAction(arms)` describe one control tick. Use the measured embodiment for hand-built commands and trajectories.
- `Trajectory(joint_positions, dt_s, joint_names, planner, collision_aware, expected_start, arm="primary", gripper_positions=None, embodiment=...)` describes one arm. `SynchronizedTrajectory` takes per-arm mappings and omits the arm keyword.

## Benchmark differences

Only the selected benchmark namespace is present. Read its `get_task_metadata()` and `get_controller_metadata()` and the provided environment instructions.

- RoboDojo exposes `robodojo`, six joints per controlled X5 arm, `primary` and `secondary`, and cameras `cam_head`, `cam_left_wrist`, `cam_right_wrist`. Both arms use `left_x5_base`. Default IK uses cuRobo with joint interpolation. Native collision-aware cuRobo planning moves one arm at a time.
- LIBERO-Pro exposes `libero`, one seven-joint Panda, `agentview` and `robot0_eye_in_hand`. Robosuite exposes `robosuite` and one or two arms. Check the configured providers and camera names in each environment.

## Results and errors

For results with status fields, `.ok` describes the tool call. A successful call can still leave the task incomplete.
Common codes include `invalid_request`, `no_segmentation`, `no_grasp`, `ik_failed`, `planning_failed`, `unsupported`, `provider_unavailable` and `timeout`.
A `provider_unavailable` error with `failure_kind="cuda_out_of_memory"` indicates GPU memory exhaustion.
Check `.terminated` and `.truncated` on step and execution results. Stop when either flag is set. A command can fail after partial motion.
The environment supplies the task verdict independently of the program's return value.
