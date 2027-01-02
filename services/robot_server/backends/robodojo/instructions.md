Read the specific task instruction from the initial observation or task context.
The task name alone may omit the target or other constraints.
Give every CaP worker these X5 instructions, including replacement workers.
Use public sensors and tools; do not inspect simulator internals, native
reward/success predicates, ground truth or asset geometry.

The controlled X5 arms are `primary` (left) and `secondary` (right), six joints
each; support arms are managed by the environment. Public end-effector and camera
poses use `left_x5_base`; right-arm IK frame conversion is handled internally.
Public end-effector states and pose targets refer to the grasp centre between the
fingers; the platform handles its fixed offset from the native end link. X5 keeps
its native axes: +X points toward the fingertips and the jaws open along +/-Y.
Sensor positions are metres and sensor pose quaternions are WXYZ.

Adapting CaP grasp examples to X5

Apply these checks in the first program and each revision.

- The `downward` fallback in ASPIRE's `grasp.md` copies the current wrist
  quaternion. On X5 the fingers can start horizontal. Save the initial pose
  for returning home. For a hand-built top-down grasp, check that local +X
  (`pose.as_matrix()[:3, 0]`) points along base -Z. For example, with
  `s = 0.5 ** 0.5`, WXYZ `(s, 0, s, 0)` points down and opens along base Y.
  Choose yaw and a contact point from observations so the fingers can straddle
  the object. The object centre can be empty. Keep backend grasp poses as given.
- Grasp scores and `select_grasp` do not test reachability. Test each candidate
  for both `primary` and `secondary` in `left_x5_base` before committing to a
  pick. Include approach, grasp, lift, transit and placement in order.

```python
def first_unreachable(arm, stages):
    q = get_robot_state().joint_positions[arm]
    for name, pose in stages:
        ik = solve_ik(pose, arm=arm, seed_joints=q)
        if not ik.ok:
            return name
        q = ik.joint_positions
    return None
```

- Choose a feasible arm and grasp together. If neither arm reaches every
  endpoint, try other candidates or another target when the goal permits it.
  IK checks endpoints only. Pass `arm=arm` to each planning, motion and
  gripper call. Omitting it in `move_to_pose` or `close_gripper` selects
  `primary`.
- After lifting, verify that the object moved with the gripper before carrying
  it. Compare fresh object observations before and after the lift. Cross-check
  `get_robot_state().gripper_positions[arm]` and the corresponding wrist view.
  A successful close can leave the fingers empty. Record the arm, failed stage,
  tool error and observed grasp evidence in `result`.

Sensors and motion

RGB-D cameras with calibration are `cam_head` (default scene view),
`cam_left_wrist` and `cam_right_wrist`. Use `cam_head`, not LIBERO's `agentview`,
for scene exploration. Their poses use USD camera axes (forward `-Z`, up `+Y`).
Depth is positive in metres. Use `mask_to_point_cloud(mask, camera_name,
target_frame=...)` for back-projection. For a manual projection, compute the
pinhole point from intrinsics, then negate its camera-space Y and Z before
applying `camera_pose`. One control step is 0.04 s (25 Hz).

Only `joint_position` control is supported. Default motion uses native X5 cuRobo IK
and joint interpolation. Optional native X5 cuRobo trajectory and integrated pose
planning use public RGB-D obstacles and hold the other arm as an obstacle. They
run inside the robot worker; no external Panda/YAM planner configuration is needed.
The default interpolation does not check the moving path for collisions.

For free-space transit, explicitly use
`MotionStrategy(ik_solver="curobo", trajectory_planner="curobo")`, or
`MotionStrategy(ik_solver="curobo", pose_planner="curobo-integrated")`.
PyRoki is not configured for X5. Plan one arm at a time. Use interpolation for
intentional grasp/place contact. Pass the observed manipulation target as
`target_point_cloud` to `plan_motion`; it is excluded from the static scene and,
with a closing/closed gripper command, attached as a conservative observed payload.
Update that cloud after lifting. A planning failure is returned explicitly, with
no fallback to interpolation. Inspect `robodojo.get_controller_metadata()` for
available backends. `generate_grasps` already returns X5 +X-forward TCP poses;
`select_grasp` uses the same convention. The Contact-GraspNet gripper-base offset
is already converted to the contact centre; do not rotate or offset these poses again.

CaP programs only:
- Read the goal via `get_task_context().language`, state via `get_robot_state()`,
  and RGB-D/calibration via `get_observation().cameras`. Public metadata tools are
  `robodojo.get_task_metadata()` and `robodojo.get_controller_metadata()`.
  Programs must not import, create or reset the simulator.
- Joint targets are absolute radians. Use
  `ArmCommand("joint_position", joint_values, embodiment="robodojo")`.
  CaP grippers use 0=closed and 1=open.
- Prefer `plan_motion(...)` followed by `execute_trajectory(plan.trajectory)`,
  or `move_to_pose` / `move_to_joints`; inspect returned `ok`, errors and terminal flags.
- Hand-built trajectories require `dt_s=0.04`, the selected arm's measured joint
  names, the full measured `expected_start` state and `embodiment="robodojo"`.
