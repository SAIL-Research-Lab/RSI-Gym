# Gym robot primitives

Submitted Python fragments share one namespace and one robot session. Use `math` and the restricted `np`. In the workspace shell, each `npz_key` in `observation.json` indexes an array in the adjacent `arrays.npz`.

- `get_instruction()` returns the robot task.
- `get_observation()` returns a detached observation. `arms` maps arm names to measured joint positions, gripper position, and end-effector position and quaternion in the arm's reported `frame`. `vision` maps camera names to RGB and other available public camera fields.
- `step(action)` advances one control interval. It returns `(observation, reward, terminated, truncated, info)`. Reward and `info["success"]` report task completion.
- `reset()` restores the same layout in Playground. It returns `(observation, info)`. Python variables, cumulative steps and used submissions persist. Test permits only the initial reset performed by the host.

`episode_time_remaining_s` in the observation is the server's remaining time at capture, or -1 for no deadline. Model calls count toward the deadline.

## RoboDojo native actions

When `state` is present, pass both arms' `arm_joint_state` or `ee_pose` plus both grippers' `ee_joint_state` to `step`. Use the `left_` and `right_` prefixes and the shapes in `state`. Native poses use world metres and WXYZ quaternions. Grippers use a single command from 0 (closed) to 1 (open). Read `arms[arm]["gripper_position"]` for the measured opening.

```python
obs = get_observation()
step(obs["action"])  # Hold the current joints and gripper commands.
```

Camera `color` and `rgb` are the same image. `intrinsics` and `world_from_camera` give calibration and pose. Depth is in metres.

## Gym arm commands

On the dual X5, `primary` is left and `secondary` is right. Gym poses use the grasp center in the arm's base frame and XYZW quaternions. The center is 0.145 m along the native EE frame's local +X axis.

Pass a command dictionary or a list of dictionaries to `step`. A list commands multiple arms in a single control interval. Read the available arm names from the observation.

| Command `type` | Fields |
|---|---|
| `joint_target` | `joint_target` is a vector of absolute joint angles in radians. |
| `cartesian_delta` | `translation` is a three-vector in metres. `rotation` is a rotation vector in radians. Both use the reported arm pose frame. |
| `cartesian_target` | `position` is in metres and `quaternion` is in XYZW order. Both use the reported arm pose frame. |

Set `arm` for a multi-arm robot. The optional `gripper_opening` field ranges from 0 (closed) to 1 (open). An absolute target can take multiple control intervals to reach.

```python
obs = get_observation()
arm = list(obs["arms"])[0]
step({"type": "joint_target", "arm": arm,
      "joint_target": obs["arms"][arm]["joint_positions"]})
```
