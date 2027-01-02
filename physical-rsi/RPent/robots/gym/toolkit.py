"""RPent perception, VLA skills and scripted motion for a platform environment."""
from __future__ import annotations

from functools import partial
import json
from pathlib import Path
from threading import Lock
from typing import Annotated

import numpy as np
from pydantic import Field
from scipy.spatial.transform import Rotation

from clients.robot import CartesianDelta
from rpent.session import EnvState
from rpent.tools import ToolResult, iter_tools, tool
from rpent.tools.toolkit import Toolkit


Vector3 = Annotated[list[float], Field(min_length=3, max_length=3)]
Steps = Annotated[int, Field(gt=0)]


class GymToolkit(Toolkit):
    """Keep method decisions and records local; the executor owns controller conversion."""

    def __init__(self, *, runtime_kwargs, dashboard_events, memory, mode,
                 attempts_per_session, state_output_dir, recipe_tag, output_dir):
        super().__init__(dashboard_events=dashboard_events, memory=memory, state=EnvState(state_output_dir))
        self.env, self.vla = runtime_kwargs["env"], runtime_kwargs["vla"]
        self.sam3 = runtime_kwargs["sam3"]
        self.video = runtime_kwargs["video"]
        self.description = self.env.description
        self.output_dir, self.recipe_tag = Path(output_dir), recipe_tag
        self.attempts_per_session, self.attempt = attempts_per_session, 1
        self._solved, self._frames = False, []
        self._segment_lock, self._segment_index = Lock(), 0
        self._recipe_actions = set()
        if mode == "exploration":
            finish = self._tools["finish"]
            self.add_tool(finish.with_handler(partial(self._finish, finish)), replace=True)
        self.observation, _ = self.env.reset(replace_failed_job=mode == "exploration")
        self._remember(self.observation)
        self._publish_step(self._capture())

        for declaration in iter_tools(self):
            if declaration.name == "reset" and mode != "exploration":
                continue
            if declaration.name == "pi0_pick" and not self.vla.supports_pick:
                continue
            self.add_tool(declaration)
            if not declaration.readonly and declaration.name != "reset":
                self._recipe_actions.add(declaration.name)

    def _finish(self, original, **kwargs):
        budget = self.attempts_per_session
        if budget and not self.solved() and self.attempt < budget:
            return ToolResult(data={"error": "finish refused",
                "reason": f"{budget - self.attempt} attempts remain; archive this attempt and reset."})
        return original(**kwargs)

    def _remember(self, observation):
        self.observation = observation
        self._solved |= observation["task_success"] is True
        cameras = observation["cameras"]
        if self.video and cameras:
            self._frames.append(next(iter(cameras.values()))["rgb"].copy())

    def _done(self):
        return self._solved or self.observation["terminated"] or self.observation["truncated"]

    def _arm_name(self, arm):
        return arm or next(iter(self.observation["arms"]))

    def _arm(self, arm=""):
        return self.observation["arms"][self._arm_name(arm)]

    def _camera_name(self, camera, record):
        return camera or next(iter(record.extras["cameras"]))

    def _capture(self, command=None, result=None, elapsed_s=None):
        self.observation = self.env.raw_obs()
        self._solved |= self.observation["task_success"] is True
        arms = {name: {key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in state.items()} for name, state in self.observation["arms"].items()}
        cameras = {name: f"camera_{index}" for index, name in enumerate(self.observation["cameras"])}
        with self.state.record_step(state={"arms": arms}, terminated=self.observation["terminated"],
                truncated=self.observation["truncated"], command=command, result=result, elapsed_s=elapsed_s,
                extras={"task_success": self.observation["task_success"], "cameras": cameras,
                        "episode_steps_remaining": max(0, self.env.max_episode_steps - self.observation["step_count"]),
                        "episode_time_remaining_s": self.observation["episode_time_remaining_s"],
                        "task_language": self.description["task"]["instruction"]}) as step:
            for name, prefix in cameras.items():
                camera = self.observation["cameras"][name]
                if self.description["camera_rendering"]:
                    camera = self.env.render_camera(name, height=1024, width=1024)
                self.state.save(f"{prefix}.png", camera["rgb"], step=step)
                if "depth" in camera:
                    self.state.save(f"{prefix}_depth.npz", camera["depth"], step=step)
                if "intrinsics" in camera and "pose" in camera:
                    calibration = {key: camera[key] for key in ("intrinsics", "pose", "frame")}
                    calibration["camera_axes"] = self.description["observation"]["cameras"][name].get(
                        "camera_axes", "opencv")
                    self.state.save(f"{prefix}_metadata.json", calibration, step=step)
        return self.state.get(step)

    def get_env_state(self, *, command, result, elapsed_s):
        self._capture(command, result, elapsed_s)
        observed = self.view_env_state()
        observed.data["result"] = result
        return observed

    def solved(self) -> bool:
        return self._solved

    def close(self) -> None:
        super().close()
        if self._frames:
            self.state.save("episode.mp4", self._frames, step=None,
                            fps=1 / self.description["action"]["control_period_s"])

    def write_recipe(self, recipe_tag: str) -> str:
        records = self.state.records()
        last_reset = max((record.step_idx for record in records
            if (record.command or {}).get("action") == "reset" and not (record.result or {}).get("error")), default=-1)
        selected = [record for record in records if record.step_idx >= last_reset]
        if not any(record.extras.get("task_success") is True for record in selected):
            return ""
        events = []
        for record in selected:
            command = record.command
            if command and command["action"] in self._recipe_actions and not (record.result or {}).get("error"):
                events.append(((record.step_idx, -1), command))
            for name in sorted(record.artifacts):
                if name.startswith("segment_") and name.endswith(".json"):
                    segment = self.state.load(name, step=record.step_idx)
                    if segment["found"]:
                        command = {key: value for key, value in segment["command"].items() if key != "step"}
                        events.append(((record.step_idx, segment["index"]), command))
        events.sort(key=lambda item: item[0])
        path = self.output_dir / f"{recipe_tag}_recipe.jsonl"
        path.write_text("".join(json.dumps(command) + "\n" for _, command in events), encoding="utf-8")
        audit = self.output_dir / f"{recipe_tag}.json"
        if not audit.exists():
            audit.write_text(json.dumps({**self.description["task"], "task_success": True,
                "session_dir": str(self.state.artifact_path("episode.mp4", step=None).parent)}), encoding="utf-8")
        return path.name

    @tool(name="reset")
    def reset_episode(self, reason: str) -> ToolResult:
        """Archive the failed attempt, then restore the same initial scene for a new approach.

        Args:
            reason: Why this attempt failed and what will change next.
        """
        if self.solved():
            return ToolResult(data={"error": "task already solved; save lessons and finish"})
        if self.attempts_per_session and self.attempt >= self.attempts_per_session:
            return ToolResult(data={"error": "attempt budget spent; save handoff notes and finish"})
        archive = self.output_dir / "attempts"
        archive.mkdir(exist_ok=True)
        number = len(list(archive.glob("attempt_*_failed.json"))) + 1
        (archive / f"attempt_{number:03d}_failed.json").write_text(json.dumps({
            "reason": reason, "state": self.state.latest_record().to_blob(),
            "session_dir": str(self.state.artifact_path("episode.mp4", step=None).parent)}), encoding="utf-8")
        observation, _ = self.env.reset(replace_failed_job=True)
        self.attempt += 1
        self._solved = False
        self._remember(observation)
        return ToolResult(data={"attempt": self.attempt, "reason": reason})

    @tool(readonly=True)
    def view_env_state(self, step: int = -1) -> ToolResult:
        """Inspect a recorded state and its camera images; -1 selects the latest step.

        Args:
            step: Recorded step number, or -1 for the latest observation.
        """
        record = self.state.get(step)
        images = [self.state.load_bytes(f"{prefix}.png", step=record.step_idx)
                  for prefix in record.extras["cameras"].values()]
        return ToolResult(data={**record.to_blob(), "description": self.description}, images=images)

    @tool(readonly=True)
    def view_camera_meta(self, camera: str = "", step: int = -1) -> ToolResult:
        """Read the calibration of a recorded image in its declared reference frame.

        Args:
            camera: Environment camera name; empty selects the first available camera.
            step: Recorded step number, or -1 for latest.
        """
        record = self.state.get(step)
        name = self._camera_name(camera, record)
        prefix = record.extras["cameras"][name]
        return ToolResult(data={"camera": name, "step": record.step_idx,
                               **self.state.load(f"{prefix}_metadata.json", step=record.step_idx)})

    def _points(self, camera, step):
        record = self.state.get(step)
        name = self._camera_name(camera, record)
        prefix = record.extras["cameras"][name]
        depth = self.state.load(f"{prefix}_depth.npz", step=record.step_idx)
        meta = self.state.load(f"{prefix}_metadata.json", step=record.step_idx)
        matrix, pose = np.asarray(meta["intrinsics"]), np.asarray(meta["pose"])
        rows, cols = np.indices(depth.shape)
        points = np.stack(((cols - matrix[0, 2]) * depth / matrix[0, 0],
                           (rows - matrix[1, 2]) * depth / matrix[1, 1], depth), axis=-1)
        axes = meta.get("camera_axes")
        if axes is None:
            axes = self.description["observation"]["cameras"][name].get("camera_axes", "opencv")
        if axes == "usd":
            points *= (1, -1, -1)
        points = points @ Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix().T + pose[:3]
        points[(depth <= 0) | ~np.isfinite(depth)] = np.nan
        return points, meta["frame"], record, name, prefix

    @tool(readonly=True)
    def back_project(self, row: int, col: int, camera: str = "", step: int = -1) -> ToolResult:
        """Convert a recorded image pixel into a metric point using matching depth and calibration.

        Args:
            row: Image pixel row.
            col: Image pixel column.
            camera: Environment camera name; empty selects the first camera.
            step: Recorded step number, or -1 for latest.
        """
        points, frame, record, name, _ = self._points(camera, step)
        point = points[row, col]
        return ToolResult(data={"xyz": point.tolist() if np.isfinite(point).all() else None,
                               "frame": frame, "camera": name, "step": record.step_idx})

    @tool(readonly=True)
    def segment(self, prompt: str = "", camera: str = "", step: int = -1,
                point: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None,
                min_score: float = 0.2) -> ToolResult:
        """Segment a recorded image and localize the mask in its reported frame.

        Args:
            prompt: Object description; use either prompt or point.
            camera: Environment camera name; empty selects the first camera.
            step: Recorded step number, or -1 for latest.
            point: Optional positive image pixel [row, col].
            min_score: Minimum accepted mask score.
        """
        points, frame, record, name, prefix = self._points(camera, step)
        result = self.sam3.segment(self.state.load_bytes(f"{prefix}.png", step=record.step_idx),
                                   text_prompt=prompt or None, point=point, min_score=min_score)
        xyz = None
        images = []
        if result.found:
            selected = points[result.mask]
            selected = selected[np.isfinite(selected).all(axis=1)]
            if len(selected):
                xyz = np.median(selected, axis=0).tolist()
            overlay = self.state.load(f"{prefix}.png", step=record.step_idx).copy()
            overlay[result.mask] = (overlay[result.mask] * .5 + np.array([0, 255, 0]) * .5).astype(np.uint8)
        with self._segment_lock:
            index = self._segment_index
            self._segment_index += 1
        command = {"action": "segment", "prompt": prompt, "camera": name,
                   "step": record.step_idx, "point": point, "min_score": min_score}
        data = {"found": result.found, "score": result.score, "box": result.box,
                "xyz": xyz, "frame": frame, "camera": name, "step": record.step_idx,
                "reason": result.reason, "index": index, "command": command}
        self.state.save(f"segment_{index:03d}.json", data, step=record.step_idx)
        if result.found:
            image_name = f"segment_{index:03d}.png"
            self.state.save(image_name, overlay, step=record.step_idx)
            images.append(self.state.load_bytes(image_name, step=record.step_idx))
        return ToolResult(data=data, images=images)

    def _cartesian_step(self, translation, rotation, gripper, arm, **options):
        self.raise_if_cancelled()
        observation, *_ = self.env.step(CartesianDelta(
            translation, rotation, arm=self._arm_name(arm), gripper_opening=(1.0 - gripper) / 2.0), **options)
        self._remember(observation)

    @staticmethod
    def _angles(quaternion):
        matrix = Rotation.from_quat(quaternion).as_matrix()
        return np.array([np.arctan2(matrix[1, 2], -matrix[2, 2]), np.arctan2(matrix[1, 0], matrix[0, 0])])

    def _servo(self, xyz, pitch, yaw, gripper, step_clip, pitch_step, yaw_step, tol, ori_tol, max_steps, arm,
               *, target_rotation=None, rotation_step=.08, **options):
        target = np.asarray(xyz)
        norm_order = 2 if target_rotation is not None else np.inf
        angle_limits = np.array([pitch_step, 0., yaw_step])

        def orientation_error(quaternion, angles):
            if target_rotation is not None:
                return (target_rotation * Rotation.from_quat(quaternion).inv()).as_rotvec()
            errors = np.array([0 if pitch is None else pitch - angles[0], 0.,
                               0 if yaw is None else yaw - angles[1]])
            return (errors + np.pi) % (2 * np.pi) - np.pi

        steps, drift = 0, 0.0
        for _ in range(max_steps):
            state = self._arm(arm)
            quaternion = state["quaternion"]
            errors = orientation_error(quaternion, self._angles(quaternion))
            angle = np.linalg.norm(errors, ord=norm_order)
            delta = target - np.asarray(state["position"])
            distance = float(np.linalg.norm(delta))
            drift = max(drift, distance)
            if distance < tol and angle < ori_tol:
                break
            if target_rotation is None:
                rotation = np.clip(errors, -angle_limits, angle_limits)
            else:
                rotation = errors * (rotation_step / angle) if angle > rotation_step else errors
            self._cartesian_step(np.clip(delta, -step_clip, step_clip).tolist(), rotation.tolist(),
                                 gripper, arm, **options)
            steps += 1
            if self._done():
                break
        final = self._arm(arm)
        final_quat = final["quaternion"]
        final_angles = self._angles(final_quat)
        final_errors = orientation_error(final_quat, final_angles)
        angle = float(np.linalg.norm(final_errors, ord=norm_order))
        distance = float(np.linalg.norm(np.asarray(final["position"]) - target))
        data = {"arm": self._arm_name(arm), "frame": final["frame"], "steps_used": steps,
            "final_eef_pos": np.asarray(final["position"]).tolist(), "final_dist_m": distance,
            "final_pitch": float(final_angles[0]), "final_yaw": float(final_angles[1]),
            "max_pos_drift_m": max(drift, distance), "converged": distance < tol and angle < ori_tol,
            "task_success": self.observation["task_success"]}
        if target_rotation is None:
            data["orientation_error"] = final_errors[[0, 2]].tolist()
        else:
            data.update(final_quaternion=np.asarray(final_quat).tolist(), orientation_error_rad=angle,
                        orientation_error=final_errors.tolist())
        return ToolResult(data=data)

    @tool
    def move_to(self, xyz: Vector3, *, max_steps: Steps = 80, gripper: float = -1., step_clip: float = .025,
                tol: float = .012, target_yaw: float | None = None, yaw_step_clip: float = .1,
                yaw_tol: float = .02, arm: str = "") -> ToolResult:
        """Servo to XYZ in the selected arm's reported pose frame; optionally control yaw.

        Args:
            xyz: Target position in metres.
            max_steps: Control-step budget.
            gripper: -1 opens and +1 closes.
            step_clip: Per-axis translation cap in metres.
            tol: Position tolerance in metres.
            target_yaw: Optional absolute yaw in radians.
            yaw_step_clip: Per-step yaw cap in radians.
            yaw_tol: Yaw tolerance in radians.
            arm: Environment arm name; empty selects the first arm.
        """
        return self._servo(xyz, None, target_yaw, gripper, step_clip, .08, yaw_step_clip,
                           tol, yaw_tol, max_steps, arm)

    @tool
    def move_pose(self, xyz: Vector3, *, target_pitch: float | None = None, target_yaw: float | None = None,
                  gripper: float = -1., step_clip: float = .02, pitch_step: float = .08,
                  yaw_step: float = .08, tol: float = .012, ori_tol: float = .05,
                  max_steps: Steps = 150, arm: str = "") -> ToolResult:
        """Servo position and wrist tilt/yaw together in the reported arm frame.

        Args:
            xyz: Target position in metres.
            target_pitch: Optional gripper tilt around the frame X axis, radians.
            target_yaw: Optional yaw around the frame Z axis, radians.
            gripper: -1 opens and +1 closes.
            step_clip: Per-axis translation cap in metres.
            pitch_step: Per-step tilt cap in radians.
            yaw_step: Per-step yaw cap in radians.
            tol: Position tolerance in metres.
            ori_tol: Angular tolerance in radians.
            max_steps: Control-step budget.
            arm: Environment arm name; empty selects the first arm.
        """
        return self._servo(xyz, target_pitch, target_yaw, gripper, step_clip, pitch_step,
                           yaw_step, tol, ori_tol, max_steps, arm)

    @tool
    def rotate_wrist(self, *, target_yaw: float | None = None, delta_yaw: float | None = None,
                     gripper: float = 1., max_steps: Steps = 40, tol: float = .02,
                     step_clip: float = .1, pos_tol: float = .03, arm: str = "") -> ToolResult:
        """Rotate about the reported frame Z axis while holding the entry position.

        Args:
            target_yaw: Absolute yaw in radians.
            delta_yaw: Relative yaw in radians, when target_yaw is omitted.
            gripper: -1 opens and +1 closes.
            max_steps: Control-step budget.
            tol: Angular tolerance in radians.
            step_clip: Per-step angular cap in radians.
            pos_tol: Allowed position drift in metres.
            arm: Environment arm name; empty selects the first arm.
        """
        state = self._arm(arm)
        target = target_yaw if target_yaw is not None else self._angles(state["quaternion"])[1] + delta_yaw
        result = self._servo(state["position"], None, target, gripper, .025, step_clip, step_clip,
                             .012, tol, max_steps, arm)
        result.data["position_hold_ok"] = result.data["max_pos_drift_m"] <= pos_tol
        return result

    @tool
    def rotate_pitch(self, *, target_pitch: float | None = None, delta_pitch: float | None = None,
                     gripper: float = 1., max_steps: Steps = 40, tol: float = .02,
                     step_clip: float = .1, pos_tol: float = .03, arm: str = "") -> ToolResult:
        """Tilt about the reported frame X axis while holding entry position and yaw.

        Args:
            target_pitch: Absolute gripper tilt in radians.
            delta_pitch: Relative tilt in radians, when target_pitch is omitted.
            gripper: -1 opens and +1 closes.
            max_steps: Control-step budget.
            tol: Angular tolerance in radians.
            step_clip: Per-step angular cap in radians.
            pos_tol: Allowed position drift in metres.
            arm: Environment arm name; empty selects the first arm.
        """
        state = self._arm(arm)
        pitch, yaw = self._angles(state["quaternion"])
        target = target_pitch if target_pitch is not None else pitch + delta_pitch
        result = self._servo(state["position"], target, yaw, gripper, .025, step_clip, step_clip,
                             .012, tol, max_steps, arm)
        result.data["position_hold_ok"] = result.data["max_pos_drift_m"] <= pos_tol
        return result

    @tool
    def set_gripper(self, *, gripper: float = -1., steps: Steps = 5, arm: str = "") -> ToolResult:
        """Drive the gripper while holding the current end-effector pose.

        Args:
            gripper: -1 opens and +1 closes.
            steps: Control-step budget.
            arm: Environment arm name; empty selects the first arm.
        """
        executed = 0
        for _ in range(steps):
            self._cartesian_step([0., 0., 0.], [0., 0., 0.], gripper, arm)
            executed += 1
            if self._done():
                break
        return ToolResult(data={"steps_used": executed, "arm": self._arm_name(arm),
            "gripper_position": float(np.asarray(self._arm(arm)["gripper_position"]).item()),
            "task_success": self.observation["task_success"]})

    @tool
    def release(self, *, max_steps: Steps = 20, arm: str = "") -> ToolResult:
        """Open the gripper while holding the current end-effector pose.

        Args:
            max_steps: Control-step budget.
            arm: Environment arm name; empty selects the first arm.
        """
        return self.set_gripper(gripper=-1., steps=max_steps, arm=arm)

    def _vla_chunk(self, prompt, *, stop=None):
        self.raise_if_cancelled()
        frames = []
        if self._done():
            return frames
        for commands in self.vla.commands(self.env, prompt):
            self.raise_if_cancelled()
            observation, *_ = self.env.step(*commands)
            self._remember(observation)
            frames.append(observation)
            if (stop is not None and stop(observation)) or self._done():
                break
        return frames

    @tool
    def pi0_pick(self, prompt: str, *, max_chunks: Steps = 24, lift_thresh: float = .05,
                 gripper_closed_thresh: float = .75, gripper_open_thresh: float = 0.,
                 descent_thresh: float = .1, arm: str = "") -> ToolResult:
        """Run a closed-loop VLA grasp, detecting descent, re-ascent and gripper closure.

        Args:
            prompt: Grasp instruction for the configured policy.
            max_chunks: Prediction-chunk budget.
            lift_thresh: Required ascent after the lowest position, metres.
            gripper_closed_thresh: Maximum normalized opening for a held object; 0 closed, 1 open.
            gripper_open_thresh: Minimum normalized opening for a held object.
            descent_thresh: Required initial descent, metres along the arm frame Z axis.
            arm: Arm used for grasp evidence; empty selects the first arm.
        """
        start_z = float(self._arm(arm)["position"][2])
        minimum, peak = start_z, start_z
        success, chunks = False, 0
        for _ in range(max_chunks):
            frames = self._vla_chunk(prompt)
            chunks += 1
            for frame in frames:
                state = frame["arms"][self._arm_name(arm)]
                z, grip = float(state["position"][2]), float(np.asarray(state["gripper_position"]).item())
                if z < minimum:
                    minimum, peak = z, z
                else:
                    peak = max(peak, z)
                success |= (start_z - minimum >= descent_thresh and peak - minimum >= lift_thresh
                            and gripper_open_thresh <= grip < gripper_closed_thresh)
            if success or self._done():
                success |= self.solved()
                break
        return ToolResult(data={"success": success, "task_success": self.observation["task_success"],
                               "chunks_used": chunks, "post_min_ascent_m": peak - minimum})

    @tool
    def pi0_doubled(self, prompt: str, *, max_chunks: Steps = 20) -> ToolResult:
        """Run a bounded VLA contact skill; task_success remains the benchmark verdict.

        Args:
            prompt: Contact-skill instruction for the configured policy.
            max_chunks: Prediction-chunk budget.
        """
        chunks = 0
        for _ in range(max_chunks):
            self._vla_chunk(prompt)
            chunks += 1
            if self._done():
                break
        return ToolResult(data={"chunks_used": chunks, "task_success": self.observation["task_success"]})
