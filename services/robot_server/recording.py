"""The single owner of episode metadata, control records, media and results."""
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from uuid import uuid4

from services.common.artifacts import write_json

logger = logging.getLogger(__name__)


def task_output_directory(root, benchmark, task):
    from cap_harness.artifacts import _component, slug

    return Path(root) / _component(benchmark) / _component(task.suite_name) / slug(task.task_name)


def execution_feedback(root, outcome):
    """Index completed frames, including those left by a timed-out worker."""
    execution = {"ok": outcome["execution_ok"], "steps_executed": outcome["steps_executed"],
                 "termination_reason": outcome["termination_reason"], "error": outcome["error"]}
    artifacts = {"outcome": "outcome.json", "policy_result": outcome["policy_result"]}
    frames = []
    for path in sorted((root / "media/keyframes").glob("*/metadata.json")):
        frame = json.loads(path.read_text(encoding="utf-8"))
        depth = {name: (path.parent / camera["depth"]).relative_to(root).as_posix()
                 for name, camera in frame["cameras"].items() if "depth" in camera}
        if depth:
            frame["depth"] = depth
        frame["cameras"] = {name: (path.parent / camera["rgb"]).relative_to(root).as_posix()
                            for name, camera in frame["cameras"].items()}
        frames.append(frame)
    if frames:
        artifacts["keyframes"] = "media/keyframes.json"
        write_json(root / artifacts["keyframes"], {"frames": frames})
    if (root / "trace/events.jsonl").is_file():
        artifacts["trace"] = "trace/events.jsonl"
    overlays = [{"image": path.with_suffix(".png").relative_to(root).as_posix(),
                 "metadata": path.relative_to(root).as_posix()}
                for path in sorted((root / "media/overlays").glob("*.json"))
                if path.with_suffix(".png").is_file()]
    if overlays:
        artifacts["overlays"] = "media/overlays.json"
        write_json(root / artifacts["overlays"], {"overlays": overlays})
    failures = root / "logs/tool-failures.json"
    if failures.is_file():
        artifacts["tool_failures"] = "logs/tool-failures.json"
        calls = json.loads(failures.read_text(encoding="utf-8"))
        execution["tool_failure_count"] = len(calls)
        if calls:
            execution["last_tool_failure"] = calls[-1]
    return {"execution": execution, "artifacts": artifacts}


class EpisodeRecording:
    def __init__(self, parent, *, capture_videos=True, policy_result_path="policy-result.json"):
        from cap_harness.artifacts import RunTiming, Serializer

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        self.root = Path(parent) / f"run-{stamp}-{uuid4().hex[:8]}"
        self.root.mkdir(parents=True)
        self.serializer, self.timing = Serializer(self.root), RunTiming()
        self.policy_result_path = policy_result_path
        self.capture_videos = capture_videos
        self.started = time.monotonic()
        self.steps = None
        self.writers, self.video_frames, self.last_images = {}, {}, {}
        self.keyframe_index = 0
        self.cumulative_reward = 0.0

    def prepare(self, episode):
        task, spec = episode.spec.task, episode.spec
        self.identity = {"schema_version": "1.0", "run_id": self.root.name,
            "benchmark": episode.wrapper.benchmark, "suite": task.suite_name,
            "task_name": task.task_name, "seed": spec.seed,
            "init_mode": spec.init_mode, "control_mode": spec.control_mode,
            "capture": {"max_steps": spec.max_steps, "camera_width": spec.camera_width,
                        "camera_height": spec.camera_height, "videos": self.capture_videos},
            "status": "in_progress", "started_at": datetime.now(timezone.utc).isoformat()}
        self.serializer.dump(self.root / "run.json", self.identity)
        (self.root / "episode").mkdir()
        self.steps = (self.root / "episode/steps.jsonl").open("w", encoding="utf-8")

    def measure(self, name):
        return self.timing.measure(name)

    def on_reset(self, episode, observation, info):
        self.frequency = 1.0 / episode.env.action_spec().control_period_s
        self.observation_spec = episode.env.observation_spec()
        self.media_fields = set(self.observation_spec.media_fields)
        self.serializer.dump(self.root / "episode/reset.json", {
            "seed": episode.spec.seed, "action_spec": episode.env.action_spec(),
            "observation_spec": self.observation_spec,
            "observation": {key: value for key, value in observation.items()
                            if key not in self.media_fields}, "info": info})
        self._capture(episode, observation)
        self.keyframe(episode, "reset", reset_observation=observation)

    def _step_fields(self, step_index, reward):
        return {"reward": reward}

    def on_step(self, episode, action, transition):
        observation, reward, terminated, truncated, _ = transition
        self.cumulative_reward += reward or 0.0
        with self.measure("record_step"):
            state = {key: value for key, value in observation.items()
                     if key not in self.media_fields}
            record = {"step_index": episode.state.step_count, "action": action,
                "robot_state": state, **self._step_fields(episode.state.step_count, reward),
                "terminated": terminated, "truncated": truncated}
            self.steps.write(json.dumps(self.serializer.encode(record, self.root / "episode/arrays")) + "\n")
            self.steps.flush()
            self._capture(episode, observation)

    def _capture(self, episode, observation):
        self.last_images = episode.wrapper.images(observation)
        if not self.capture_videos:
            return
        import imageio.v2 as imageio
        from cap_harness.artifacts import _component

        with self.measure("video_encode"):
            for name, frame in self.last_images.items():
                if name not in self.writers:
                    directory = self.root / "media/videos"
                    directory.mkdir(parents=True, exist_ok=True)
                    self.writers[name] = imageio.get_writer(
                        directory / f".{_component(name)}.partial.mp4",
                        fps=self.frequency, codec="libx264", macro_block_size=None)
                    self.video_frames[name] = 0
                self.writers[name].append_data(frame)
                self.video_frames[name] += 1

    def keyframe(self, episode, label, *, tool_index=None, reset_observation=None):
        """Save RGB frames and one matching depth map at reset."""
        if not self.last_images:
            return
        import imageio.v2 as imageio
        import numpy as np
        from cap_harness.artifacts import _component, slug

        with self.measure("keyframe"):
            self.keyframe_index += 1
            directory = self.root / "media/keyframes" / f"{self.keyframe_index:06d}-{slug(label)}"
            directory.mkdir(parents=True)
            cameras = {}
            for name, frame in self.last_images.items():
                filename = f"{_component(name)}.png"
                imageio.imwrite(directory / filename, frame, compress_level=1)
                cameras[name] = {"rgb": filename}
            if reset_observation is not None:
                for name in cameras:
                    field = self.observation_spec.cameras[name].get("depth")
                    if field is not None and reset_observation.get(field) is not None:
                        depth = directory / f"{_component(name)}-depth.npy"
                        np.save(depth, reset_observation[field], allow_pickle=False)
                        cameras[name]["depth"] = depth.name
                        break
            metadata = {"label": label, "step_index": episode.state.step_count, "cameras": cameras}
            if tool_index is not None:
                metadata["tool_index"] = tool_index
            self.serializer.dump(directory / "metadata.json", metadata)

    def close_resources(self, result):
        """Try every open resource once, returning the first cleanup exception."""
        from cap_harness.artifacts import _component

        failure = None
        if self.steps is not None:
            try:
                self.steps.close()
            except BaseException as exc:
                failure = exc
                result.cleanup_errors.append(f"steps close: {type(exc).__name__}: {exc}")
                logger.exception("Step recording cleanup failed")
        for name, writer in self.writers.items():
            try:
                writer.close()
                directory = self.root / "media/videos"
                (directory / f".{_component(name)}.partial.mp4").replace(directory / f"{_component(name)}.mp4")
            except BaseException as exc:
                if failure is None:
                    failure = exc
                result.cleanup_errors.append(f"video {name}: {type(exc).__name__}: {exc}")
                logger.exception("Video cleanup failed: %s", name)
        return failure

    def _outcome(self, result, episode):
        timing = self.timing.snapshot(wall_s=time.monotonic() - self.started)
        return {
            "schema_version": "1.0", "execution_ok": result.execution_ok,
            "task_success": result.task_success, "protocol_success": result.protocol_success,
            "max_episode_steps": episode.spec.max_steps,
            "max_episode_time_s": episode.spec.max_episode_time_s,
            "online_time_s": episode.state.online_time_s,
            "steps_executed": episode.state.step_count, "cumulative_reward": self.cumulative_reward,
            "environment_terminated": episode.state.terminated, "environment_truncated": episode.state.truncated,
            "termination_reason": result.termination_reason, "error": result.error,
            "policy_result": self.policy_result_path,
            "timing": timing, "wall_duration_s": timing["wall_s"],
            "cleanup_errors": result.cleanup_errors}

    def finish(self, result, execution, episode):
        from cap_harness.artifacts import _sha256

        try:
            self.keyframe(episode, "final")
        except BaseException as exc:
            result.cleanup_errors.append(f"final keyframe: {type(exc).__name__}: {exc}")
            logger.exception("Final keyframe save failed")
            result.execution_ok = False
            if result.error is None:
                result.error = {"type": type(exc).__name__, "message": str(exc)}
        if self.video_frames:
            self.serializer.dump(self.root / "media/video-index.json", {
                "fps": self.frequency, "frames": self.video_frames})
        if result.protocol_evidence is not None:
            self.serializer.dump(self.root / "evaluation/protocol.json", result.protocol_evidence)
        self.serializer.dump(self.root / self.policy_result_path, execution.value if execution is not None else None)
        outcome = self._outcome(result, episode)
        self.serializer.dump(self.root / "outcome.json", outcome)
        feedback = {**result.feedback, **execution_feedback(self.root, outcome)}
        if feedback.get("environment") is None:
            feedback["environment"] = {"seed": episode.spec.seed, "task_success": result.task_success}
        self.serializer.dump(self.root / "feedback.json", feedback)
        self.identity.update(status="finalized", finished_at=datetime.now(timezone.utc).isoformat())
        self.serializer.dump(self.root / "run.json", self.identity)
        files = []
        for path in sorted(self.root.rglob("*")):
            if path.is_file() and path.name != "manifest.json":
                files.append({"path": path.relative_to(self.root).as_posix(),
                              "size_bytes": path.stat().st_size, "sha256": _sha256(path)})
        self.serializer.dump(self.root / "manifest.json", {"schema_version": "1.0", "files": files})
