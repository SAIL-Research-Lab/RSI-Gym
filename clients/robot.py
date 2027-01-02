"""Native cap-harness command syntax backed by the Physical RSI API."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tarfile
import time
import tempfile
import errno
from contextlib import contextmanager
from dataclasses import KW_ONLY, dataclass
from fnmatch import fnmatch
from typing import ClassVar, Sequence
from urllib.parse import quote, urlencode
from urllib.error import URLError
from uuid import uuid4
from http.client import IncompleteRead

from .http import HttpClient, RequestError
from services.common.artifacts import is_depth_artifact
from services.common.telemetry import current_context, Span


TERMINAL_JOB_STATES = {"succeeded", "failed", "cancelled"}


def episode_summary(feedback, root=None):
    """Use job-relative paths for platform.read and local paths for native tools."""
    run = Path(feedback["run_dir"])
    if root is not None:
        run = Path(root) / run
    environment = feedback.get("environment") or {}
    execution = feedback.get("execution") or {}
    return {"seed": environment.get("seed"), "task_success": environment.get("task_success"),
            "execution_ok": execution.get("ok"),
            **{key: execution[key] for key in ("steps_executed", "termination_reason", "error",
                                               "tool_failure_count", "last_tool_failure") if key in execution},
            "feedback_path": (run / "feedback.json").as_posix(),
            **{f"{key}_path": (run / value).as_posix() for key, value in feedback.get("artifacts", {}).items()
               if key in {"keyframes", "tool_failures", "trace", "overlays"}}}


def job_feedback(record):
    """Select the job fields needed for agent feedback."""
    fields = ("job_id", "status", "stop_reason", "error_type", "error", "cleanup_error", "usage_error")
    summary = {field: record[field] for field in fields if field in record}
    episodes = (record.get("result") or {}).get("feedback")
    if record.get("metered") and episodes:
        summary["episodes"] = [episode_summary(episode) for episode in episodes]
    return summary


def encode_arrays(value):
    """Encode numeric sensor arrays without expanding images into JSON lists."""
    import numpy as np

    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biuf":
            raise ValueError("robot transport supports numeric arrays only")
        return {"__array__": base64.b64encode(value.tobytes()).decode("ascii"),
                "dtype": value.dtype.str, "shape": list(value.shape)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: encode_arrays(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode_arrays(item) for item in value]
    return value


def decode_arrays(value):
    """Decode bounded numeric arrays received through job control."""
    import math
    import numpy as np

    if isinstance(value, dict) and "__array__" in value:
        dtype, shape = np.dtype(value["dtype"]), value["shape"]
        if (dtype.kind not in "biuf" or not isinstance(shape, list) or len(shape) > 8
                or any(type(size) is not int or size < 0 for size in shape)):
            raise ValueError("invalid robot array dtype or shape")
        expected = math.prod(shape) * dtype.itemsize
        if expected > 64 * 1024 * 1024:
            raise ValueError("robot array exceeds transport limit")
        raw = base64.b64decode(value["__array__"], validate=True)
        if len(raw) != expected:
            raise ValueError("robot array byte count differs from its shape")
        return np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
    if isinstance(value, dict):
        return {key: decode_arrays(item) for key, item in value.items()}
    if isinstance(value, list):
        return [decode_arrays(item) for item in value]
    return value


@contextmanager
def publication_lock(destination):
    """Serialize publication across processes sharing an output directory."""
    path = destination.parent / ("." + destination.name + ".artifacts.lock")
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            if path.stat().st_size == 0:
                lock.write(b"\0")
                lock.flush()
            while True:
                try:
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                        raise
                    time.sleep(.01)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock, fcntl.LOCK_UN)


@dataclass(frozen=True)
class JointTarget:
    """Absolute joint positions in radians for one arm."""
    joint_target: Sequence[float]
    _: KW_ONLY
    arm: str | None = None
    gripper_opening: float | None = None
    type: ClassVar[str] = "joint_target"


@dataclass(frozen=True)
class CartesianDelta:
    """Translation in metres and a rotation vector in radians in the arm pose frame."""
    translation: Sequence[float]
    rotation: Sequence[float]
    _: KW_ONLY
    arm: str | None = None
    gripper_opening: float | None = None
    type: ClassVar[str] = "cartesian_delta"


@dataclass(frozen=True)
class CartesianTarget:
    """Absolute position in metres and XYZW orientation in the reported arm pose frame."""
    position: Sequence[float]
    quaternion: Sequence[float]
    _: KW_ONLY
    arm: str | None = None
    gripper_opening: float | None = None
    type: ClassVar[str] = "cartesian_target"


class RobotControl:
    """A control connection bound once to one job and, when present, one trial."""

    def __init__(self, client, job):
        self._client, self._job = client, dict(job)

    @property
    def job(self):
        """Return the receipt for job management without changing this connection."""
        return dict(self._job)

    def status(self):
        return self._client.request(f"/v1/jobs/{self._job['job_id']}")

    def call(self, operation, *args, **kwargs):
        response = self._client.request(f"/v1/jobs/{self._job['job_id']}/control", encode_arrays({
            "operation": operation, "args": args, "kwargs": kwargs,
            "trial_id": self._job.get("trial_id")}))
        return decode_arrays(response)

    def step(self, *commands: JointTarget | CartesianDelta | CartesianTarget):
        """Execute all arm commands in one control step."""
        return self.call("env.step", [{"type": command.type, **vars(command)} for command in commands])


class RobotClient(HttpClient):
    """Job transport and byte-preserving artifact download or file sharing."""

    def __init__(self, url, *, artifacts=None, execution_token=None):
        super().__init__(url, execution_token=execution_token)
        self.artifact_mode = artifacts if artifacts is not None else os.environ.get("PHYSICAL_RSI_ARTIFACTS", "download")
        if self.artifact_mode not in {"download", "share"}:
            raise ValueError("artifacts must be download or share")

    def register_experiment(self, *, experiment_id, context, tasks, budget=None, output_dir=None):
        """Host launcher entry: register existing configuration and own its credentials."""
        from .registration import RobotRegistration

        return RobotRegistration(self, experiment_id, context, tasks, budget, output_dir=output_dir)

    def bind_control(self, job):
        """Bind an existing job receipt; this never submits another job."""
        return RobotControl(self, job)

    def start_control(self, arguments, *, request_id=None, timeout=300, on_submit=None):
        """Start interactive control, resubmitting once after a confirmed startup timeout."""
        for can_retry in (True, False):
            job = self.submit({**arguments, "executor": "asp"}, request_id=request_id if can_retry else None)
            control = self.bind_control(job)
            deadline = None
            startup_expired = False
            try:
                if on_submit is not None:
                    on_submit(job)
                while True:
                    record = control.status()
                    if record["status"] in TERMINAL_JOB_STATES:
                        break
                    if record["status"] == "running":
                        if deadline is None:
                            deadline = time.monotonic() + timeout
                        try:
                            control.call("healthz")
                            return control
                        except RequestError as exc:
                            if exc.status != 409:
                                raise
                        if time.monotonic() >= deadline:
                            startup_expired = True
                            break
                    time.sleep(.2)
            except BaseException:
                self.request(f"/v1/jobs/{job['job_id']}/cancel", {})
                raise

            if startup_expired:
                self.request(f"/v1/jobs/{job['job_id']}/cancel", {})
                if not can_retry:
                    raise TimeoutError("interactive robot worker did not become ready")
                record = self.wait(job, timeout=120)
            elif not (can_retry and record["status"] == "failed" and record.get("error_type") == "EpisodeTimeout"):
                raise RuntimeError(f"interactive robot job exited: {record.get('error', record['status'])}")
            if (record.get("cleanup_error") or record["usage_status"] != "recorded"
                    or record.get("stop_reason") == "budget_exhausted"):
                error = record.get("cleanup_error") or record.get("usage_error") or record.get("error")
                raise RuntimeError(f"interactive robot startup cannot be retried: {error}")

    def sync_evidence(self, job_id, output_root, server_root=None, *, paths=None):
        return self._materialize(job_id, output_root, server_root, live=True, paths=paths)

    def _materialize(self, job_id, output_root, server_root=None, *, live=False, paths=None, videos_only=False):
        if not isinstance(job_id, str) or not job_id.isalnum():
            raise ValueError("unexpected robot job identity")
        destination = Path(output_root).resolve()
        destination.mkdir(parents=True, exist_ok=True)
        if self.artifact_mode == "share":
            job = self.request(f"/v1/jobs/{job_id}")
            # Evaluations keep their existing download and retention behavior.
            if job["metered"]:
                source = Path(job["output_dir"]).resolve(strict=True)
                changed = set()
                listing = self.request(f"/v1/jobs/{job_id}/files")
                with publication_lock(destination):
                    for entry in listing["files"]:
                        relative = entry["path"]
                        name = PurePosixPath(relative)
                        if (name.is_absolute() or ".." in name.parts or "\\" in relative
                                or ":" in relative or not name.parts or name.parts[0] == ".physical-rsi"):
                            raise ValueError("unsafe artifact path")
                        if live:
                            if paths is None:
                                if name.parts[0] in {"input", "usage", "telemetry"} or name.suffix.lower() not in {
                                    ".json", ".jsonl", ".log", ".txt", ".md", ".py", ".png", ".jpg", ".jpeg", ".webp"
                                }:
                                    continue
                            elif not any(fnmatch(relative, pattern) for pattern in paths):
                                continue
                            if name.suffix.lower() in {".mp4", ".mkv", ".avi", ".mov"} and not entry["sealed"]:
                                continue
                        target = destination.joinpath(*name.parts)
                        if not target.parent.resolve().is_relative_to(destination):
                            raise ValueError("artifact parent escapes destination")
                        original = source.joinpath(*name.parts)
                        if not original.resolve().is_relative_to(source):
                            raise ValueError("artifact source escapes job")
                        try:
                            if self.publish(original, target):
                                changed.add(relative)
                        except FileNotFoundError:
                            continue  # Live files can be replaced between listing and publication.
                return changed
        if live:
            return self._download_evidence(job_id, destination, paths=paths)
        with publication_lock(destination):
            return self._download_artifacts(job_id, destination, videos_only=videos_only)

    def publish(self, source, destination):
        """Place an artifact at a caller-selected path without changing its contents."""
        source, destination = Path(source), Path(destination)
        if source.resolve() == destination.resolve():
            return False
        if source.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
            changed = False
            for path in source.rglob("*"):
                if path.is_file():
                    changed = self.publish(path, destination / path.relative_to(source)) or changed
            return changed
        destination.parent.mkdir(parents=True, exist_ok=True)
        if self.artifact_mode == "share":
            temporary = destination.with_name("." + destination.name + "." + uuid4().hex + ".link")
            try:
                temporary.symlink_to(source.resolve(strict=True))
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
        else:
            shutil.copy2(source, destination)
        return True

    def _download_evidence(self, job_id, output_root, *, paths=None):
        """Fetch changed evidence only; keep raw offsets separate from published files."""
        if not isinstance(job_id, str) or not job_id.isalnum():
            raise ValueError("unexpected robot job identity")
        listing = self.request(f"/v1/jobs/{job_id}/files")
        destination = Path(output_root).resolve()
        destination.mkdir(parents=True, exist_ok=True)
        changed = set()
        with publication_lock(destination):
            cache = destination / ".physical-rsi/evidence" / job_id
            cache.mkdir(parents=True, exist_ok=True)
            index = cache / "index.json"
            try:
                states = json.loads(index.read_text(encoding="utf-8"))
            except (FileNotFoundError, ValueError):
                states = {}
            for entry in listing["files"]:
                relative = entry["path"]
                name = PurePosixPath(relative)
                if (name.is_absolute() or ".." in name.parts or "\\" in relative or ":" in relative
                        or not name.parts or name.parts[0] == ".physical-rsi"):
                    raise ValueError("unsafe evidence path")
                if paths is None:
                    if name.parts[0] in {"input", "usage", "telemetry"} or name.suffix.lower() not in {
                        ".json", ".jsonl", ".log", ".txt", ".md", ".py", ".png", ".jpg", ".jpeg", ".webp"
                    }:
                        continue
                elif not any(fnmatch(relative, pattern) for pattern in paths):
                    continue
                if name.suffix.lower() in {".mp4", ".mkv", ".avi", ".mov"} and not entry["sealed"]:
                    continue
                target = destination.joinpath(*name.parts)
                raw = cache.joinpath("files", *name.parts)
                if not target.resolve().is_relative_to(destination) or not raw.resolve().is_relative_to(cache):
                    raise ValueError("unsafe evidence destination")
                state = states.get(relative, {})
                if (state.get("generation") == entry["generation"] and raw.is_file()
                        and raw.stat().st_size == entry["size"] and target.is_file()):
                    continue
                offset = raw.stat().st_size if raw.is_file() and state else 0
                if entry["kind"] != "append" and state.get("generation") != entry["generation"]:
                    offset = 0
                query = {"offset": offset, "generation": entry["generation"]}
                if offset:
                    query["prefix_sha256"] = state["sha256"]
                try:
                    with self.open(f"/v1/jobs/{job_id}/files/" + quote(relative, safe="/") + "?" + urlencode(query)) as response:
                        content = response.read()
                        end = int(response.headers["X-Artifact-End"])
                        size = int(response.headers["X-Artifact-Size"])
                        version = response.headers["X-Artifact-Generation"]
                except RequestError as exc:
                    if exc.status == 404:
                        continue
                    if exc.status != 409:
                        raise
                    if isinstance(exc.detail, dict) and exc.detail.get("reason") == "prefix_changed":
                        states.pop(relative, None)
                    continue  # Re-list the new generation on the next evidence request.
                if version != entry["generation"] or end != offset + len(content) or end > size:
                    raise ValueError("invalid evidence range response")
                raw.parent.mkdir(parents=True, exist_ok=True)
                with raw.open("ab" if offset else "wb") as stream:
                    stream.write(content)
                digest = hashlib.sha256()
                with raw.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(65536), b""):
                        digest.update(chunk)
                states[relative] = {"generation": version, "sha256": digest.hexdigest()}
                if entry["kind"] == "append" or end == size:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    temporary = None
                    try:
                        with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".download", delete=False) as stream:
                            temporary = Path(stream.name)
                            with raw.open("rb") as source:
                                shutil.copyfileobj(source, stream)
                        temporary.replace(target)
                    finally:
                        if temporary is not None:
                            temporary.unlink(missing_ok=True)
                    changed.add(relative)
            index.write_text(json.dumps(states), encoding="utf-8")
        return changed

    def submit(self, arguments, *, request_id=None):
        request_id = request_id if request_id is not None else uuid4().hex
        body = {"arguments": arguments, "context": current_context(), "request_id": request_id}
        for attempt in range(2):
            try:
                job = self.request("/v1/executions", body)
                break
            except (URLError, TimeoutError, ConnectionError, IncompleteRead, json.JSONDecodeError) as exc:
                if attempt:
                    raise RuntimeError(f"submission response unavailable; retry with request_id={request_id}") from exc
        job_directory = os.environ.get("PHYSICAL_RSI_JOB_DIR")
        if job_directory:
            directory = Path(job_directory)
            directory.mkdir(parents=True, exist_ok=True)
            job_id = job["job_id"]
            if not isinstance(job_id, str) or not job_id.isalnum():
                raise ValueError("unexpected robot job identity")
            (directory / f"{job_id}.json").write_text(json.dumps({"job_id": job_id,
                "request_id": request_id,
                "context": job.get("context", current_context())}), encoding="utf-8")
            print(f"Submitted job_id={job_id}", file=sys.stderr, flush=True)
        return job

    def artifacts(self, job_id, output_root, server_root=None, *, videos_only=False):
        return self._materialize(job_id, output_root, server_root, videos_only=videos_only)

    def _download_artifacts(self, job_id, destination, *, videos_only=False):
        downloaded = set()
        with self.open(f"/v1/jobs/{job_id}/artifacts") as response, tarfile.open(fileobj=response, mode="r|*") as archive:
            for member in archive:
                name = PurePosixPath(member.name)
                if (name.is_absolute() or ".." in name.parts or "\\" in member.name or ":" in member.name
                        or not (member.isdir() or member.isfile() or member.islnk())):
                    raise ValueError(f"Unsafe artifact: {member.name}")
                if videos_only:
                    if any(is_depth_artifact(part) for part in name.parts):
                        continue
                    if "media" in name.parts:
                        media_path = name.parts[name.parts.index("media") + 1:]
                        if not media_path or (media_path[0] != "videos" and media_path != ("video-index.json",)):
                            continue
                target = destination.joinpath(*name.parts)
                if not target.resolve().is_relative_to(destination):
                    raise ValueError(f"Artifact escapes destination: {member.name}")
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = None
                try:
                    if member.islnk():
                        # A streaming tar cannot seek back. Only link files published by this download.
                        if member.linkname not in downloaded:
                            raise ValueError(f"Invalid artifact link: {member.linkname}")
                        temporary = target.with_name(f".{uuid4().hex}.download")
                        os.link(destination / member.linkname, temporary)
                    else:
                        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=target.name + ".",
                                                         suffix=".download", delete=False) as output:
                            temporary = Path(output.name)
                            with archive.extractfile(member) as source:
                                shutil.copyfileobj(source, output)
                    temporary.replace(target)
                finally:
                    if temporary is not None:
                        temporary.unlink(missing_ok=True)
                downloaded.add(name.as_posix())
        return downloaded

    def execute(self, arguments, output_root, *, poll_interval=0.5, on_artifacts=None,
                evidence_interval=2.0, evidence_paths=None, request_id=None):
        job = self.submit(arguments, request_id=request_id) if request_id is not None else self.submit(arguments)
        return self.wait(job, output_root, poll_interval=poll_interval, on_artifacts=on_artifacts,
                         evidence_interval=evidence_interval, evidence_paths=evidence_paths)

    def wait(self, job, output_root=None, *, poll_interval=0.5, on_artifacts=None,
             evidence_interval=2.0, evidence_paths=None, cancel_event=None, timeout=None):
        """Wait for a job, optionally publishing files; external cancellation raises InterruptedError."""
        if output_root is not None:
            output_root = Path(output_root).resolve()
        job_id = job["job_id"]
        span = Span("robot.client", os.environ.get("PHYSICAL_RSI_TRACE_FILE"),
                    parent=job.get("context", current_context()), job_id=job_id)
        span.__enter__()
        next_evidence = 0.0
        deadline = time.monotonic() + timeout if timeout is not None else None
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    self.request(f"/v1/jobs/{job_id}/cancel", {}, method="POST")
                    raise InterruptedError("robot job cancelled")
                job = self.request(f"/v1/jobs/{job_id}")
                server_root = job["output_dir"]
                if job["status"] in TERMINAL_JOB_STATES:
                    if output_root is not None:
                        self.artifacts(job_id, output_root, server_root)
                        if on_artifacts:
                            on_artifacts()
                    directory = os.environ.get("PHYSICAL_RSI_JOB_DIR")
                    receipt = Path(directory) / f"{job_id}.json" if directory else None
                    if receipt is not None and receipt.is_file():
                        registered = json.loads(receipt.read_text(encoding="utf-8"))
                        pending = receipt.with_suffix(".tmp")
                        pending.write_text(json.dumps({**registered, **job}), encoding="utf-8")
                        pending.replace(receipt)
                    return job
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError(f"robot job {job_id} did not finish")
                if output_root is not None and evidence_paths != [] and time.monotonic() >= next_evidence:
                    changed = self.sync_evidence(job_id, output_root, server_root, paths=evidence_paths)
                    next_evidence = time.monotonic() + evidence_interval
                    if changed and on_artifacts:
                        on_artifacts()
                time.sleep(poll_interval)
        except KeyboardInterrupt:
            self.request(f"/v1/jobs/{job_id}/cancel", {}, method="POST")
            raise
        finally:
            span.__exit__(*sys.exc_info())
