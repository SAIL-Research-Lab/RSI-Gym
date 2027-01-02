"""Experiment identities, workspaces, public records and client-side job cleanup."""
from contextlib import contextmanager
from copy import deepcopy
import errno
from functools import partial
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from threading import local
from uuid import uuid4

from clients.robot import RobotClient
from .artifacts import open_regular, write_json
from .config import safe_config
from .telemetry import child_context, utc_now


_owned = local()


@contextmanager
def workspace_lock(root):
    root = Path(root).resolve()
    owned = getattr(_owned, "roots", set())
    if root in owned:
        yield
        return
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".workspace.lock").open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt
                if os.fstat(stream.fileno()).st_size == 0:
                    stream.write(b"\0")
                    stream.flush()
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                raise RuntimeError(f"experiment workspace is already in use: {root}") from exc
            raise
        _owned.roots = owned | {root}
        try:
            yield
        finally:
            _owned.roots = owned
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def source_revision(root, expected=None):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"native source directory does not exist: {root}")
    if (root / ".git").exists():
        result = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                capture_output=True, text=True)
        if result.returncode == 0:
            return result.stdout.strip()
    return "local-source"


def new_output_directory(requested):
    """Reserve a new directory atomically; append a number when the name is occupied."""
    requested = Path(requested)
    requested.parent.mkdir(parents=True, exist_ok=True)
    output = requested
    prefix = requested.name + "-"
    while True:
        try:
            output.mkdir()
            return output
        except FileExistsError:
            numbers = [int(path.name[len(prefix):]) for path in requested.parent.iterdir()
                       if path.name.startswith(prefix) and path.name[len(prefix):].isascii()
                       and path.name[len(prefix):].isdigit()]
            output = requested.with_name(f"{requested.name}-{max(numbers, default=0) + 1:03d}")


def initialize_experiment(config):
    return {"experiment_id": uuid4().hex, "workspace_id": uuid4().hex, "created_at": utc_now(),
            "config": safe_config(config)}


def load_resume(root, config):
    """Load the experiment identity and keep its existing evaluation evidence."""
    experiment = json.loads((root / "experiment.json").read_text(encoding="utf-8"))
    previous = experiment["config"]
    method = config["method"]
    if (previous["tasks"] != config["tasks"] or previous["method"]["name"] != method["name"]
            or bool(previous["method"].get("evaluation")) != bool(method.get("evaluation"))
            or (not method.get("evaluation") and "mode" in method and previous["method"].get("mode") != method["mode"])):
        raise ValueError("resume requires the original method, mode and task assignment")
    if not (root / "workspace").is_dir():
        raise ValueError(f"resume workspace is missing: {root / 'workspace'}")
    candidates = {}
    result_path = root / "result.json"
    if result_path.is_file():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        for entry in result["evaluations"]:
            if "metrics" not in entry:
                entry["state"] = "incomplete"
            candidates[(entry["method"], entry["candidate_id"])] = entry
    return experiment, candidates


def initialize_run(config, prepared):
    """Bind method execution directly to the experiment."""
    experiment = prepared["experiment_record"]
    context = experiment.get("context") if prepared.get("resume") else None
    if context is None:
        run_id = uuid4().hex
        context = child_context({}, experiment_id=experiment["experiment_id"],
            workspace_id=experiment["workspace_id"], run_id=run_id)
        experiment.update(method=config["method"]["name"], run_id=run_id, context=context)
    prepared.update(context=context, method=dict(config["method"]),
                    service_url=config["services"]["robot"])
    if prepared.get("resume"):
        prepared["previous_attempts"] = previous_attempts(prepared["output_dir"], experiment["experiment_id"])


def previous_attempts(root, experiment_id):
    """List this experiment's prior attempt directories, newest first."""
    attempts = []
    for receipt in root.glob("attempts/*/execution.json"):
        try:
            with open_regular(receipt) as stream:
                record = json.load(stream)
        except (OSError, ValueError):
            continue
        if not isinstance(record, dict) or record.get("experiment_id") != experiment_id:
            continue
        started_at = record.get("started_at", "")
        if isinstance(started_at, str):
            attempts.append((started_at, receipt.parent))
    return [path for _, path in sorted(attempts, reverse=True)]


def new_attempt(prepared, **metadata):
    """Allocate a training attempt; process execution uses this exact directory and context."""
    identity = str(uuid4())
    return {"experiment_id": prepared["experiment_record"]["experiment_id"],
            "experiment_dir": str(prepared["output_dir"]),
            "attempt_id": identity, "attempt_dir": str(prepared["output_dir"] / "attempts" / identity),
            "context": child_context(prepared["context"], attempt_id=identity),
            "evaluation_url": prepared["evaluation_url"], "execution_metadata": metadata}


def write_result(prepared, state="running", *, execution=None, errors=None):
    report = {"experiment_id": prepared["experiment_record"]["experiment_id"],
              "state": state,
              "evaluations": list(prepared["candidates"].values())}
    if missing := prepared.get("missing_validation"):
        report["missing_validation"] = {"count": len(missing), "seeds": missing}
    if execution:
        root, path = Path(prepared["output_dir"]).resolve(), Path(execution)
        path = path if path.is_absolute() else root / path
        report["method_execution"] = path.resolve().relative_to(root).as_posix()
    if errors:
        report["errors"] = errors
    write_json(prepared["output_dir"] / "result.json", report)
    return report


def merge_result(result, content):
    """Methods supply public content; identities and terminal state stay platform-owned."""
    content = deepcopy(content)
    if "attempt_id" in content:
        result["attempt_id"] = content["attempt_id"]
    for name in ("execution", "metrics", "usage", "native"):
        result[name].update(content.get(name, {}))
    for name in ("artifacts", "errors"):
        result[name].extend(content.get(name, []))


def record_error(result, exc):
    if isinstance(exc, KeyboardInterrupt):
        result["state"] = "cancelled"
    elif result["state"] != "cancelled":
        result["state"] = "failed"
    result.setdefault("errors", []).append({"error_type": type(exc).__name__, "error": str(exc)})


def cancel_experiment(prepared):
    """Stop server-owned jobs and recover unacknowledged evaluation submissions."""
    registration = prepared.get("robot_registration")
    if registration is None or "cancelled_jobs" in prepared:
        return
    jobs = registration.cancel_experiment()["jobs"]
    prepared["cancelled_jobs"] = jobs
    resumed = prepared.get("resumed_candidates", ())
    candidates = {entry["candidate_id"]: entry for key, entry in prepared.get("candidates", {}).items()
                  if key not in resumed}
    for job in jobs:
        if job["metered"]:
            continue
        entry = candidates.get(job["context"].get("candidate_id"))
        if entry:
            for index, group in enumerate(entry["jobs"]):
                if f"{entry['candidate_id']}:{index}" == job["submission"]["request_id"]:
                    group["job_id"] = job["job_id"]
                    break


def cleanup_jobs(prepared, result):
    """Archive the server's complete job list before deleting experiment resources."""
    service = prepared["initial_config"]["services"]["robot"]
    client = prepared.get("robot_client") or RobotClient(
        service, artifacts=prepared["initial_config"].get("artifacts", "download"))
    experiment_id = prepared["experiment_record"]["experiment_id"]
    if "cancelled_jobs" not in prepared:
        prepared["cancelled_jobs"] = client.request(
            f"/v1/experiments/{experiment_id}/cancel", method="POST")["jobs"]
    attempts = {attempt["status"]["attempt_id"]: attempt for attempt in prepared.get("attempts", [])}
    evaluations = {group["job_id"]: entry.get("artifacts_saved", False)
                   for entry in prepared.get("candidates", {}).values()
                   for group in entry.get("jobs", []) if group.get("job_id")}
    pending = {job["job_id"]: job for job in prepared["cancelled_jobs"]
               if not evaluations.get(job["job_id"], False)}
    interrupted = False
    try:
        for job_id, job in list(pending.items()):
            # Evaluation evidence stays with collect(); failed collections block deletion.
            if job_id in evaluations:
                continue
            attempt = attempts.get(job["context"].get("attempt_id"))
            try:
                if job["status"] in {"queued", "running"}:
                    job = client.wait(job, timeout=120)
                destination = (attempt["output_dir"] if attempt else prepared["output_dir"]) / "robot" / job_id
                if not destination.resolve().is_relative_to(prepared["output_dir"]):
                    raise ValueError("robot artifacts must stay inside the experiment")
                client.artifacts(job_id, destination, job["output_dir"])
                result["artifacts"].extend({"kind": "robot", "path": str(path)}
                    for path in destination.rglob("*") if path.is_file() and not path.is_symlink())
                if attempt:
                    (attempt["output_dir"] / ".jobs" / f"{job_id}.json").unlink(missing_ok=True)
                del pending[job_id]
            except Exception as exc:
                record_error(result, exc)
    except KeyboardInterrupt:
        interrupted = True
        raise
    finally:
        for attempt_id, attempt in attempts.items():
            status, root = attempt["status"], attempt["output_dir"]
            unresolved = sorted(job_id for job_id, job in pending.items()
                                if job["context"].get("attempt_id") == attempt_id)
            status["cleanup"]["robot_jobs"] = "unconfirmed" if unresolved else "confirmed"
            if unresolved:
                status["cleanup"]["unconfirmed_robot_jobs"] = unresolved
                if interrupted:
                    status.update(status="cancelled", state="cancelled", stop_reason="keyboard_interrupt")
                elif status["state"] != "cancelled":
                    status.update(status="failed", state="failed")
            else:
                status["cleanup"].pop("unconfirmed_robot_jobs", None)
            write_json(attempt["status_path"], status)
            result["artifacts"].extend({"kind": "execution", "path": str(path)} for path in
                (attempt["status_path"], root / "stdout.log", root / "stderr.log") if path.is_file())
    if attempts and "record" not in result["execution"]:
        summary = prepared["output_dir"] / "executions.json"
        write_json(summary, {"attempts": [attempt["status_path"].relative_to(
            prepared["output_dir"]).as_posix() for attempt in attempts.values()]})
        result["execution"]["record"] = str(summary)
    # Keep server evidence if even one evaluation has not been archived locally.
    resumed = prepared.get("resumed_candidates", ())
    if pending or any(key not in resumed and entry.get("jobs") and not entry.get("artifacts_saved")
                      for key, entry in prepared.get("candidates", {}).items()):
        return
    client.request(
        f"/v1/experiments/{experiment_id}/jobs", method="DELETE")


_WORKSPACE_IGNORE = shutil.ignore_patterns(
    ".git", ".venv*", "__pycache__", ".pytest_cache", ".env*", "deployment.local.json")


def prepare_experiment(prepared, source, *, prepare_workspace=None, copy_workspace=None, ignore=_WORKSPACE_IGNORE):
    """Prepare an experiment using the default workspace copy or method-specific hooks."""
    root = prepared["output_dir"]
    experiment = prepared["experiment_record"]
    with workspace_lock(root):
        if prepared.get("resume"):
            return experiment, experiment.get("initial_source_revision")
        return _prepare_experiment(root, source, experiment=experiment,
            prepare_workspace=prepare_workspace,
            copy_workspace=copy_workspace or partial(shutil.copytree, ignore=ignore),
            inherit_from=prepared["inherit_from"])


def _prepare_experiment(root, source, *, experiment, prepare_workspace, copy_workspace, inherit_from=None):
    root, source = Path(root).resolve(), Path(source).resolve()
    native = root / "workspace"
    parent = Path(inherit_from).resolve() if inherit_from else None
    if parent is not None and (parent == root or root.is_relative_to(parent) or parent.is_relative_to(root)):
        raise ValueError("inherited experiment must use a separate directory")
    inherited = None
    with tempfile.TemporaryDirectory(prefix=".initial-workspace-", dir=root) as temporary:
        staged = Path(temporary) / "workspace"
        if prepare_workspace is None and staged.is_relative_to(source):
            raise ValueError("workspace must be outside the native source directory")
        if parent is not None:
            if not (parent / "experiment.json").is_file():
                raise ValueError("inherit_from must identify an existing experiment")
            with workspace_lock(parent):
                parent_meta = json.loads((parent / "experiment.json").read_text(encoding="utf-8"))
                parent_workspace = parent / "workspace"
                if parent_workspace.is_symlink() or not parent_workspace.is_dir():
                    raise ValueError("inheritance source must have its own workspace")
                copy_workspace(parent_workspace, staged)
                inherited = {"experiment_id": parent_meta["experiment_id"], "path": str(parent),
                             "workspace_id": parent_meta["workspace_id"],
                             "copied_at": utc_now(), "outputs_inherited": False}
        if prepare_workspace is None:
            if parent is None:
                copy_workspace(source, staged)
            revision = source_revision(source)
        else:
            revision = prepare_workspace(source, staged)
        staged.replace(native)
    saved = experiment
    saved.update(source_root=os.path.relpath(source, root), initial_source_revision=revision)
    if inherited is not None:
        saved["inherit_from"] = inherited
    return saved, revision
