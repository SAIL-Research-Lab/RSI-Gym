"""Complete native-command execution backends; the runner owns the surrounding lifecycle."""
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import shutil
import tempfile
import time

from services.common.processes import (CleanupError, process_token, record_cleanup,
                                       record_process, terminate_process)

RUNTIME_ENV = "PHYSICAL_RSI_EXECUTION_RUNTIME"
EXECUTION_OPTIONS = {"backend", "image", "python", "cpus", "memory_mb", "timeout_sec", "env"}


def execution_context(spec, context):
    """Give each output directory a stable identity within its parent group."""
    group = spec["env"].get("PHYSICAL_RSI_EXECUTION_ID")
    if not group:
        return context
    suffix = hashlib.sha256(str(Path(context["output_dir"]).resolve()).encode("utf-8")).hexdigest()[:12]
    return {**context, "job_id": context.get("job_id", context.get("execution_id")),
            "execution_id": f"{group}-{suffix}",
            "group_execution_id": context.get("group_execution_id", group)}


@dataclass(frozen=True)
class ExecutionResult:
    returncode: int
    cancelled: bool = False
    completed: bool = False


class LocalExecution:
    python = sys.executable
    runtime_path = str(Path(__file__).resolve().parents[1])

    def __init__(self, config=None):
        self.config = dict(config or {})

    def environment(self, explicit):
        """Only the explicitly unisolated backend inherits the host environment."""
        return {**os.environ, **explicit}

    def run(self, spec, context, stdout, stderr, cancel_event=None, on_start=None, *, check=None, complete_event=None):
        context = execution_context(spec, context)
        if spec["env"].get(RUNTIME_ENV):
            from .harbor import run_deployed
            return run_deployed(self, spec, context, stdout, stderr, cancel_event, on_start,
                                check=check, complete_event=complete_event)
        identity = {"backend": spec.get("_record_backend", "local"),
                    "execution_id": context.get("execution_id")}
        if identity["backend"] == "harbor":
            identity["project"] = context["execution_id"]
        if context.get("group_execution_id"):
            identity["job_id"] = context["job_id"]
        # The prompt is finite. A file avoids blocking cancellation on a full stdin pipe.
        with tempfile.TemporaryFile() as stdin:
            stdin.write(spec.get("input", "").encode("utf-8"))
            stdin.seek(0)
            process = subprocess.Popen(local_command(spec), cwd=spec["cwd"], env=spec["env"],
                stdin=stdin, stdout=stdout, stderr=stderr, start_new_session=os.name != "nt",
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
            cancelled = False
            completed = False
            started = time.monotonic()
            timeout = spec.get("timeout_sec", self.config.get("timeout_sec"))
            try:
                if spec.get("process_record"):
                    record_process(process, spec["process_record"], **identity)
                if on_start:
                    on_start({**identity, "pid": process.pid, "start_token": process_token(process.pid),
                              "cleanup": "pending"})
                while process.poll() is None:
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        break
                    if complete_event is not None and complete_event.is_set():
                        completed = True
                        break
                    if timeout is not None and time.monotonic() - started >= timeout:
                        raise TimeoutError("execution timeout_sec exceeded")
                    if check:
                        check()
                    try:
                        process.wait(timeout=0.2)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                try:
                    if process.poll() is None:
                        terminate_process(process)
                    process.wait()
                    if not spec.get("_defer_cleanup") and spec.get("process_record"):
                        record_cleanup(spec["process_record"])
                except Exception as exc:
                    try:
                        if not spec.get("_defer_cleanup"):
                            if spec.get("process_record"):
                                record_cleanup(spec["process_record"], exc)
                            if on_start:
                                on_start({**identity, "cleanup": "unconfirmed", "cleanup_error": str(exc)})
                    finally:
                        raise CleanupError(f"execution cleanup unconfirmed: {exc}") from exc
                if not spec.get("_defer_cleanup") and on_start:
                    on_start({**identity, "cleanup": "confirmed"})
            return ExecutionResult(process.returncode, cancelled=cancelled, completed=completed)


    def capture(self, spec):
        """Capture a finite metadata probe through the same process lifecycle."""
        with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
            result = self.run(spec, {}, stdout, stderr)
            stdout.seek(0)
            stderr.seek(0)
            return subprocess.CompletedProcess(spec["command"], result.returncode,
                stdout.read().decode("utf-8", errors="replace"),
                stderr.read().decode("utf-8", errors="replace"))


def local_command(spec):
    """Enforce declared read-only paths for local native commands."""
    paths = spec.get("read_only_paths", [])
    if not paths:
        return spec["command"]
    executable = shutil.which("bwrap")
    if sys.platform != "linux" or not executable:
        raise RuntimeError("local component freezing requires Linux/WSL with bubblewrap (bwrap)")
    command = [executable, "--die-with-parent", "--unshare-user", "--unshare-pid",
               "--bind", "/", "/", "--dev-bind", "/dev", "/dev",
               "--proc", "/proc", "--cap-drop", "ALL"]
    ancestors = {parent for value in paths for parent in Path(value).absolute().parents
                 if parent != Path("/")}
    for parent in sorted(ancestors, key=lambda path: len(path.parts)):
        command.extend(["--bind", str(parent), str(parent)])
    for value in paths:
        path = Path(value).absolute()
        if path.resolve() != path or not path.exists():
            raise ValueError(f"invalid read-only resource: {path}")
        command.extend(["--ro-bind", str(path), str(path)])
    return [*command, "--", *spec["command"]]
