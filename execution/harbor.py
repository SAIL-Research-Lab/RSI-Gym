"""Execute declared resources in Harbor Docker; no method or Agent protocol lives here."""
import asyncio
from dataclasses import asdict
import json
import os
from pathlib import Path
import shlex
import signal
import sys
import tempfile
from threading import Event, Thread
import time

import yaml

from .local import ExecutionResult, EXECUTION_OPTIONS, RUNTIME_ENV, execution_context
from services.common.processes import CleanupError, record_cleanup, record_process


# One deadline covers Compose shutdown and the final Docker state check.
CLEANUP_SECONDS = 60
LAUNCHER_GRACE_SECONDS = 30


class HarborExecution:
    runtime_path = "/opt/physical-rsi"

    def __init__(self, config, root, *, deployment=None):
        unknown = set(config) - EXECUTION_OPTIONS
        if unknown:
            raise ValueError("unknown Harbor options: " + ", ".join(sorted(unknown)))
        self.config, self.root = dict(config), Path(root).resolve()
        # Deployment supplies host mounts; the execution environment may select a GPU.
        self.deployment = dict(deployment or {})
        self.python = config.get("python", "/usr/local/bin/python3")
        if not self.python.startswith("/") or any(c.isspace() for c in self.python):
            raise ValueError("sandbox.python must be an absolute container interpreter path")
        if not isinstance(config.get("env", {}), dict) or any(
                not isinstance(k, str) or not isinstance(v, str) for k, v in config.get("env", {}).items()):
            raise ValueError("sandbox.env must map names to string values")

    def environment(self, explicit):
        """Do not inherit host variables, even when their names look like model credentials."""
        if sys.platform != "linux":
            raise ValueError("Harbor execution requires Linux/WSL; run the launcher inside WSL")
        return {"HOME": str(self.root / ".runner-home"), "PATH": "/usr/local/bin:/usr/bin:/bin",
                "PYTHONDONTWRITEBYTECODE": "1", **self.config.get("env", {}), **explicit}

    def _prepare_volumes(self, spec):
        """Resolve mounts and prepare writable paths within the experiment."""
        mounts = []
        repository = Path(__file__).resolve().parents[1]
        for mount in self.deployment.get("mounts", []):
            source = repository / Path(mount["source"]).expanduser()
            # Resolve parent aliases (e.g. conda), preserving an explicit final mount point.
            target_path = repository / mount["target"] if "target" in mount else source
            target = (str(target_path.parent.resolve() / target_path.name)
                      if "target" in mount else os.path.abspath(source))
            if not mount.get("read_only", True):
                source.mkdir(parents=True, exist_ok=True)
            volume = {"type": "bind", "source": str(source.resolve()), "target": target,
                      "read_only": mount.get("read_only", True), "bind": {"create_host_path": False}}
            mounts.append(volume)
            # Preserve a configured symlink entry and expose its target for Python's real prefix.
            if "target" not in mount and target != str(source.resolve()):
                mounts.append({**volume, "target": str(source.resolve())})
        mounts = list({mount["target"]: mount for mount in mounts}.values())
        paths = list(dict.fromkeys(Path(p) for p in [*spec.get("write_paths", []), spec["env"]["HOME"]]))
        # Pre-create nested writable mount points so Docker does not leave root-owned directories.
        paths.extend(Path(mount["target"]) for mount in mounts
                     if not mount["read_only"] and Path(mount["target"]).is_relative_to(self.root))
        for path in paths:
            if not path.resolve().is_relative_to(self.root) or path.is_symlink():
                raise ValueError("container write mount must stay inside this experiment")
        for path in paths:
            path.mkdir(parents=True, exist_ok=True)
        # A child already covered by a declared parent needs no second mount.
        paths = [p for p in paths if not any(p != q and p.is_relative_to(q) for q in paths)]
        shared = [Path(p) for p in spec.get("shared_paths", [])]
        readonly = [Path(p) for p in spec.get("read_only_paths", [])]
        for path in readonly:
            if path.resolve() != path or not path.is_relative_to(self.root) or not path.exists():
                raise ValueError("read-only mount must exist inside this experiment without aliases")
        # Writable ancestor mount points cannot be renamed to install a replacement library.
        ancestors = {parent for path in readonly for parent in path.parents
                     if parent not in paths and any(parent.is_relative_to(p) for p in paths)}
        paths += sorted(ancestors, key=lambda path: len(path.parts))
        return ([{"type": "bind", "source": str(p), "target": str(p),
                  "bind": {"create_host_path": False}} for p in [*paths, *shared]]
                + [{"type": "bind", "source": str(p), "target": str(p), "read_only": True,
                    "bind": {"create_host_path": False}} for p in readonly] + mounts)

    def compose(self, spec, context):
        """Build the container configuration from prepared mounts and device settings."""
        service = {
            "image": self.config.get("image", "physical-rsi-agent:local"),
            "user": f"{os.getuid()}:{os.getgid()}", "init": True,
            "working_dir": spec["cwd"], "read_only": True,
            "cap_drop": ["ALL"],
            # Codex's inner Linux sandbox needs user namespaces and mount propagation.
            "security_opt": ["no-new-privileges:true", "seccomp=unconfined", "apparmor=unconfined"],
            "tmpfs": ["/tmp:rw,nosuid,nodev,mode=1777"],
            "volumes": self._prepare_volumes(spec),
            # Host networking preserves Linux service loopback URLs; no egress isolation is claimed.
            "network_mode": "host",
        }
        if self.deployment.get("gpu") or spec["env"].get("NVIDIA_VISIBLE_DEVICES"):
            service.update(runtime="nvidia", shm_size="2g", group_add=[str(Path("/dev/nvidiactl").stat().st_gid)])
            # NVIDIA runtime reads device selection and driver capabilities at container creation.
            service["environment"] = {key: spec["env"][key] for key in
                ("NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES") if key in spec["env"]}
        return {"services": {"main": service}}

    def run(self, spec, context, stdout, stderr, cancel_event=None, on_start=None, *, check=None, complete_event=None):
        context = execution_context(spec, context)
        return asyncio.run(self._run(spec, context, stdout, stderr, cancel_event, on_start, check, complete_event))

    async def _active_containers(self, project):
        process = await asyncio.create_subprocess_exec("docker", "ps", "-a", "--filter",
            f"label=com.docker.compose.project={project}", "--format", "{{.ID}} {{.State}}",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            output, error = await process.communicate()
        except BaseException:
            if process.returncode is None:
                process.kill()
                await process.wait()
            raise
        if process.returncode:
            raise RuntimeError(error.decode(errors="replace").strip() or "docker ps failed")
        return [line for line in output.decode().splitlines()
                if line.strip() and line.split()[-1] not in {"exited", "dead"}]

    async def _confirm_stopped(self, project, deadline=None):
        """Wait for the project's last live container, including delayed Docker updates."""
        if deadline is None:
            deadline = time.monotonic() + CLEANUP_SECONDS
        last = "no Docker response"
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                active = await asyncio.wait_for(self._active_containers(project), min(10, remaining))
                if not active:
                    return
                last = ", ".join(active)
            except (RuntimeError, OSError, asyncio.TimeoutError) as exc:
                last = str(exc) or "docker ps timed out"
            await asyncio.sleep(min(.5, max(0, deadline - time.monotonic())))
        raise CleanupError(f"Docker cleanup deadline reached for {project}: {last}")

    def _prepare_environment(self, spec, context):
        """Write launch files and construct Harbor's environment before startup."""
        try:
            from harbor.environments.docker.docker import DockerEnvironment
            from harbor.models.task.config import EnvironmentConfig
            from harbor.models.trial.paths import TrialPaths
        except ImportError as exc:
            raise RuntimeError("Harbor is unavailable; install requirements/harbor.txt in the launcher environment") from exc
        directory = Path(context["output_dir"]) / "harbor"
        if context.get("group_execution_id"):
            directory /= context["execution_id"]
        environment = directory / "environment"
        environment.mkdir(parents=True, exist_ok=True)
        (environment / "docker-compose.yaml").write_text(yaml.safe_dump(self.compose(spec, context)), encoding="utf-8")
        paths = TrialPaths(trial_dir=directory / "trial")
        paths.mkdir()
        prompt = paths.agent_dir / "prompt.txt"
        prompt.write_text(spec.get("input", ""), encoding="utf-8")
        return DockerEnvironment(environment_dir=environment, environment_name="physical-rsi-agent",
            session_id=context["execution_id"], trial_paths=paths,
            task_env_config=EnvironmentConfig(docker_image=self.config.get("image", "physical-rsi-agent:local"),
                cpus=self.config.get("cpus", 4), memory_mb=self.config.get("memory_mb", 8192)),
            mounts=[{"type": "bind", "source": str(prompt), "target": "/run/physical-rsi/prompt.txt", "read_only": True}])

    async def _cleanup_environment(self, env, spec, identity, output, on_start, failure):
        """Use Harbor's existing stop and confirmation path, then publish its result."""
        deadline = time.monotonic() + CLEANUP_SECONDS
        try:
            # Reserve time for inspection even if Compose never returns.
            await asyncio.wait_for(env.stop(delete=True), timeout=CLEANUP_SECONDS * .75)
        except Exception as exc:
            await output(f"Harbor cleanup reported: {exc or type(exc).__name__}\n", "stderr")
        try:
            await self._confirm_stopped(identity["project"], deadline)
            record_cleanup(spec.get("process_record"))
        except Exception as exc:
            record_cleanup(spec.get("process_record"), error=str(exc))
            if on_start:
                on_start({**identity, "cleanup": "unconfirmed"})
            raise CleanupError(f"container cleanup unconfirmed (project {identity['project']}): {exc}") from exc
        if on_start:
            on_start({**identity, "cleanup": "confirmed"})

    async def _run(self, spec, context, stdout, stderr, cancel_event, on_start, check, complete_event=None):
        """Start the prepared container, execute the command, and always clean up."""
        env = self._prepare_environment(spec, context)
        if spec.get("process_record") and not context.get("_record_initialized"):
            record_process(None, spec["process_record"], backend="harbor",
                           execution_id=context["execution_id"], project=context["execution_id"])
        identity = {"backend": "harbor", "project": context["execution_id"], "cleanup": "pending"}
        if context.get("group_execution_id"):
            identity.update(execution_id=context["execution_id"], job_id=context["job_id"])
        streamed = set()
        stop_result = None

        async def output(text, stream):
            streamed.add(stream)
            target = stderr if stream == "stderr" else stdout
            target.write(text.encode("utf-8"))
            target.flush()

        async def wait(operation):
            nonlocal stop_result
            task = asyncio.create_task(operation)
            try:
                while not task.done():
                    if cancel_event is not None and cancel_event.is_set():
                        stop_result = ExecutionResult(-15, cancelled=True)
                    elif complete_event is not None and complete_event.is_set():
                        stop_result = ExecutionResult(-15, completed=True)
                    if stop_result is not None:
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                        return None
                    if check:
                        check()
                    await asyncio.wait({task}, timeout=0.2)
                return await task
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

        failure = None
        try:
            if on_start:
                on_start(identity)
            await wait(env.start(force_build=False))
            if stop_result is not None:
                return stop_result
            # Stream through Harbor's pipe instead of opening files writable by the Agent.
            with env.scoped_output_callback(output):
                # Container PIDs are not host recovery identities; its project owns the whole tree.
                result = await wait(env.exec(command=shlex.join(spec["command"]) + " < /run/physical-rsi/prompt.txt",
                    cwd=spec["cwd"], env=spec["env"],
                    timeout_sec=self.config.get("timeout_sec", 604800)))
            if result is None:
                return stop_result
            for stream in ("stdout", "stderr"):
                text = getattr(result, stream, None)
                if text and stream not in streamed:
                    await output(text, stream)
            return ExecutionResult(result.return_code)
        except BaseException as exc:
            failure = exc
            raise
        finally:
            await self._cleanup_environment(env, spec, identity, output, on_start, failure)


def prepare_deployment(spec, context):
    """Resolve the launcher interpreter, environment, and mounted runtime assets."""
    repository = Path(__file__).resolve().parents[1]
    env = dict(spec["env"])
    deployment = json.loads(env.pop(RUNTIME_ENV))
    if deployment.pop("backend") != "harbor":
        raise ValueError("container execution backend must be harbor")
    interpreter = deployment.pop("runner_python", None)
    if not interpreter:
        raise ValueError("container execution requires sandbox.runner_python")
    interpreter = str((repository / interpreter).absolute())
    allowed = ("PHYSICAL_RSI_", "CAP_HARNESS_", "PYTHON", "CUDA_", "NVIDIA_", "MUJOCO_", "NUMBA_", "OMP_")
    env = {key: value for key, value in env.items()
           if key.startswith(allowed) or key in deployment.get("inherit_env", [])}
    env.update(deployment.get("env", {}))
    # GPU bindings are already expressed in host/container coordinates by the caller.
    env.update({key: spec["env"][key] for key in (
        "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES", "CUDA_VISIBLE_DEVICES",
        "MUJOCO_EGL_DEVICE_ID", "PHYSICAL_RSI_EXECUTION_ID", "PHYSICAL_RSI_GPU",
        "PHYSICAL_RSI_GPU_BACKEND") if key in spec["env"]})
    runtime = None
    if env.get("PHYSICAL_RSI_BENCHMARK") == "robodojo":
        runtime = Path(context["output_dir"]).resolve() / "robodojo-runtime"
    if "mounts" not in deployment:
        prefix = Path(spec["command"][0]).resolve().parent.parent
        sources = [repository, prefix]
        # Preserve access to project dependencies reached through existing symlinks.
        directories = [repository / "third_party", *(Path(env[key]) for key in deployment.get("inherit_env", [])
                       if key in env and Path(env[key]).is_absolute() and Path(env[key]).is_dir())]
        for directory in directories:
            sources.append(directory)
            if directory.is_dir():
                sources.extend(path for path in directory.iterdir() if path.is_symlink() and path.is_dir())
        deployment["mounts"] = [{"source": str(path), "read_only": True} for path in dict.fromkeys(sources)]
        # Isaac writes extensions and material caches inside its package, independently of HOME.
        for kit in prefix.glob("lib/python*/site-packages/isaacsim/kit"):
            deployment.update(gpu=True, memory_mb=32768)
            kit_runtime = runtime / "kit" if runtime is not None else repository / "runs" / f"{prefix.name}-runtime"
            if runtime is not None:
                (kit_runtime / "data/documents/Kit/shared/screenshots").mkdir(
                    mode=0o755, parents=True, exist_ok=True)
            deployment["mounts"].extend({"source": str(kit_runtime / name),
                "target": str(kit / name), "read_only": False} for name in ("data", "cache"))
    if runtime is not None:
        home = Path(env.get("HOME", str(Path(context["output_dir"]) / ".runner-home")))
        deployment["mounts"].extend({"source": str(runtime / "home-cache" / name),
            "target": str(home / target), "read_only": False}
            for name, target in (("ov", ".cache/ov"), ("warp", ".cache/warp"), ("cuda", ".nv/ComputeCache")))
    spec = {**spec, "env": env, "write_paths": [*spec.get("write_paths", []), context["output_dir"]]}
    return interpreter, deployment, spec


def run_deployed(parent, spec, context, stdout, stderr, cancel_event=None, on_start=None, *, check=None, complete_event=None):
    """Launch Harbor in its host Python environment and relay execution control."""
    context = execution_context(spec, context)
    interpreter, deployment, spec = prepare_deployment(spec, context)
    repository = Path(__file__).resolve().parents[1]
    timeout = spec.get("timeout_sec", parent.config.get("timeout_sec"))
    started, stopping, failure = time.monotonic(), None, None
    host_env = {**os.environ, "PYTHONPATH": str(repository)}
    host_env.pop("PHYSICAL_RSI_EXECUTION_ID", None)
    host_env.pop(RUNTIME_ENV, None)
    with tempfile.TemporaryDirectory(prefix="physical-rsi-harbor-") as temporary:
        directory = Path(temporary)
        request = directory / "request.json"
        request.write_text(json.dumps({"deployment": deployment, "spec": spec,
                                       "context": {**context, "_record_initialized": True}}), encoding="utf-8")

        def poll():
            nonlocal stopping, failure
            operation = None
            if cancel_event is not None and cancel_event.is_set():
                operation = "cancel"
            elif complete_event is not None and complete_event.is_set():
                operation = "complete"
            if failure is None:
                try:
                    if timeout is not None and time.monotonic() - started >= timeout:
                        raise TimeoutError("execution timeout_sec exceeded")
                    if check:
                        check()
                except Exception as exc:
                    failure, operation = exc, "cancel"
            if operation:
                (directory / operation).touch()
                stopping = stopping or time.monotonic()
            if stopping is not None and time.monotonic() - stopping >= CLEANUP_SECONDS + LAUNCHER_GRACE_SECONDS:
                raise CleanupError(f"Harbor launcher did not exit for {context['execution_id']}")

        launcher_cleanup_error = None
        try:
            def started_identity(identity):
                if on_start and identity.get("cleanup") != "confirmed":
                    on_start({**identity, "backend": "harbor", "project": context["execution_id"]})

            result = parent.run({"command": [interpreter, "-m", "execution.harbor", str(request)],
                "cwd": str(repository), "env": host_env,
                "timeout_sec": None, "process_record": spec.get("process_record"),
                "_record_backend": "harbor", "_defer_cleanup": True},
                context, stdout, stderr, on_start=started_identity, check=poll)
        except CleanupError as exc:
            launcher_cleanup_error = exc
            raise
        finally:
            # Preserve the existing host-side check when the launcher exits unexpectedly.
            try:
                asyncio.run(HarborExecution({}, context["output_dir"])._confirm_stopped(context["execution_id"]))
                if launcher_cleanup_error is not None:
                    raise launcher_cleanup_error
                record_cleanup(spec.get("process_record"))
            except Exception as exc:
                record_cleanup(spec.get("process_record"), error=str(exc))
                if on_start:
                    on_start({"backend": "harbor", "project": context["execution_id"], "cleanup": "unconfirmed"})
                raise CleanupError(f"container cleanup unconfirmed: {exc}") from exc
            if on_start:
                on_start({"backend": "harbor", "project": context["execution_id"], "cleanup": "confirmed"})
        if failure is not None:
            raise failure
        response = directory / "result.json"
        if result.returncode or not response.is_file():
            raise RuntimeError(f"Harbor host worker exited with status {result.returncode}; see stderr.log")
        return ExecutionResult(**json.loads(response.read_text(encoding="utf-8")))


def main():
    """Host-only bridge for callers whose Python cannot import Harbor."""
    request = Path(sys.argv[1])
    payload = json.loads(request.read_text(encoding="utf-8"))
    deployment = payload["deployment"]
    options = {key: value for key, value in deployment.items() if key in EXECUTION_OPTIONS}
    backend = HarborExecution(options, payload["context"]["output_dir"], deployment=deployment)
    payload["spec"]["env"] = backend.environment(payload["spec"]["env"])
    cancelled, completed, stopped = Event(), Event(), Event()
    signal.signal(signal.SIGTERM, lambda *args: cancelled.set())
    signal.signal(signal.SIGINT, lambda *args: cancelled.set())

    def watch():
        while not stopped.wait(.1):
            if (request.parent / "cancel").exists():
                cancelled.set()
            if (request.parent / "complete").exists():
                completed.set()

    Thread(target=watch, daemon=True).start()
    try:
        result = backend.run(payload["spec"], payload["context"], sys.stdout.buffer, sys.stderr.buffer,
                             cancel_event=cancelled, complete_event=completed)
        (request.parent / "result.json").write_text(json.dumps(asdict(result)), encoding="utf-8")
    finally:
        stopped.set()


if __name__ == "__main__":
    main()
