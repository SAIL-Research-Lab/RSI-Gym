"""Run AsP control sessions and orchestrate their evaluation agents."""
import argparse
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
from queue import Queue
import signal
from threading import Event, Thread
import time
from urllib.request import Request, urlopen
from uuid import uuid4

from adapters.asp.run import launch_agent
from clients.robot import decode_arrays, encode_arrays
from execution import LocalExecution, cleanup_status
from execution.harbor import CLEANUP_SECONDS, LAUNCHER_GRACE_SECONDS
from services.common.artifacts import write_json
from services.common.processes import CleanupError
from services.common.telemetry import child_context
from services.robot_server.episode_clock import EpisodeTimeout
from services.robot_server.type import PolicyResult
from .. import EXECUTOR_ENV
from ..base import BaseExecutor


@contextmanager
def control_server(root, *, trial_id=None):
    """HTTP threads queue commands; only the worker thread touches the simulator."""
    commands, stopped, route = Queue(), Event(), "/" + uuid4().hex

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != route:
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 64 * 1024 * 1024:
                    raise ValueError("invalid control request size")
                request = decode_arrays(json.loads(self.rfile.read(length)))
                if not isinstance(request, dict):
                    raise ValueError("control request must be a mapping")
                if (not isinstance(request.get("operation"), str)
                        or not isinstance(request.get("args", []), list)
                        or not isinstance(request.get("kwargs", {}), dict)):
                    raise ValueError("control requires an operation string, argument list and keyword mapping")
                if request.get("trial_id") != trial_id:
                    raise ValueError("control request belongs to a different evaluation trial")
                done, response = Event(), {}
                commands.put((request, done, response))
                while not done.wait(.2):
                    if stopped.is_set():
                        raise RuntimeError("interactive worker stopped")
                status, result = response["status"], response["body"]
            except Exception as exc:
                status, result = 400 if isinstance(exc, ValueError) else 503, {"detail": str(exc)}
            try:
                content = json.dumps(encode_arrays(result), allow_nan=False).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .1}, daemon=True)
    thread.start()
    try:
        yield commands, {"url": f"http://127.0.0.1:{server.server_port}{route}", "trial_id": trial_id}
    finally:
        stopped.set()
        server.shutdown()
        server.server_close()
        thread.join()
        (root / "control.json").unlink(missing_ok=True)


def reply(command, body, status=200):
    _, done, response = command
    response.update(status=status, body=body)
    done.set()


def run_interactive(root, arguments, run_one):
    pending, closing, initialized = None, False, False
    receipt_path = root / "control.json"
    with control_server(root, trial_id=arguments.get("trial_id")) as (commands, receipt):
        def interact(episode, registry):
            nonlocal pending, closing, initialized
            if pending is not None:
                reply(pending, registry["env.reset"]())
                pending = None
            temporary = receipt_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(receipt), encoding="utf-8")
            temporary.replace(receipt_path)
            while True:
                command = commands.get()
                request = command[0]
                operation = request.get("operation")
                args, kwargs = request.get("args", []), request.get("kwargs", {})
                try:
                    if operation in {"env.reset", "env.close", "healthz"} and (args or kwargs):
                        raise ValueError(f"{operation} takes no arguments")
                    if operation == "env.reset":
                        if not initialized and episode.state.step_count == 0:
                            initialized = True
                            reply(command, registry["env.reset"]())
                            continue
                        if arguments.get("evaluation"):
                            raise ValueError("an evaluation trial allows only its initial reset")
                        pending = command
                        return PolicyResult(ok=True, value={"reset_requested": True})
                    if operation == "env.close":
                        closing = True
                        reply(command, {"closed": True})
                        return PolicyResult(ok=True)
                    if operation == "healthz":
                        reply(command, {"ready": True})
                        continue
                    if operation not in registry:
                        raise ValueError(f"unsupported robot operation: {operation}")
                    result = registry[operation](*args, **kwargs)
                    if operation in {"env.step", "env.step_native"}:
                        initialized = True
                    reply(command, result)
                except (ValueError, TypeError, KeyError) as exc:
                    reply(command, {"detail": str(exc)}, 400)
                except BaseException as exc:
                    reply(command, {"detail": str(exc), "error_type": type(exc).__name__}, 409)
                    raise

        try:
            while True:
                result = run_one(interact)
                if arguments.get("evaluation") or closing or not result.execution_ok:
                    return result
        finally:
            if pending is not None:
                reply(pending, {"detail": "episode reset failed"}, 503)



def run_agent(config, task, seed, workspace, trial, context, cancel_event, check, runner_python):
    """Run an agent beside the leased simulator, using Harbor's interpreter when needed."""
    request = {
        "attempt_id": context["attempt_id"], "attempt_dir": str(trial),
        "experiment_id": context["experiment_id"], "experiment_dir": str(trial.parent), "context": context,
        "execution_metadata": {"task": task, "seed": seed, "phase": "eval"},
        "config": config, "workspace": str(workspace),
        "task": task, "seed": seed, "explore": False,
        "robot_job": {"job_id": context["job_id"], "trial_id": trial.name}}
    if config.get("sandbox", {}).get("backend") == "harbor":
        directory = trial / "agent-launch"
        directory.mkdir()
        path = directory / "request.json"
        stop = directory / "cancel"
        write_json(path, request)
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (
            LocalExecution.runtime_path, os.environ.get("PYTHONPATH"))))}
        failure, deadline = None, None

        def poll():
            nonlocal failure, deadline
            if deadline is None:
                try:
                    check()
                except Exception as exc:
                    failure = exc
                if cancel_event.is_set() or failure is not None:
                    stop.touch()
                    # Harbor owns the cleanup deadline. This watchdog only bounds
                    # a stuck launcher, including cancel delivery and process exit.
                    deadline = time.monotonic() + CLEANUP_SECONDS + LAUNCHER_GRACE_SECONDS
            elif time.monotonic() >= deadline:
                raise CleanupError(f"evaluation launcher stuck for {context['attempt_id']} seed {seed}")

        result = BaseExecutor().run_native(["--agent", str(path)], directory,
            entrypoint=__spec__.name, python=runner_python, env=env, context=context, check=poll)
        if error := cleanup_status(trial / "process.json"):
            raise CleanupError(f"project {context['attempt_id']} seed {seed}: {error}")
        if cancel_event.is_set():
            raise InterruptedError("evaluation agent cancelled")
        if failure is not None:
            raise failure
        if result["exit_code"]:
            raise RuntimeError("evaluation agent failed; see agent-launch/stderr.log")
        return
    attempt = launch_agent(request, cancel_event=cancel_event, check=check)
    if attempt["status"]["state"] == "cancelled":
        raise InterruptedError("evaluation agent cancelled")


def run_trial(arguments, root, context, cancel_event, run_environment, runner_python):
    """Run the assigned agent and environment together and return their trial."""
    cancel_event = cancel_event or Event()
    if cancel_event.is_set():
        return {"exit_code": -15}

    options = arguments.pop("policy_options")
    snapshot = Path(options["workspace"]).resolve(strict=True)
    config = json.loads(Path(options["config"]).read_text(encoding="utf-8"))
    task = {**options["task"], **{key: arguments[key] for key in ("benchmark", "suite", "task_name")}}
    seed, = arguments.pop("seeds")
    index = arguments.pop("_batch_start", 0)
    context = child_context(context, attempt_id=f"{context['job_id']}-{index}")
    trial = root / "trials" / f"{index:04d}-{uuid4().hex}"
    trial.mkdir(parents=True)
    workspace = trial / "workspace"
    robot = trial / "robot"
    control = robot / "control.json"
    trial_id = trial.name
    worker_arguments = {**arguments, "seed": seed, "evaluation": True, "trial_id": trial_id,
                        "no_videos": arguments.get("no_videos", False)}
    stopped, receipt, execution_error = Event(), None, None
    entry = {"index": index, "seed": seed, "state": "completed"}
    result = {"trial": entry}
    try:
        shutil.copytree(snapshot, workspace, symlinks=True)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(run_environment, worker_arguments, robot, context, stopped)
            try:
                while receipt is None:
                    if cancel_event.is_set():
                        raise InterruptedError("evaluation cancelled")
                    if future.done():
                        raise RuntimeError(f"environment exited before agent startup: {future.result()}")
                    try:
                        receipt = json.loads(control.read_text(encoding="utf-8"))
                    except FileNotFoundError:
                        pass
                    if receipt is None:
                        time.sleep(.1)

                def check_environment():
                    if future.done():
                        exit_code = future.result()["exit_code"]
                        raise RuntimeError(f"evaluation environment exited before close (exit code {exit_code})")

                run_agent(config, task, seed, workspace, trial, context, cancel_event, check_environment, runner_python)
                check_environment()
            except CleanupError:
                raise
            except RuntimeError as exc:
                # Resolve Agent errors after the environment reports how the episode ended.
                execution_error = exc
            finally:
                if receipt is not None and not future.done() and not cancel_event.is_set():
                    try:
                        request = Request(receipt["url"], data=json.dumps({
                            "operation": "env.close", "trial_id": trial_id}).encode(),
                            headers={"Content-Type": "application/json"})
                        with urlopen(request, timeout=1) as response:
                            response.read()
                    except OSError:
                        # An environment failure may have closed the endpoint; the future owns the verdict.
                        pass
                if cancel_event.is_set() or receipt is None:
                    stopped.set()
                deadline = time.monotonic() + 120
                try:
                    while not future.done():
                        if cancel_event.is_set():
                            stopped.set()
                        if time.monotonic() >= deadline:
                            stopped.set()
                            raise TimeoutError("evaluation environment did not close")
                        time.sleep(.1)
                finally:
                    stopped.set()
            environment_result = future.result()
            if execution_error is not None:
                raise execution_error
            if environment_result["exit_code"]:
                raise RuntimeError("evaluation environment exited unsuccessfully")
    except Exception as exc:
        if isinstance(exc, EpisodeTimeout) and exc.timing["phase"] == "policy" and not cancel_event.is_set():
            entry["termination_reason"] = "time_limit"
        else:
            entry.update(state="cancelled" if cancel_event.is_set() else "failed",
                         error={"type": type(exc).__name__, "message": str(exc)})
            if isinstance(exc, CleanupError):
                result["cleanup_error"] = f"seed {seed}: {exc}"

    outcomes = list(robot.rglob("outcome.json"))
    entry["outcome"] = outcomes[0].relative_to(root).as_posix() if len(outcomes) == 1 else None
    result["exit_code"] = -15 if cancel_event.is_set() else int(entry["state"] != "completed" or not entry["outcome"])
    return result


def main(argv=None, *, environment=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent" if environment is None else "--request", dest="path", type=Path, required=True)
    path = parser.parse_args(argv).path
    if environment is None:
        cancelled, finished = Event(), Event()
        signal.signal(signal.SIGTERM, lambda *args: cancelled.set())
        signal.signal(signal.SIGINT, lambda *args: cancelled.set())

        def watch_cancel():
            while not finished.wait(.1):
                if path.with_name("cancel").is_file():
                    cancelled.set()
                    return

        Thread(target=watch_cancel, daemon=True).start()
        try:
            attempt = launch_agent(json.loads(path.read_text(encoding="utf-8")), cancel_event=cancelled)
            return int(attempt["status"]["state"] != "completed")
        finally:
            finished.set()
    payload = json.loads(path.read_text(encoding="utf-8"))
    arguments, root = payload["arguments"], path.parent.parent
    os.environ["PHYSICAL_RSI_CONTEXT"] = json.dumps(payload["context"])
    from services.robot_server.run import run_episode
    from services.robot_server.type import EpisodeSpec
    from services.robot_server.recording import EpisodeRecording, task_output_directory

    def run_one(policy):
        task = environment.get_task(arguments["suite"], arguments["task_name"])
        executor = os.environ[EXECUTOR_ENV]
        spec = EpisodeSpec(task=task, seed=arguments.get("seed", 1),
            max_steps=arguments["max_steps"],
            max_episode_time_s=arguments.get("max_episode_time_s", -1),
            camera_width=arguments.get("camera_width", 800), camera_height=arguments.get("camera_height", 512),
            init_mode=arguments.get("init_mode", "saved"),
            control_mode=arguments.get("control_mode", "joint_position"),
            benchmark_options=arguments.get("benchmark_options", {}))
        parent = task_output_directory(root, environment.benchmark, task) / f"{spec.seed:04d}"
        recording = EpisodeRecording(parent, capture_videos=not arguments.get("no_videos", False))
        return run_episode(spec, environment, policy, recording=recording, executor=executor)

    result = run_interactive(root, arguments, run_one)
    return 0 if result.execution_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
