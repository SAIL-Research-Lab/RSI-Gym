"""Manage Robot Server's prewarmed simulation slots."""
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import shutil
import tempfile
from threading import Event, Thread
import time
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

from execution import ExecutionResult, LocalExecution
from execution.local import RUNTIME_ENV
from services.common.artifacts import write_json
from services.common.processes import CleanupError
from .slot_worker import JOB_ENV
from .episode_clock import EpisodeTimeout, phase_deadline, record_timeout

logger = logging.getLogger(__name__)
startup_logger = logging.getLogger("uvicorn.error")

_STATE_TIMEOUT_SECONDS = 10
_MAX_CONSECUTIVE_STATE_TIMEOUTS = 6


def _request(url, path, data=None, *, timeout=2):
    request = Request(url + path, data=None if data is None else json.dumps(data).encode(),
                      headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(request, timeout=timeout) as response:
        return json.load(response)


@dataclass
class _Process:
    stop: Event = field(default_factory=Event)
    done: Event = field(default_factory=Event)
    url: str | None = None
    cleanup_error: CleanupError | None = None


class Slot:
    def __init__(self, jobs, key, directory, benchmark):
        self.jobs, self.key, self.directory = jobs, key, directory
        self.env = {**benchmark.runtime_env(), "PHYSICAL_RSI_BENCHMARK": key[0], "PHYSICAL_RSI_METERED": "0"}
        self.python = benchmark.python_executable
        self.harbor = RUNTIME_ENV in self.env
        self.stopping = Event()
        self.process = None
        self.state = "starting"
        self.thread = Thread(target=self._serve, name=f"robot-slot-{key[0]}-{key[1]}-{key[2]}")

    def _serve(self):
        receipt = self.directory / "ready.json"
        while not self.stopping.is_set():
            process = _Process()
            with self.jobs.lock:
                if self.stopping.is_set() or self.jobs.closing:
                    return
                self.process = process
            startup_deadline = time.monotonic() + 600

            def check_ready():
                if process.url is not None or process.stop.is_set():
                    return
                try:
                    url = json.loads(receipt.read_text(encoding="utf-8"))["url"]
                except FileNotFoundError:
                    if time.monotonic() >= startup_deadline:
                        raise TimeoutError("simulator did not become ready")
                    return
                endpoint = urlsplit(url)
                if endpoint.scheme != "http" or endpoint.hostname != "127.0.0.1":
                    raise ValueError("invalid slot endpoint")
                with self.jobs.lock:
                    if not self.jobs.closing and not process.stop.is_set():
                        process.url = url
                        self.state = "ready"
                        self.jobs._start(self.jobs.scheduler.online(*self.key))
                        total = self.jobs.scheduler.capacity
                        offline = sum(
                            gpu["offline"] for resource in self.jobs.scheduler.snapshot().values()
                            for gpu in resource["gpus"]
                        )
                        ready = total - offline
                        startup_logger.info("Simulator worker ready (%s GPU %d slot %d, %d/%d ready)", *self.key, ready, total)
                        if ready == total:
                            startup_logger.info("Simulator worker startup complete (%d/%d ready)", ready, total)

            try:
                with (self.directory / "stdout.log").open("ab") as stdout, \
                        (self.directory / "stderr.log").open("ab") as stderr:
                    receipt.unlink(missing_ok=True)
                    directory = str(self.directory)
                    spec = {"command": [self.python, "-u", "-m", "services.robot_server.slot_worker", "--directory", directory],
                            "cwd": directory, "env": self.env,
                            "process_record": str(self.directory / "process.json")}
                    context = {"execution_id": f"rsi-slot-{uuid4().hex[:16]}", "output_dir": directory}
                    result = LocalExecution().run(spec, context, stdout, stderr, cancel_event=process.stop,
                                                  check=check_ready)
                    if not process.stop.is_set():
                        raise RuntimeError(f"simulator exited with status {result.returncode}")
            except CleanupError as exc:
                process.cleanup_error = exc
                logger.error("Slot %s cleanup failed: %s", self.key, exc)
            except Exception as exc:
                logger.warning("Slot %s stopped: %s (logs: %s)", self.key, exc, self.directory)
            finally:
                with self.jobs.lock:
                    self.jobs.scheduler.offline(*self.key)
                    self.state = "failed" if process.cleanup_error else "restarting"
                    process.done.set()
            if process.cleanup_error or self.stopping.wait(1):
                return

    def _retire(self, process, *, job_id, reason):
        with self.jobs.lock:
            if self.process is process and not process.done.is_set():
                self.jobs.scheduler.offline(*self.key)
                self.state = "restarting"
                process.stop.set()
                startup_logger.info(
                    "Retiring simulator worker (%s GPU %d slot %d, job=%s): %s: %s",
                    *self.key, job_id, type(reason).__name__, reason,
                )
        process.done.wait()
        if process.cleanup_error:
            raise process.cleanup_error

    def run(self, entrypoint, output, env, *, cancel_event, check):
        with self.jobs.lock:
            process = self.process
            if self.state != "ready":
                raise RuntimeError("assigned simulation slot is unavailable")
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("simulation job cancelled")

        stage = Path(tempfile.mkdtemp(prefix="job-", dir=self.directory)) if self.harbor else output
        job_env = {key: env[key] for key in JOB_ENV if key in env}
        control = output / "control.json"
        published = False
        cleanup_confirmed = True
        try:
            if self.harbor:
                shutil.copytree(output / "input", stage / "input")
                if entrypoint.endswith(".cap.worker"):
                    request_file = stage / "input/request.json"
                    payload = json.loads(request_file.read_text(encoding="utf-8"))
                    payload.update(output_root=str(stage), program_path=str(stage / "input/program.json"))
                    write_json(request_file, payload)
                if trace := job_env.get("PHYSICAL_RSI_TRACE_FILE"):
                    trace_path = Path(trace).resolve()
                    if trace_path.is_relative_to(output):
                        job_env["PHYSICAL_RSI_TRACE_FILE"] = str(stage / trace_path.relative_to(output))

            request_id = uuid4().hex
            deadline = None
            try:
                _request(process.url, "/run", {"id": request_id, "entrypoint": entrypoint,
                                               "cwd": str(stage), "env": job_env})
                consecutive_timeouts = 0
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("simulation job cancelled")
                    if process.done.is_set():
                        raise RuntimeError("simulation slot exited; see slot logs")
                    if check is not None:
                        check()
                    timeout = _STATE_TIMEOUT_SECONDS
                    if deadline is not None:
                        timeout = min(timeout, max(.001, deadline[0] - time.monotonic()))
                    try:
                        status = _request(process.url, "/state", timeout=timeout)
                    except TimeoutError as exc:
                        if deadline is not None:
                            if time.monotonic() >= deadline[0]:
                                raise EpisodeTimeout(deadline[1], deadline[2]) from exc
                            continue
                        consecutive_timeouts += 1
                        if consecutive_timeouts == _MAX_CONSECUTIVE_STATE_TIMEOUTS:
                            raise TimeoutError(
                                f"simulation slot {self.key} /state timed out "
                                f"{consecutive_timeouts} times in a row ({_STATE_TIMEOUT_SECONDS}s each)"
                            ) from exc
                        continue
                    consecutive_timeouts = 0
                    deadline = phase_deadline(status, self.jobs.runner, time.monotonic())
                    if status["state"] == "broken":
                        raise RuntimeError("simulation slot failed; see job stderr.log")
                    if status["finished"] == request_id:
                        return status["exit_code"]
                    if self.harbor and entrypoint.endswith(".asp.worker") and not published:
                        try:
                            receipt = json.loads((stage / "control.json").read_text(encoding="utf-8"))
                        except FileNotFoundError:
                            pass
                        else:
                            write_json(control, receipt)
                            published = True
                    time.sleep(.1 if deadline is None else min(.1, max(0, deadline[0] - time.monotonic())))
            except BaseException as exc:
                cleanup_confirmed = False
                self._retire(process, job_id=env.get("PHYSICAL_RSI_EXECUTION_ID"), reason=exc)
                cleanup_confirmed = True
                if isinstance(exc, EpisodeTimeout):
                    record_timeout(stage, exc, self.jobs.runner.max_episode_time_s,
                                   cap=entrypoint.endswith(".cap.worker"))
                raise
        finally:
            if entrypoint.endswith(".asp.worker"):
                control.unlink(missing_ok=True)
            if self.harbor and cleanup_confirmed:
                # Publish into the normal artifact tree from this slot's private writable mount.
                shutil.copytree(stage, output, dirs_exist_ok=True, symlinks=True,
                                ignore=lambda path, names: {"input", "control.json", "control.tmp"} if Path(path) == stage else ())
                shutil.rmtree(stage)


class SlotExecution:
    """Run a native episode on its assigned simulator."""

    def __init__(self, slot):
        self.slot = slot

    def run(self, spec, context, stdout, stderr, *, cancel_event, check):
        code = self.slot.run(spec["entrypoint"], Path(spec["cwd"]), spec["env"],
                             cancel_event=cancel_event, check=check)
        return ExecutionResult(code)


class SlotPool:
    def __init__(self, root, jobs):
        self.jobs = jobs
        self.slots = {}
        runner = jobs.runner
        for name, gpus in jobs.scheduler.layout().items():
            for gpu, workers in gpus.items():
                for index in range(workers):
                    key = name, gpu, index
                    benchmark = runner.benchmark({"benchmark": name}, gpu)
                    runner.configure_runtime(benchmark)
                    directory = root / "slots" / name / f"{gpu}-{index}"
                    self.slots[key] = Slot(jobs, key, directory.resolve(), benchmark)

    def start(self):
        for slot in self.slots.values():
            slot.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            slot.thread.start()

    def states(self):
        with self.jobs.lock:
            return {"/".join(map(str, key)): slot.state for key, slot in self.slots.items()}

    def close(self):
        with self.jobs.lock:
            for slot in self.slots.values():
                slot.stopping.set()
                if slot.process:
                    slot.process.stop.set()
        for slot in self.slots.values():
            if slot.thread.ident is not None:
                slot.thread.join()
