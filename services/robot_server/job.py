"""Bind robot dispatches to their assigned GPU and invoke native executors."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from execution.local import RUNTIME_ENV
from execution import cleanup_status
from services.common.artifacts import open_regular
from services.common.processes import CleanupError

from .backends import BENCHMARKS, build_wrapper
from .backends.query import request_task
from .episode_clock import EpisodeTimeout
from .executors import EXECUTORS, EXECUTOR_ENV
from .executors.audit_seeding import AuditSeedingExecutor
from .slot import SlotExecution


def job_progress(record):
    """Read existing batch results and log timestamps; no monitoring process."""
    arguments, result = record["arguments"], record.get("result") or {}
    diagnostic = arguments.get("diagnostic")
    seeds = [] if diagnostic else arguments.get("seeds", [arguments.get("seed", 1)])
    active = record["status"] in {"queued", "running"}
    pending = "pending" if active else "cancelled" if record["status"] == "cancelled" else "not_completed"
    trials = {seed: {"seed": seed, "state": pending} for seed in seeds}
    interactive = arguments.get("executor") == "asp" and "batches" not in record
    if len(seeds) == 1 and (interactive or "seeds" not in arguments):
        trials[seeds[0]]["state"] = "completed" if record["status"] == "succeeded" else record["status"]
    for trial in result.get("trials", []):
        if trial.get("seed") in trials:
            trials[trial["seed"]].update(trial)
    for feedback in result.get("feedback", []):
        environment = feedback.get("environment") or {}
        seed = environment.get("seed", seeds[0] if len(seeds) == 1 else None)
        if seed in trials:
            execution = feedback.get("execution") or {}
            trials[seed].update(state="completed" if execution.get("ok") else "failed",
                               task_success=environment.get("task_success"), error=execution.get("error"))
    root, latest = Path(record["output_dir"]), None
    batches = record.get("batches", {"": {"seeds": seeds}})
    paths = []
    for directory, batch in batches.items():
        output = root / directory
        paths.extend((output / name, None) for name in ("stdout.log", "stderr.log", "batch-results.jsonl"))
        paths.extend((output / "logs" / f"seed_{seed:02d}.log", seed) for seed in batch["seeds"])
    for path, seed in paths:
        try:
            with open_regular(path) as stream:
                modified = os.fstat(stream.fileno()).st_mtime
                latest = max(latest or modified, modified)
                if seed is not None and active and trials[seed]["state"] == "pending":
                    trials[seed]["state"] = "running"
                if path.name != "batch-results.jsonl":
                    continue
                for line in stream:
                    try:
                        row = json.loads(line)
                    except (ValueError, UnicodeDecodeError):
                        continue  # A running worker may not have finished its last line.
                    if isinstance(row, dict) and row.get("seed") in trials:
                        trials[row["seed"]].update(
                            state="completed" if row.get("program_ok") else "failed",
                            task_success=row.get("task_success"), error=row.get("error"))
        except OSError:
            continue  # Results and seed logs do not exist before execution starts.
    if diagnostic:
        workers = record.get("reserved_workers", 1)
    elif "batches" in record:
        workers = sum(batch["workers"] for batch in batches.values() if batch["status"] == "running")
    else:
        workers = min(arguments.get("workers", 1), len(seeds)) if arguments.get("executor", "cap") == "cap" else 1
    return {"workers": workers, "seeds": seeds, "trials": list(trials.values()),
            "last_progress_at": datetime.fromtimestamp(latest, timezone.utc).isoformat() if latest is not None
                                else record.get("started_at", record.get("queued_at"))}


class RobotJobRunner:
    """Adapt assigned robot dispatches to native executors."""

    def __init__(self, config, *, execution_config=None, executors=None, audit_executor=None, provider=None):
        self.config = dict(config)
        self.max_episode_steps = self.config["max_episode_steps"]
        self.reset_timeout_s = self.config.get("reset_timeout_s", 600)
        self.max_episode_time_s = self.config.get("max_episode_time_s", 1200)
        self.runner_python = (execution_config or {}).get("runner_python")
        self.provider = provider
        self.executors = dict(executors or {})
        self.audit_executor = AuditSeedingExecutor() if audit_executor is None else audit_executor
        self.slots = {}

    def benchmark_name(self, arguments):
        name = arguments.get("benchmark", self.config.get("backend", "libero-pro"))
        if not isinstance(name, str) or name not in BENCHMARKS:
            raise ValueError(f"unknown benchmark: {name}")
        return name

    def benchmark(self, arguments, gpu=None):
        name = self.benchmark_name(arguments)
        config = {**self.config, "backend": name}
        if gpu is not None:
            section = {**config.get("benchmarks", {}).get(name, {}), "gpu": gpu}
            config["benchmarks"] = {**config.get("benchmarks", {}), name: section}
        return build_wrapper(config)

    def description(self):
        return {"benchmark": self.config.get("backend", "libero-pro"),
                "max_episode_steps": self.max_episode_steps, "max_episode_time_s": self.max_episode_time_s}

    def get_task(self, query):
        if set(query) - {"benchmark", "suite", "task_name"}:
            raise ValueError("task query supports benchmark, suite and task_name only")
        return request_task(self.benchmark(query), suite=query.get("suite"), task_name=query.get("task_name"))

    def _executor(self, name, process_runner):
        options = {"runner_python": self.runner_python} if name == "asp" else {}
        return EXECUTORS[name].create(process_runner=process_runner, provider=self.provider, **options)

    def _operation(self, arguments):
        arguments = dict(arguments)
        name = arguments.pop("executor", "cap")
        diagnostic = arguments.pop("diagnostic", None)
        if diagnostic is None:
            return name, self.executors.get(name), arguments
        if diagnostic == "audit_seeding":
            return None, self.audit_executor, arguments
        raise ValueError("unsupported native diagnostic")

    @staticmethod
    def execution_records(output_dir):
        """Only platform execution records, excluding copied method workspaces."""
        root = Path(output_dir)
        for pattern in ("process.json", "trials/*/process.json", "trials/*/agent-launch/process.json"):
            yield from root.glob(pattern)

    def cleanup_status(self, output_dir):
        """Read cleanup confirmations already published by the execution layer."""
        return "; ".join(f"{path.relative_to(output_dir)}: {error}"
                         for path in self.execution_records(output_dir)
                         if (error := cleanup_status(path))) or None

    def configure_runtime(self, benchmark):
        runtime = self.config.get("benchmarks", {}).get(benchmark.benchmark, {}).get("execution")
        if runtime and runtime.get("backend", "local") != "local":
            benchmark.variables[RUNTIME_ENV] = json.dumps({**runtime, "runner_python": self.runner_python,
                                                        "inherit_env": list(dict.fromkeys((*benchmark.variables, "EGL_PLATFORM")))})

    def execute(self, arguments, output_dir, *, gpu, usage_channel, cancel_event=None, metered=True, slots=()):
        """Return the batch result, execution error and cleanup error separately."""
        name, executor, arguments = self._operation(arguments)
        arguments["max_steps"] = self.max_episode_steps
        arguments["max_episode_time_s"] = self.max_episode_time_s
        benchmark = self.benchmark(arguments, gpu)
        if name is not None:
            benchmark.variables[EXECUTOR_ENV] = name
            if executor is None:
                slot, = slots
                process_runner = SlotExecution(self.slots[benchmark.benchmark, gpu, slot])
                executor = self._executor(name, process_runner)
        if gpu is not None:
            benchmark.variables["PHYSICAL_RSI_EXECUTION_ID"] = arguments.get("_context", {}).get(
                "job_id", Path(output_dir).name)
        self.configure_runtime(benchmark)
        result, error = None, None
        try:
            result = executor.execute(arguments, output_dir, benchmark=benchmark,
                usage_channel=usage_channel, cancel_event=cancel_event, metered=metered)
        except BaseException as exc:
            error = exc
            if isinstance(exc, EpisodeTimeout):
                result = exc.result

        try:
            cleanup_error = (result or {}).pop("cleanup_error", None)
            cleanup_error = cleanup_error or (str(error) if isinstance(error, CleanupError)
                                              else self.cleanup_status(output_dir))
        except Exception as exc:
            cleanup_error = f"{type(exc).__name__}: {exc}"
        return result, error, cleanup_error
