"""Native CaP input, entrypoint and process execution."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

from services.common.artifacts import write_json
from services.common.budget import BudgetExceeded
from services.common.processes import CleanupError
from services.common.telemetry import child_context
from services.tooling import PROVIDER_ENV, provider_config
from ..base import BaseExecutor


RUN_OPTIONS = {"suite", "task_name", "seed", "max_steps", "max_episode_time_s", "camera_width",
               "camera_height", "init_mode", "benchmark_options", "flat_run_dir", "no_videos"}


def write_program_package(program, directory):
    """Materialize the submitted import tree; no host paths are accepted."""
    entry = program["entry_module"]
    parts = entry.split(".")
    files = program["files"]
    module_path = "/".join(parts)
    entry_file = next((name for name in (module_path + "/__main__.py", module_path + ".py")
                       if name in files), None)
    if not all(part.isidentifier() for part in parts) or entry_file is None:
        raise ValueError("CaP entry_module must identify a submitted Python module")
    for name, source in files.items():
        segments = name.split("/")
        if any(part in {"", ".", ".."} or "\\" in part or ":" in part for part in segments):
            raise ValueError(f"invalid CaP package file path: {name!r}")
        destination = directory.joinpath(*segments)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(source, encoding="utf-8", newline="\n")
    return {"entry_file": entry_file}


class CapExecutor(BaseExecutor):
    """Native CaP execution with a process runner bound at construction."""

    def __init__(self, process_runner=None, *, provider=None):
        super().__init__(process_runner)
        self.provider = provider_config(provider)

    def execute(self, arguments, output_dir, *, benchmark, usage_channel, cancel_event=None, metered=True):
        """Keep the native program, environment interaction and recording workflow intact."""
        arguments = dict(arguments)
        context = arguments.pop("_context", {})
        output_dir = Path(output_dir).resolve()
        inputs = output_dir / "input"
        inputs.mkdir(parents=True, exist_ok=True)
        program = inputs / "program.json"
        program.write_text(json.dumps(write_program_package(arguments["program"], inputs / "package")), encoding="utf-8")
        options = {key: arguments[key] for key in RUN_OPTIONS & arguments.keys()
                   if arguments[key] is not None}
        seeds = arguments.get("seeds")
        directory = output_dir
        if seeds is not None:
            seed, = seeds
            directory = output_dir / f"{seed:04d}"
            options.update(seed=seed, batch_episode=True)
            context = child_context(context)
            log_path = output_dir / "logs" / f"seed_{seed:02d}.log"
            log_path.parent.mkdir()
            log_path.touch()

        failure = None
        try:
            if seeds is not None:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("evaluation cancelled")
                shutil.copytree(inputs, directory / "input")
            request = directory / "input" / "request.json"
            write_json(request, {**options, "program_path": str(request.parent / "program.json"),
                                 "output_root": str(directory)})
            result = self.run_native(["--request", str(request)], directory,
                entrypoint="services.robot_server.executors.cap.worker", python=benchmark.python_executable,
                env={**benchmark.runtime_env(), "PHYSICAL_RSI_BENCHMARK": benchmark.benchmark,
                     PROVIDER_ENV: json.dumps(provider_config(self.provider, arguments.get("provider")))},
                usage_channel=usage_channel, cancel_event=cancel_event, context=context)
        except Exception as exc:
            if seeds is None:
                raise
            failure = exc
            result = {"exit_code": 1}

        result["feedback"] = [
            {"run_dir": path.parent.relative_to(output_dir).as_posix(),
             **json.loads(path.read_text(encoding="utf-8"))}
            for path in sorted(directory.rglob("feedback.json"))]
        if seeds is None:
            result["trials"] = []
            return result

        # ASPIRE consumes one progress row and one log per dispatched seed.
        row = dict(seed=seed, ok=False, run_dir=None, program_ok=None, task_success=None,
                   termination_reason=None, wall_s=0.0, worker_pid=None, worker_seed_index=None,
                   max_rss_mb=None, error=None)
        report = directory / "seed-result.json"
        if report.is_file():
            row.update(json.loads(report.read_text(encoding="utf-8")))
            row["run_dir"] = str(directory / row["run_dir"])
        if row["ok"]:
            row["error"] = None
        elif failure is not None:
            row["error"] = f"{type(failure).__name__}: {failure}"
        elif result["exit_code"]:
            row["error"] = f'episode exited with code {result["exit_code"]}'
        else:
            row["error"] = "episode did not produce a seed result"

        with log_path.open("wb") as log:
            for name in ("stdout.log", "stderr.log"):
                path = directory / name
                if path.is_file():
                    with path.open("rb") as stream:
                        shutil.copyfileobj(stream, log)

        (output_dir / "batch-results.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
        (output_dir / "stdout.log").write_text(
            f"seed {seed}: task_success={row['task_success']} program_ok={row['program_ok']}\n", encoding="utf-8")
        outcome = Path(row["run_dir"]) / "outcome.json" if row["run_dir"] else None
        trial = {"seed": seed, "state": "completed" if row["program_ok"] else "failed",
                 "outcome": outcome.relative_to(output_dir).as_posix() if outcome and outcome.is_file() else None}
        if row["error"]:
            trial["error"] = row["error"]
        if isinstance(failure, BudgetExceeded):
            raise failure
        result["trial"] = trial
        result["exit_code"] = int(not row["ok"] or isinstance(failure, CleanupError))
        if isinstance(failure, CleanupError):
            result["cleanup_error"] = str(failure)
        return result
