"""Run one CaP episode in a native process."""
from __future__ import annotations

import argparse
import ast
from contextlib import redirect_stdout
from dataclasses import replace
from importlib import import_module
from importlib.util import resolve_name
from io import StringIO
from itertools import count
import json
import os
from pathlib import Path, PurePosixPath
import random
import shutil
import sys
import time
from types import ModuleType

import numpy as np

from cap_harness.contracts import (
    ArmCommand, MotionStrategy, Pose, RobotAction, SynchronizedTrajectory, Trajectory,
)
from cap_harness.errors import ApiError, ErrorCode
from cap_harness.runtime import MOTION_TOOLS, ProgramExecutor, public_value, tool_namespace

from services.common.artifacts import write_json
from services.robot_server.recording import EpisodeRecording
from services.robot_server.type import PolicyResult


ALLOWED_IMPORTS = frozenset({"math"})
_NUMPY_REDUCTION_MODULES = frozenset({"numpy.core._methods", "numpy._core._methods"})
_SEEDS_RUN = count()


def _public_getattr(value, name, /, *default):
    if type(name) is not str or not name.isidentifier() or name.startswith("_"):
        raise AttributeError("CaP only exposes public attributes")
    return getattr(value, name, *default)


def _public_hasattr(value, name, /):
    try:
        _public_getattr(value, name)
    except AttributeError:
        return False
    return True


_SAFE_BUILTINS = {value.__name__: value for value in (
    Exception, AttributeError, IndexError, KeyError, NameError, OverflowError, RuntimeError,
    StopIteration, TypeError, ValueError, abs, all, any, bool, dict, enumerate,
    float, int, isinstance, iter, len, list, max, min, next, print, range, reversed, round,
    set, sorted, str, sum, tuple, zip,
)}
_SAFE_BUILTINS.update(getattr=_public_getattr, hasattr=_public_hasattr)
_SAFE_CONSTRUCTORS = {value.__name__: value for value in (
    ArmCommand, MotionStrategy, Pose, RobotAction, SynchronizedTrajectory, Trajectory,
)}


class _ProgramValidator(ast.NodeVisitor):
    _forbidden_nodes = (
        ast.AsyncFunctionDef, ast.Await, ast.ClassDef, ast.Delete,
        ast.Global, ast.Nonlocal, ast.With,
    )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if (node.level == 0
                or any(alias.name == "*" or alias.name.startswith("__")
                       or (alias.asname or "").startswith("__") for alias in node.names)):
            raise ValueError("only explicit relative imports from the program package are allowed")

    def generic_visit(self, node: ast.AST) -> None:
        if isinstance(node, self._forbidden_nodes):
            raise ValueError(f"{type(node).__name__} is not allowed in generated programs")
        super().generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name not in ALLOWED_IMPORTS or alias.asname is not None:
                raise ValueError(
                    f"Import of {alias.name!r} is not allowed; only {sorted(ALLOWED_IMPORTS)} "
                    "may be imported, without aliasing"
                )
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("_"):
            raise ValueError("private and dunder attribute access is not allowed")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id.startswith("__"):
            raise ValueError("dunder names are not allowed")
        self.generic_visit(node)


def _compile_program(source, filename):
    tree = ast.parse(source, filename=filename, mode="exec")
    _ProgramValidator().visit(tree)
    return compile(tree, filename, "exec")


class _ProgramRecording(EpisodeRecording):
    """Keep CaP rewards aggregate-only and expose the native program verdict."""

    def _step_fields(self, step_index, reward):
        return {"simulator_time_s": step_index / self.frequency}

    def _outcome(self, result, episode):
        outcome = super()._outcome(result, episode)
        outcome["program_ok"] = result.execution_ok
        if hasattr(self, "frequency"):
            outcome["simulator_duration_s"] = episode.state.step_count / self.frequency
        return outcome


class _TaskComplete(BaseException):
    """Stop the submitted policy at a confirmed successful terminal transition."""


def _tool_failure(call):
    error = call.error
    return {
        "index": call.index, "tool": call.tool, "ok": False, "duration_s": call.duration_s,
        "failure_code": call.failure_code,
        "error_type": call.error_type or (type(error).__name__ if error is not None else None),
        "error_message": call.error_message or (str(error)[:256] if error is not None else None),
    }


def _program_tools(executor, trace, episode):
    call_indices = count()

    def wrap(name, function):
        def invoke(*args, **kwargs):
            trace.tool_index = next(call_indices)
            result = function(*args, **kwargs)
            if (name in MOTION_TOOLS and episode.state.terminated
                    and not episode.state.truncated and episode.state.success_at is not None
                    and getattr(result, "terminated", False)
                    and (result.ok or getattr(result.error, "code", None) == ErrorCode.TERMINATED)):
                raise _TaskComplete
            return result

        return invoke

    return tool_namespace({name: wrap(name, function) for name, function in executor.public_tools().items()})


def _execute_package(root, entry_file, registry, *, episode=None):
    """Run one package over the current episode's tools, with a fresh module cache."""
    output, loaded = StringIO(), {}
    executor = ProgramExecutor(registry, recorder=getattr(registry, "trace", None))

    completed = False

    def finish(value, error=None):
        calls = executor.calls
        record = {"ok": error is None, "result": value, "error": error,
                  "calls": calls, "stdout": output.getvalue()}
        # A successful terminal motion can carry the native TERMINATED flag.
        attempted = calls[:-1] if completed else calls
        failures = [_tool_failure(call) for call in attempted if not call.ok]
        return PolicyResult(error is None, record, error), failures

    def failed(code, message, **details):
        return finish(None, ApiError(code=code, message=message, details=details))

    source = (root / entry_file).read_text(encoding="utf-8")
    if not source.strip():
        return failed(ErrorCode.INVALID_REQUEST, "code must be a non-empty string")
    try:
        entry = _compile_program(source, entry_file)
    except (SyntaxError, ValueError) as exc:
        return failed(ErrorCode.INVALID_REQUEST, f"program rejected: {exc}")

    def load(name):
        if name in loaded:
            return loaded[name]
        path = root.joinpath(*name.split("."))
        is_package = path.is_dir()
        source = path / "__init__.py" if is_package else path.with_suffix(".py")
        has_source = source.is_file()
        if not is_package and not has_source:
            raise ImportError(f"no submitted CaP module {name!r}")
        module = loaded[name] = ModuleType(name)
        module.__dict__.update(namespace, __package__=name if is_package else name.rpartition(".")[0])
        if has_source:
            exec(_compile_program(source.read_text(encoding="utf-8"), source.relative_to(root).as_posix()),
                 module.__dict__)
        return module

    def import_local(name, globals, locals, fromlist, level):
        if level == 0:
            if name in _NUMPY_REDUCTION_MODULES and not fromlist:
                return import_module(name)
            if name not in ALLOWED_IMPORTS:
                raise ImportError(f"import of {name!r} is not allowed in generated programs")
            return import_module(name)
        module_name = resolve_name("." * level + name, globals["__package__"])
        module = load(module_name)
        for item in fromlist:
            if not hasattr(module, item):
                setattr(module, item, load(f"{module_name}.{item}"))
        return module

    tools = _program_tools(executor, registry.trace, episode) if episode is not None else executor.public_namespace()
    namespace = {"__builtins__": {**_SAFE_BUILTINS, "__import__": import_local},
                 **_SAFE_CONSTRUCTORS, **tools}
    defaults = getattr(registry, "default_motion_strategy", None)
    if defaults is not None:
        def motion_strategy(*args, **kwargs):
            return MotionStrategy(*args, **kwargs) if args else replace(defaults, **kwargs)

        namespace["MotionStrategy"] = motion_strategy
    environment = {**namespace, "__package__": ".".join(PurePosixPath(entry_file).parts[:-1])}
    try:
        with redirect_stdout(output):
            try:
                exec(entry, environment)
            except _TaskComplete:
                completed = True
        value = public_value(environment.get("result"))
    except Exception as exc:
        return failed(ErrorCode.EXECUTION_FAILED, f"program execution failed: {type(exc).__name__}: {exc}",
                      exception_type=type(exc).__name__)
    return finish(value)


def run_episode(environment, spec, program_path, parent, *, executor, capture_videos):
    """One seed: the platform owns the episode and CaP supplies the policy."""
    from cap_harness.run import RunOutcome
    from services.robot_server.run import run_episode as run

    program_path = Path(program_path).resolve()
    program = json.loads(program_path.read_text(encoding="utf-8"))
    recording = _ProgramRecording(parent, capture_videos=capture_videos,
                                  policy_result_path="source/program-result.json")
    source_dir = recording.root / "source"
    shutil.copytree(program_path.parent / "package", source_dir)

    def execute_policy(episode, tools):
        from cap_harness.artifacts import redact

        with tools.trace.open_trace():
            result, failures = _execute_package(source_dir, program["entry_file"], tools, episode=episode)
        logs = recording.root / "logs"
        logs.mkdir()
        (logs / "program.stdout").write_text(str(redact(result.value["stdout"])), encoding="utf-8")
        recording.serializer.dump(logs / "tool-failures.json", failures)
        return result

    result = run(spec, environment, execute_policy, recording=recording, executor=executor)
    return RunOutcome(run_dir=result.run_dir, program_ok=result.execution_ok,
        task_success=result.task_success, protocol_success=result.protocol_success,
        termination_reason={"policy_completed": "program_completed", "policy_error": "program_error"}.get(
            result.termination_reason, result.termination_reason))


def main(argv=None, *, environment):
    from services.robot_server.backends import BENCHMARKS
    from services.robot_server.executors import EXECUTOR_ENV
    from services.robot_server.recording import task_output_directory
    from services.robot_server.type import EpisodeSpec

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    arguments = json.loads(parser.parse_args(argv).request.read_text(encoding="utf-8"))
    output_root = Path(arguments["output_root"])
    seed = arguments.get("seed", 1)
    random.seed(seed)
    np.random.seed(seed)
    started = time.monotonic()
    batch_episode = arguments.get("batch_episode", False)
    task = environment.get_task(arguments["suite"], arguments["task_name"])
    executor = os.environ[EXECUTOR_ENV]
    binding = BENCHMARKS[environment.benchmark].bindings[executor]
    spec = EpisodeSpec(task=task, seed=seed, max_steps=arguments["max_steps"],
        max_episode_time_s=arguments.get("max_episode_time_s", -1),
        camera_width=arguments.get("camera_width", 800), camera_height=arguments.get("camera_height", 512),
        init_mode=arguments.get("init_mode", "saved"), control_mode=binding.control_mode,
        benchmark_options=arguments.get("benchmark_options", {}))
    parent = output_root
    if not arguments.get("flat_run_dir", False):
        parent = task_output_directory(parent, environment.benchmark, task)
    if not batch_episode:
        parent /= f"{seed:04d}"
    outcome = run_episode(environment, spec, arguments["program_path"], parent,
                          executor=executor, capture_videos=not arguments.get("no_videos", False))
    print(f"run: {outcome.run_dir}", flush=True)
    print(f"program_ok={outcome.program_ok} task_success={outcome.task_success} "
          f"protocol_success={outcome.protocol_success} termination_reason={outcome.termination_reason}", flush=True)
    if batch_episode:
        max_rss = None
        if sys.platform != "win32":
            from cap_harness.batch import _max_rss_mb

            max_rss = _max_rss_mb()

        write_json(output_root / "seed-result.json", {
            "ok": outcome.termination_reason != "harness_error",
            "run_dir": Path(outcome.run_dir).relative_to(output_root).as_posix(),
            "program_ok": outcome.program_ok, "task_success": outcome.task_success,
            "termination_reason": outcome.termination_reason, "wall_s": round(time.monotonic() - started, 3),
            "worker_pid": os.getpid(), "worker_seed_index": next(_SEEDS_RUN), "max_rss_mb": max_rss})
    return 0 if outcome.program_ok else 1
