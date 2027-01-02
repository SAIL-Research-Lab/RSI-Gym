"""ASPIRE Python command compatibility and seed-audit service routing."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from adapters.runtime.records import claude_transcripts
from clients.robot import RobotClient
from services.common.telemetry import current_context
from .tasks import service_task


def native_outcome(outcome):
    """Translate an in-memory result without changing the source JSON."""
    if outcome is None:
        return None
    result = dict(outcome)
    if "execution_ok" in result:
        result["program_ok"] = result["execution_ok"]
    reason = result.get("termination_reason")
    result["termination_reason"] = {
        "policy_completed": "program_completed", "policy_error": "program_error",
    }.get(reason, reason)
    return result


def read_seed_outcome(run_dir):
    try:
        outcome = native_outcome(json.loads((Path(run_dir) / "outcome.json").read_text()))
    except (OSError, ValueError):
        return None
    return {
        "program_ok": bool(outcome.get("program_ok")),
        "task_success": bool(outcome.get("task_success")),
        "termination_reason": outcome.get("termination_reason"),
        "steps_executed": outcome.get("steps_executed"),
        "run_dir": str(run_dir),
    }


def run_native_reader(arguments):
    """Run native scripts with adapter-owned result readers."""
    script = Path(arguments[0]).resolve()
    sys.argv = [str(script), *arguments[1:]]
    sys.path.insert(0, str(script.parent))
    spec = importlib.util.spec_from_file_location("_physical_rsi_aspire_reader", script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    if script.name == "run_validation.py":
        original = module.record_trial

        def record_trial(manifest, manifest_path, *, seed, run_dir, **options):
            if run_dir:
                local = Path(manifest_path).parent / "results" / f"{seed:04d}" / Path(run_dir).name
                if local.is_dir():
                    run_dir = local
            return original(manifest, manifest_path, seed=seed, run_dir=run_dir, **options)

        module.read_seed_outcome = read_seed_outcome
        module.record_trial = record_trial
    elif script.name == "evosearch_eval.py":
        original = module.trial_record

        def trial_record(seed, outcome, exit_code):
            return original(seed, native_outcome(outcome), exit_code)

        module.trial_record = trial_record
    else:
        raise ValueError("unsupported ASPIRE reader: " + script.name)
    return module.main()


def main(argv=None, *, launcher="python"):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] == ["--native-reader"]:
        return run_native_reader(arguments[1:])
    if launcher == "uv" or (len(arguments) >= 2 and arguments[0] == "run"):
        if len(arguments) < 2 or arguments[:2] not in (["run", "python"], ["run", "python3"]):
            raise ValueError("the native uv compatibility entry supports 'uv run python' only")
        arguments = arguments[2:]
    audit = next((item for item in arguments if item.endswith("audit_seeding.py")), None)
    if audit:
        if arguments[0] != audit:
            raise ValueError("seed audit must be invoked as a script")
        parser = argparse.ArgumentParser(prog="audit_seeding.py")
        parser.add_argument("check", choices=("vary", "repeat", "distinct", "modes"))
        parser.add_argument("--benchmark")
        parser.add_argument("--suite", required=True)
        parser.add_argument("--task-id", required=True, type=int)
        parser.add_argument("--init-mode", default="seeded")
        parser.add_argument("--seeds")
        parser.add_argument("--held-out")
        parser.add_argument("--development")
        options = vars(parser.parse_args(arguments[1:]))
        request = service_task({"diagnostic": "audit_seeding",
                                **{key: value for key, value in options.items() if value is not None}})
        if request["benchmark"] != "libero-pro":
            parser.error(f"audit_seeding.py supports LIBERO-Pro only; skip this diagnostic for {request['benchmark']}")
        directory = Path(os.environ.get("PHYSICAL_RSI_EXPERIMENT_DIR", "outputs")) / "seed-audits" / uuid4().hex
        client = RobotClient(os.environ.get("PHYSICAL_RSI_URL", "http://127.0.0.1:8500"))
        job = client.execute(request, directory)
        for name, stream in (("stdout.log", sys.stdout), ("stderr.log", sys.stderr)):
            path = directory / name
            if path.is_file():
                stream.write(path.read_text(encoding="utf-8", errors="replace"))
        if job.get("error"):
            print(job["error"], file=sys.stderr)
        result = job.get("result") or {}
        return result["exit_code"] if "exit_code" in result else (0 if job.get("status") == "succeeded" else 1)
    interpreter = os.environ.get("PHYSICAL_RSI_NATIVE_PYTHON", sys.executable)
    script_index = 0
    while script_index < len(arguments) and arguments[script_index] in {"-u", "-B"}:
        script_index += 1
    script = Path(arguments[script_index]) if script_index < len(arguments) else None
    if script and script.name in {"run_validation.py", "evosearch_eval.py"}:
        return subprocess.call([
            interpreter, *arguments[:script_index], "-m", "adapters.aspire.compat.python", "--native-reader",
            *arguments[script_index:]])
    if (script and script.match(".claude/skills/iterative-debugging/scripts/watchdog.py")
            and not any(arg.partition("=")[0] == "--subagent-dir" for arg in arguments)
            and (config_dir := os.environ.get("CLAUDE_CONFIG_DIR"))
            and (session := current_context().get("attempt_id"))):
        # The main transcript is available before the first worker creates subagents/.
        transcript = next(claude_transcripts(session, config_dir), None)
        if transcript is None:
            raise SystemExit(f"Claude session not found: {session}")
        arguments.extend(["--subagent-dir", str(transcript.with_suffix("") / "subagents")])
    return subprocess.call([interpreter, *arguments])


if __name__ == "__main__":
    raise SystemExit(main())
