"""Launch ASPIRE's original campaign instructions in its own working copy."""
from functools import partial
from pathlib import Path
import re
import shutil
import subprocess
import sys

from adapters.cap.run import CodeAsPolicyAdapter
from adapters.runtime.runners.base import (
    NativeAgentProcess, archive_coding_conversation, coding_agent_command, native_model_binding,
)
from . import workspace
from services.common.experiment import prepare_experiment
from services.common.artifacts import write_json
from .compat.tasks import prepare_tasks


class ASPIREAdapter(CodeAsPolicyAdapter):
    freezing_file = Path(__file__).with_name("freezing.yaml")

    def propose(self, execution_request):
        source = Path(execution_request["program"])
        parts = source.parts
        numbered = source.parent.name == "code" and re.fullmatch(r"v\d+(?:_.+)?\.py", source.name)
        evolutionary = source.name == "code.py" and source.parent.name.startswith("candidate_")
        if not (numbered or evolutionary):
            return None
        # Include campaign/rerun/iteration directories; tasks often reuse v00.
        index = parts.index("outputs") + 1 if "outputs" in parts else 0
        version = Path(*parts[index:]).with_suffix("").as_posix()
        return {"type": "program", "version": version, "source": str(source)}

    def prepare(self, config, prepared) -> None:
        super().prepare(config, prepared)
        self._prepare_runner(config, prepared)
        method = prepared["method"]
        prepared["source_root"] = Path(method.get("source_root", "physical-rsi/ASPIRE")).resolve()
        process, tasks = prepared["process"], prepared["tasks"]
        mode = method.get("mode", "iterative-debugging")
        experiment_id = prepared["experiment_record"]["experiment_id"]

        if mode not in workspace.MODES:
            raise ValueError("unknown native ASPIRE mode")
        native = prepared["output_dir"] / "workspace"
        _, revision = prepare_experiment(prepared, prepared["source_root"],
            prepare_workspace=partial(workspace.prepare, interpreter=process.execution.python),
            copy_workspace=workspace.copy_for_inheritance)
        root = prepared["output_dir"]
        if not tasks or any(not {"benchmark", "suite", "task_name"} <= task.keys() for task in tasks):
            raise ValueError("ASPIRE requires benchmark/suite/task_name assignments")
        tasks = prepare_tasks(tasks, native)
        prepared["tasks"] = tasks
        prepared["experiment_record"].update(mode=mode, source_revision=revision, tasks=tasks)
        write_json(root / "task-map.json", tasks)
        skill_dir = Path(".claude/skills") / mode
        task_file = native / "outputs" / f"tasks-{experiment_id}.json"
        write_json(task_file, tasks)
        # Method entry and adapter-owned task/runtime instructions.
        method_prompt = (
            f"Resolve relative paths from the ASPIRE workspace root ({native}).\n"
            f"Read {skill_dir}/SKILL.md and follow the native ASPIRE {mode} workflow.\n"
            f"Read {skill_dir}/main-agent-prompt.md, docs/api-reference.md and docs/run-artifacts.md.\n"
            f"Read the task assignment from {task_file}.\n"
            "Pass these instructions, including the task file, RUN_ROOT and runtime paths, to workers and verifiers.\n"
        )

        latest = native / "outputs/runs/LATEST"
        resumed_campaign = prepared.get("resume") and (latest / "campaign.json").is_file()
        if not resumed_campaign:
            seeds = self._task_seeds(prepared)
            development, heldout = (seeds.get(name, []) for name in ("train", "validation"))
            subprocess.run([
                sys.executable, str(native / ".claude/skills/iterative-debugging/scripts/init_run.py"),
                "--tasks", str(task_file), "--name", experiment_id,
                "--dev-seeds", *map(str, development), "--heldout-seeds", *map(str, heldout),
                "--unseen-seeds", *map(str, heldout),
            ], cwd=native, check=True)
        run_root = latest.resolve(strict=True)
        method_prompt += (
            f"Use the initialized campaign at RUN_ROOT={run_root} and the seed assignments in campaign.json.\n")
        if resumed_campaign:
            method_prompt += "Continue the existing campaign from progress.md and saved artifacts.\n"
        if mode == "iterative-debugging":
            method_prompt += (
                "Use $RUN_ROOT/<benchmark>/<suite>/task_<id> with the unpadded task ID.\n"
                "Finish after development and skill verification. Skip native Stage 2 and its reruns.\n")
            live_file = run_root / "live_agents.txt"
            live_file.touch(exist_ok=True)
            if "adapters.runtime.runners.codex" in method["runner"]:
                watchdog = native / ".physical-rsi-bin/codex_watchdog.py"
                shutil.copyfile(Path(__file__).parent / "compat/codex_watchdog.py", watchdog)
                method_prompt += (
                    f'For Codex, override the watchdog launch command with "{watchdog.parent / "python3"}" "{watchdog}" '
                    f'--live-file "{live_file}" &\n'
                    "Before launch and on every dispatch or completion, update live_agents.txt with one active "
                    "Codex task_name returned by spawn_agent (e.g. /root/worker) or agent UUID per line.\n")

        method_prompt += (
            f"Use the Python and cap-harness entry points in {native / '.physical-rsi-bin'}.\n"
            "The robot service assigns GPUs and workers. Use platform.status with the job ID printed by "
            "cap-harness and wait while the job is queued.\n"
            "Running a program named code/vNN_*.py or candidate_*/code.py "
            "automatically publishes it for platform evaluation.\n")
        if any(task["benchmark"] == "robodojo" for task in tasks):
            method_prompt += (
                "For RoboDojo, pass --benchmark robodojo and --init-mode saved to cap-harness. "
                "Skip audit_seeding.py, which supports LIBERO-Pro only.\n")

        benchmark_prompt = "\n".join(dict.fromkeys(
            task["environment_instructions"] for task in tasks if task.get("environment_instructions")))
        platform_prompt = self.platform_prompt
        if not method.get("evaluation"):
            platform_prompt += f"\n\n{self.training_prompt}"
            method_prompt += (
                "For workers and verifiers, cap-harness run prints the local run directory. "
                "For run-batch, each results row has its own run_dir. "
                "Within a run, media/keyframes.json lists RGB and available depth paths relative to run_dir. "
                "step_index matches episode/steps.jsonl and tool_index matches index in logs/tool-failures.json. "
                "Follow the native role instructions for which artifacts to inspect.\n")
        prompt = "\n\n".join((platform_prompt, benchmark_prompt, method_prompt))
        prepared["manifest"] = {"native_root": str(native),
            "task_file": str(task_file),
            "client_bin": str(native / ".physical-rsi-bin"), "prompt": prompt,
            "python_paths": [str(native / "src")],
            "write_paths": [str(root / "seed-audits")]}

    def _prepare_runner(self, config, prepared):
        services = config["services"]
        llm_config = prepared["initial_config"].get("llm")
        if not llm_config:
            raise ValueError("requires an LLM binding")
        if llm_config["protocol"] == "openai":
            defaults = {"runner_protocol": "openai",
                "runner": [sys.executable, "-m", "adapters.runtime.runners.codex",
                           "--model", "{model}", "--base-url", "{base_url}", "--attempt-dir", "{attempt_dir}"]}
        else:
            defaults = {"runner_protocol": "anthropic",
                "runner": ["claude", "-p", "--session-id", "{attempt_id}", "--model", "{model}"]}
        method = {**defaults, **config["method"]}
        if method.get("runner_protocol") != llm_config["protocol"]:
            raise ValueError("choose a runner supporting the selected model protocol")
        process = NativeAgentProcess(prepared["output_dir"], sandbox=config.get("sandbox"),
            variables=method.get("variables"), python=method.get("python"))
        prepared.update(service_url=services["robot"], llm=native_model_binding(llm_config),
                        initial_config={**prepared["initial_config"], "method": method})
        prepared.update(method=method, process=process)
        prepared["experiment_record"].update(llm=prepared["llm"], task_protocol=config["tasks"],
            tasks=prepared["tasks"], frozen_components=prepared["frozen_components"])

    def execute(self, prepared):
        process = prepared["process"]
        manifest = {**prepared["manifest"], **prepared["experiment_record"],
                    "service_url": prepared["service_url"]}
        report = self._run_native_attempt(prepared, process,
            lambda current: coding_agent_command(process, current, prepared["method"]), manifest=manifest)
        report.pop("errors")  # Include runner errors once, after final cleanup.
        return report

    def _finalize(self, prepared, result):
        execution = prepared.get("execution")
        if execution is None:
            return
        try:
            archive_coding_conversation(execution)
        finally:
            report = prepared["process"].report(execution)
            prepared["merge_result"](report)
            if result["state"] != "cancelled" and report["state"] != "completed":
                result["state"] = report["state"]
            context = execution["manifest"]["context"]
            references = {"context": {name: context[name] for name in
                          ("experiment_id", "workspace_id", "attempt_id")}}
            result["usage"].setdefault("sources", []).extend([
                {"service": prepared["service_url"], "record": "jobs", **references},
                {"service": prepared["llm"]["base_url"], "record": "requests", **references}])
