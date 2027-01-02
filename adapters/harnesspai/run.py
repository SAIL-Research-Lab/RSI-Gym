"""HarnessPAI method adapter: prepare its workspace and launch native evolution."""
import json
import os
from pathlib import Path
import shutil

from adapters.cap.run import CAP_DOCS, CodeAsPolicyAdapter
from adapters.runtime.runners.base import NativeAgentProcess
from services.common.artifacts import write_json
from services.common.experiment import prepare_experiment


_IGNORE = shutil.ignore_patterns(".git", ".venv*", "__pycache__", "runs", "logs", "third_party",
                                 ".env*", "local.yaml", "*.yaml.bk")


def task_instruction(task, graph):
    """Use the graph's public task language when a layout is needed to resolve the task."""
    if task.get("instruction_is_placeholder") and graph.get("task"):
        return graph["task"]
    return task["instruction"]


def published_program(workspace):
    """Validation candidates may not have been promoted to the code library."""
    if workspace.name == "workspace" and (workspace.parent / "candidate.json").is_file():
        return json.loads((workspace.parent / "request.json").read_text(encoding="utf-8"))["program"]


class HarnessPAIAdapter(CodeAsPolicyAdapter):
    def prepare(self, config, prepared) -> None:
        super().prepare(config, prepared)
        task, = prepared["tasks"]
        method = prepared["method"]
        binding = prepared["initial_config"].get("llm")
        if not binding or (not method.get("evaluation") and binding.get("protocol") not in ("openai", "anthropic")):
            raise ValueError("HarnessPAI evolution requires an OpenAI or Anthropic LLM binding")
        source = Path(method.get("source_root", "physical-rsi/HarnessPAI")).resolve()
        output = prepared["output_dir"]
        _, revision = prepare_experiment(prepared, source, ignore=_IGNORE)
        workspace = output / "workspace"
        benchmark = "libero" if task["benchmark"] == "libero-pro" else task["benchmark"]
        graph = json.loads(Path(method["graph"]).read_text(encoding="utf-8"))
        instruction = task_instruction(task, graph)
        graph_path = workspace / ".gym" / benchmark / f"task{graph['task_id']}.json"
        graph_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(graph_path, graph)
        if not method.get("evaluation"):
            shutil.copytree(CAP_DOCS, workspace / "docs", dirs_exist_ok=True)
            shutil.copyfile(Path(__file__).with_name("TEMPLATE.md"),
                            workspace / "harnesspai/code_library/TEMPLATE.md")
        seeds = self._task_seeds(prepared)
        prepared.update(workspace=workspace, harnesspai={
            "assignment": {key: task[key] for key in ("benchmark", "suite", "task_name")},
            "evaluation": method.get("evaluation", False),
            "benchmark": benchmark, "suite": method.get("suite", task["suite"]),
            "instruction": instruction, "environment_instructions": task.get("environment_instructions", ""),
            "goal": task.get("goal"),
            "graph": str(graph_path), "task_id": graph["task_id"], "llm": binding,
            "seeds": list(dict.fromkeys([*seeds["train"], *seeds["validation"]])),
            "validation_seeds": seeds["validation"],
            "rounds": method.get("rounds", 10), "video_diagnosis": method.get("video_diagnosis", False),
            "eval_parallel": method.get("eval_parallel", 24),
            "evolution_options": {key: method[key] for key in (
                "probe_max_attempts", "codex_timeout", "codex_synth_timeout", "smoke_retries") if key in method},
            "provider": config.get("provider", {}), "init_mode": method.get("init_mode", "saved"),
        })
        if method.get("evaluation"):
            prepared["harnesspai"]["published_program"] = published_program(source)
        prepared["experiment_record"].update(tasks=[task], source_revision=revision, llm=binding)
        write_json(output / "task-map.json", [task])

    def execute(self, prepared):
        method = prepared["method"]
        workspace = prepared["workspace"]
        settings = prepared["harnesspai"]
        process = NativeAgentProcess(prepared["output_dir"], sandbox=prepared["initial_config"].get("sandbox"),
                                     variables=method.get("variables"), python=method.get("python"))
        resume_from = None
        if not settings["evaluation"]:
            for previous in prepared.get("previous_attempts", ()):
                run = previous / "harnesspai"
                # The success contract is written after the candidate workspace is ready.
                if (run / "candidate").is_dir() and (run / "success_contract.md").is_file():
                    resume_from = str(run)
                    break

        def command(manifest):
            root = Path(manifest["attempt_dir"])
            request = root / "harnesspai-request.json"
            llm = settings["llm"]
            write_json(request, {**settings, "run_dir": str(root / "harnesspai"), "resume_from": resume_from,
                "backend": process.backend,
                "robot_url": process.services.get("robot", prepared["service_url"]),
                "llm": {**llm, "base_url": process.services.get("llm", llm["base_url"])}})
            env = process.environment()
            env["PYTHONPATH"] = os.pathsep.join(filter(None, (
                process.execution.runtime_path, str(workspace), env.get("PYTHONPATH"))))
            env.update(HARNESSPAI_HOME=str(workspace), HARNESSPAI_RUNS_DIR=str(root / "runs"))
            spec = {"command": [process.python, "-m", "adapters.harnesspai.native", str(request)],
                    "cwd": str(workspace), "env": env, "write_paths": [str(workspace), str(root)]}
            if resume_from is not None and process.backend == "harbor":
                spec["read_only_paths"] = [resume_from]
            return spec

        return self._run_native_attempt(prepared, process, command, phase="evolve")
