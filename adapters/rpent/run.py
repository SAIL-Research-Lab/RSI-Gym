"""RPent experiment preparation, attempt scheduling and artifact collection."""
import json
from pathlib import Path

from adapters.asp.env import control_arguments
from adapters.asp.run import AgentAsPolicyAdapter
from evaluation import submit_baseline
from services.common.experiment import prepare_experiment
from services.common.artifacts import write_json
from . import workspace
from .compat.agent import prepare_prompts


def evaluation_request(task):
    """Submit a strategy; the common evaluator supplies the full eval seed list."""
    return {**control_arguments(task), "executor": "asp",
        "policy_options": {"task": task}}


class RPentAdapter(AgentAsPolicyAdapter):
    """Own experiment orchestration; native RPent owns exploration and memory saving."""
    finalize_before_cleanup = True
    freezing_file = Path(__file__).with_name("freezing.yaml")

    def prepare(self, config, prepared) -> None:
        super().prepare(config, prepared)
        llm = prepared["initial_config"]["llm"]
        default_planner = {"openai": "api", "anthropic": "claude_code"}[llm["protocol"]]
        method = {"mode": "explore",
                  "max_turns": 1_000_000, "planner_timeout_s": 1_000_000,
                  "reasoning_effort": "none", "explore_sessions": 3,
                  "attempts_per_session": 5, **prepared["method"]}
        planners = method.pop("planner_by_model", {})
        method.setdefault("planner", planners.get(llm["model"], default_planner))
        method["max_episode_steps"] = prepared["robot_client"].request("/v1/backend")["max_episode_steps"]
        tasks = prepared["tasks"]
        if any(task["benchmark"] == "libero-pro" for task in tasks):
            controller_path = (Path(__file__).resolve().parents[2] / "third_party/robosuite/robosuite"
                               / "controllers/config/osc_pose.json")
            controller = json.loads(controller_path.read_text(encoding="utf-8"))
            method["vla_action_bounds"] = {
                name: controller[name] for name in ("input_min", "input_max", "output_min", "output_max")}
        if method.get("evaluation"):
            method["mode"] = "evaluate"
        source = Path(method.get("source_root", "physical-rsi/RPent")).resolve()
        _, revision = prepare_experiment(prepared, source,
            prepare_workspace=workspace.prepare, copy_workspace=workspace.copy_for_inheritance)
        native = prepared["output_dir"] / "workspace"
        prepare_prompts(native, config["tasks"]["benchmark"])
        memory = workspace.prepare_memory(native, method.get("memory_dir"))
        prepared.update(native=native, memory=memory, method=method)
        prepared["initial_config"]["method"] = method
        prepared["experiment_record"].update(tasks=tasks, source_revision=revision)
        write_json(prepared["output_dir"] / "task-map.json", tasks)

    def execute(self, prepared):
        """Schedule RPent tasks and seeds through the shared AsP launcher."""
        method = prepared["method"]
        if method["mode"] == "evaluate":
            for task in prepared["tasks"]:
                if prepared["cancel_event"] is not None and prepared["cancel_event"].is_set():
                    return {"state": "cancelled"}
                self.propose(evaluation_request(task),
                             summary="Evaluate the initial strategy from this workspace",
                             prepared=prepared)
            return {"state": "completed"}
        if not prepared.get("resume"):
            for task in prepared["tasks"]:
                if prepared["cancel_event"] is not None and prepared["cancel_event"].is_set():
                    return {"state": "cancelled"}
                submit_baseline(self, prepared, evaluation_request(task), candidate_type="agent")
        cancel_event = prepared["cancel_event"]
        # Native exploration uses only the first configured train seed.
        train = self._task_seeds(prepared).get("train", [])
        if not train:
            return {"state": "completed"}
        seed = train[0]
        task_fields = ("benchmark", "suite", "task_name")
        completed = set()
        for previous in prepared.get("previous_attempts", ()):
            record = json.loads((previous / "execution.json").read_text(encoding="utf-8"))
            if (record["phase"] == "train" and record["seed"] == seed
                    and record["state"] == "completed" and record.get("returncode") == 0):
                completed.add(tuple(record["task"][key] for key in task_fields))

        for task in prepared["tasks"]:
            if cancel_event is not None and cancel_event.is_set():
                return {"state": "cancelled"}
            if prepared["complete_event"].is_set():
                return {"state": "completed"}
            if tuple(task[key] for key in task_fields) in completed:
                continue
            if self.run_agent(prepared, task, seed, explore=True,
                              evaluation=evaluation_request(task), phase="train") == "cancelled":
                return {"state": "cancelled"}
        return {"state": "completed"}

    def _finalize(self, prepared, result):
        """Register RPent's native outputs and learned memory before job archival."""
        for attempt in prepared["attempts"]:
            root = attempt["output_dir"]
            native_result = root / "native-result.json"
            if native_result.is_file():
                attempt["status"]["native_result"] = native_result.relative_to(prepared["output_dir"]).as_posix()
                result["artifacts"].append({"kind": "execution", "path": str(native_result)})
            result["artifacts"].extend({"kind": "native", "path": str(path)}
                for path in (root / "native").rglob("*") if path.is_file() and not path.is_symlink())
        memory = prepared.get("memory")
        if memory is not None:
            result["artifacts"].extend({"kind": "memory", "path": str(path)}
                for path in memory.rglob("*") if path.is_file() and not path.is_symlink())
