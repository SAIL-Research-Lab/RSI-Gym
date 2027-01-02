"""Run Playground or submit a learned workspace for Gym evaluation."""
from functools import partial
from pathlib import Path

from adapters.asp.run import AgentAsPolicyAdapter
from clients.tasks import task_identity
from services.common.config import load_config
from services.common.experiment import prepare_experiment
from .workspace import UPSTREAM_ROOT, copy_inherited_workspace, prepare_workspace


class EmbodiedEvoAdapter(AgentAsPolicyAdapter):
    def prepare(self, config, prepared):
        super().prepare(config, prepared)
        deployment = load_config(config.get("services_config", "configs/services.yaml"))
        llm = prepared["initial_config"]["llm"]
        llm["sandbox_url"] = deployment.get("llm", {}).get("sandbox_url", llm["base_url"])
        tasks = config["tasks"]
        benchmark_file = UPSTREAM_ROOT.parents[1] / "configs" / "benchmarks" / f"{tasks['benchmark']}.yaml"
        prepared["initial_config"]["method"]["recipe_dir"] = tasks.get(
            "recipe_dir", load_config(benchmark_file).get("recipe_dir"))
        method = prepared["method"]
        evaluating = method.get("evaluation", False)
        source = Path(method["source_root"]) if evaluating else UPSTREAM_ROOT
        prepare_experiment(prepared, source,
                           prepare_workspace=partial(prepare_workspace, evaluating=evaluating),
                           copy_workspace=copy_inherited_workspace)
        prepared["native"] = prepared["output_dir"] / "workspace"

    def execute(self, prepared):
        evaluating = prepared["method"].get("evaluation")
        tasks = prepared["tasks"] if evaluating else prepared["tasks"][:1]
        frozen = (prepared["native"] / "frozen_harness").is_dir()
        candidates = prepared["candidates"]
        cancel_event = prepared["cancel_event"]
        result = {"state": "completed"}
        if not evaluating and frozen and any(entry["version"] == "v1" for entry in candidates.values()):
            return result

        for task in tasks:
            if cancel_event is not None and cancel_event.is_set():
                return {**result, "state": "cancelled"}
            request = {**task_identity(task), "executor": "asp", "policy_options": {"task": task}}
            if not evaluating and not frozen:
                if not candidates:
                    self.propose(request, version="v0", summary="Evaluate the starting workspace", prepared=prepared)
                state = self.run_agent(prepared, task, self._task_seeds(prepared)["train"][0],
                                       explore=True, evaluation=None, phase="train")
                result = {"state": state, "execution": {"record": prepared["attempts"][-1]["status_path"]}}
                if state != "completed":
                    return result
                if cancel_event is not None and cancel_event.is_set():
                    return {**result, "state": "cancelled"}
            self.propose(request, version="v1",
                         summary="Evaluate frozen Playground experience", prepared=prepared)
        return result
