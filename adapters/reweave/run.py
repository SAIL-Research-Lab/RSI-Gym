"""Run or evolve a ReWeave Harness on training layouts of one Gym task."""
import json
import math
from pathlib import Path

from adapters.asp.run import AgentAsPolicyAdapter
from services.common.experiment import prepare_experiment

from .compat import ROBOTS, control_arguments, job_arguments
from .workspace import HARNESS, bind_transfer


class ReWeaveAdapter(AgentAsPolicyAdapter):
    """Keep the active Harness in the workspace and search evidence in the attempt."""

    def prepare(self, config, prepared):
        super().prepare(config, prepared)
        if len(prepared["tasks"]) != 1 or prepared["tasks"][0]["benchmark"] not in ROBOTS:
            raise ValueError("ReWeave requires one LIBERO-Pro or RoboDojo task")
        benchmark = prepared["tasks"][0]["benchmark"]
        if prepared["initial_config"]["llm"]["protocol"] != "anthropic":
            raise ValueError("ReWeave's Claude Code session requires an Anthropic Gym route")
        method = prepared["method"]
        if "_resume_attempt" in method:
            raise ValueError("ReWeave recovery is selected by Gym --resume, not the method config")
        robot = ROBOTS[benchmark].name
        provider = f"pi05_{robot}_rlinf"
        if provider not in config.get("provider", {}):
            raise ValueError(f"Configure provider.{provider} in the services deployment")
        # Retain the measured conditions of an existing run across template changes.
        previous = prepared["experiment_record"]["config"]["method"] if prepared.get("resume") else {}
        method["vla_provider"] = provider
        method["planner"] = "claude_code"
        for key, default in (("max_turns", 1_000_000), ("planner_timeout_s", 0),
                             ("reasoning_effort", "low" if robot == "robodojo" else "medium")):
            method.setdefault(key, previous.get(key, default))
        train = self._task_seeds(prepared)["train"]
        seed = train[0]
        backend = prepared["robot_client"].request("/v1/backend")
        method["max_episode_steps"] = backend["max_episode_steps"]
        if not method.get("evaluation"):
            search = method.get("evolution", {})
            deadlines = ("analysis_wall_time_s", "author_wall_time_s")
            allowed = {"workers", "max_rounds", "max_authors_per_round", "publish", "dev_seeds", *deadlines}
            if not isinstance(search, dict) or set(search) - allowed:
                raise ValueError("invalid ReWeave evolution settings")
            search = {"workers": backend["resources"][benchmark]["workers"], "max_rounds": 1_000_000,
                      "publish": True, "dev_seeds": train, **previous.get("evolution", {}), **search}
            for key, minimum in (("max_rounds", 0), ("max_authors_per_round", 1), ("workers", 1)):
                value = search.get(key, 1)
                if type(value) is not int or value < minimum:
                    raise ValueError(f"ReWeave {key} must be an integer >= {minimum}")
            if type(search["publish"]) is not bool:
                raise ValueError("ReWeave publish must be a boolean")
            for key in deadlines:
                value = search.get(key)
                if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
                    raise ValueError(f"ReWeave {key} must be positive seconds or null")
            seeds = search["dev_seeds"]
            if (not isinstance(seeds, list) or not seeds or any(type(s) is not int or s not in train for s in seeds)
                    or len(set(seeds)) != len(seeds)):
                raise ValueError("ReWeave requires distinct seeds from the training partition")
            seed = seeds[0]
            method["evolution"] = search
        source = Path(method["source_root"]).resolve()
        if not (source / "reweave/benchmarks" / robot / "robot_spec.py").is_file():
            raise ValueError(f"expected a ReWeave checkout at {source}")
        _, revision = prepare_experiment(prepared, source)
        workspace = prepared["output_dir"] / "workspace"
        if not prepared.get("resume"):
            if prepared["inherit_from"] or method.get("evaluation"):
                transfer = bind_transfer(
                    workspace, control_arguments(prepared["tasks"][0]),
                    prepared["initial_config"]["llm"]["model"], back=bool(method.get("evaluation")))
                if transfer:
                    prepared["experiment_record"]["reweave_transfer"] = transfer
            elif (workspace / HARNESS).exists():
                raise ValueError("a fresh ReWeave run requires a clean source checkout")
        prepared.update(native=workspace, seed=seed)
        prepared["initial_config"]["method"] = {**method, "seed": seed}
        prepared["experiment_record"].update(tasks=prepared["tasks"], source_revision=revision)

    def execute(self, prepared):
        task = prepared["tasks"][0]
        evaluation = {**job_arguments(task), "policy_options": {"task": task}}
        if prepared["method"].get("evaluation"):
            self.propose(evaluation, summary="Frozen ReWeave workspace", prepared=prepared)
            return {"state": "completed"}
        if prepared.get("resume"):
            for root in prepared["previous_attempts"]:
                record = json.loads((root / "execution.json").read_text(encoding="utf-8"))
                if record.get("phase") != "train" or record.get("task") != task:
                    continue
                config = prepared["initial_config"]
                old = json.loads((root / "config.json").read_bytes())
                keys = ("seed", "max_turns", "reasoning_effort", "planner_timeout_s", "evolution")
                if (any(old["method"].get(k) != config["method"].get(k) for k in keys)
                        or old["llm"]["model"] != config["llm"]["model"]):
                    raise ValueError("ReWeave resume requires the original model, layouts and search settings")
                if record.get("state") == "completed" and record.get("returncode") == 0:
                    return {"state": "completed"}
                if (root / "native/evolution/evolution.json").is_file():
                    if config.get("sandbox", {}).get("backend") == "harbor":
                        raise ValueError("ReWeave recovery needs write access to the original local search directory")
                    config["method"] = {**config["method"], "_resume_attempt": root.name}
                    break
        state = self.run_agent(prepared, task, prepared["seed"], explore=False,
                               evaluation=evaluation, phase="train")
        return {"state": state}

    def _finalize(self, prepared, result):
        for attempt in prepared["attempts"]:
            path = attempt["output_dir"] / "native-result.json"
            if path.is_file():
                attempt["status"]["native_result"] = path.relative_to(prepared["output_dir"]).as_posix()
                result["artifacts"].append({"kind": "execution", "path": str(path)})
                previous = prepared["initial_config"]["method"].get("_resume_attempt")
                origin = prepared["output_dir"] / "attempts" / previous if previous else path.parent
                report = origin / "native/evolution/report.json"
                if report.is_file():
                    result["artifacts"].append({"kind": "reweave_report", "path": str(report)})
