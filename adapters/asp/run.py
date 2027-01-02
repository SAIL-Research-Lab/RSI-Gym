"""Shared agent-as-policy launching and agent-owned candidate publication."""
import os
from pathlib import Path
from uuid import uuid4

from adapters.base import MethodAdapter
from clients.http import RequestError
from services.common.artifacts import write_json
from adapters.runtime.runners.base import NativeAgentProcess
from evaluation import call_evaluation, register as register_evaluation


NATIVE_MODULES = {
    "embodiedevo": "adapters.embodiedevo.native",
    "reweave": "adapters.reweave.native",
    "rpent": "adapters.rpent.native",
    "esi": "adapters.esi.native",
    "zetta": "adapters.zetta.native",
}


def _recorded_failure(record):
    return record["status"] == "failed" and record["usage_status"] == "recorded"


def close_robot_job(client, control):
    """Close and wait for a learning job started by the caller."""
    record = control.status()
    if record["status"] == "running":
        try:
            control.call("env.close")
        except RequestError as exc:
            # The worker can retire before the terminal job record is published.
            if exc.status not in {409, 503}:
                raise
    record = client.wait(control.job, timeout=120)
    if record["status"] == "succeeded" or (_recorded_failure(record) and not record.get("cleanup_error")):
        return record
    error = record.get("cleanup_error") or record.get("error", "")
    raise RuntimeError(f"robot job ended as {record['status']}: {error}")


class TrainingRobotJob:
    """Own the current control across explicit training resets."""

    def __init__(self, client, arguments):
        self.client = client
        self.arguments = arguments
        self.control = client.start_control(arguments, timeout=600)

    def reset(self):
        try:
            return self.control.call("env.reset")
        except RequestError as exc:
            if exc.status not in {409, 503}:
                raise
            record = self.control.status()
            if not _recorded_failure(record) or record.get("stop_reason") == "budget_exhausted":
                raise
        self.control = self.client.start_control(self.arguments, timeout=600)
        return self.control.call("env.reset")

    def close(self):
        return close_robot_job(self.client, self.control)


def launch_agent(run, *, cancel_event=None, complete_event=None, check=None, attempts=None):
    """Use one request/command path for exploration, validation and frozen-candidate trials."""
    config = run["config"]
    run = {**run, "frozen_resources": config.get("frozen_resources", {})}
    method = config["method"]
    if method.get("planner") == "claude_code":
        # Claude Code can act on tool blocks before the final message_stop event.
        run["context"] = {**run["context"], "complete_message": "1"}
    workspace = Path(run["workspace"])
    process = NativeAgentProcess(workspace.parent, sandbox=config.get("sandbox"),
                                 variables=method.get("variables"), python=method.get("python"))

    def command(manifest):
        root = Path(manifest["attempt_dir"])
        config_path = root / "config.json"
        write_json(config_path, {**config, "method": {
            key: value for key, value in method.items() if key != "variables"}})
        request = {"config": str(config_path), "workspace": str(workspace),
            "asp_prompt": AgentAsPolicyAdapter.episode_budget_prompt,
            "task": run["task"], "seed": run["seed"], "explore": run["explore"],
            "output_dir": str(root / "native"), "result_path": str(root / "native-result.json")}
        for key in ("evaluation", "robot_job"):
            if key in run:
                request[key] = run[key]
        write_json(root / "request.json", request)
        env = process.environment()
        env["PYTHONPATH"] = os.pathsep.join((process.execution.runtime_path, str(workspace), env.get("PYTHONPATH", "")))
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return {"command": [process.python, "-m", NATIVE_MODULES[method["name"]],
                            "--request", str(root / "request.json")],
                "cwd": str(workspace), "env": env, "write_paths": [str(workspace), str(root)]}

    attempt = process.execute(run, command, cancel_event=cancel_event, complete_event=complete_event,
                              check=check, attempts=attempts)
    if attempt["interrupted"] is not None:
        raise attempt["interrupted"]
    if attempt["status"]["state"] == "failed":
        raise RuntimeError(attempt["status"]["errors"][0]["error"])
    return attempt


class AgentAsPolicyAdapter(MethodAdapter):
    """Native agents own their workflow; the platform snapshots their workspace."""

    episode_budget_prompt = (
        "Plan within the episode's remaining control steps. "
        "One environment control step may command both arms together. A motion tool or policy chunk "
        "can use many steps. Check the remaining budget after each action before issuing another."
    )

    def run_agent(self, prepared, task, seed, *, explore, evaluation, phase):
        """Supply method scheduling inputs to the same launcher used by evaluation workers."""
        run = {**prepared["new_attempt"](task=task, seed=seed, phase=phase),
               "config": prepared["initial_config"], "workspace": str(prepared["native"]),
               "task": task, "seed": seed,
               "explore": explore, "evaluation": evaluation}
        attempt = launch_agent(run, cancel_event=prepared["cancel_event"],
            complete_event=prepared["complete_event"], attempts=prepared["attempts"])
        return attempt["status"]["state"]

    def propose(self, execution_request, *, version=None, summary="", candidate_id=None,
                url=None, prepared=None):
        """Register a candidate from the launcher or a native worker.

        The concrete method completes pending state updates before calling this.
        Retain candidate_id when retrying the same proposal.
        """
        identity = candidate_id or uuid4().hex
        candidate = {"type": "agent", "candidate_id": identity,
                     "version": version or identity, "summary": summary}
        if prepared is not None:
            return register_evaluation(self, prepared, candidate, execution_request)
        return call_evaluation(candidate, execution_request, url=url)

    def evaluation(self, candidate, execution_request, prepared):
        """Describe the frozen workspace and config needed to execute this agent."""
        root = prepared["output_dir"] / "candidates" / candidate["candidate_id"]
        options = {**execution_request.get("policy_options", {}),
                   "workspace": str(root / "workspace"), "config": str(root / "config.json")}
        return candidate, {**execution_request, "policy_options": options}
