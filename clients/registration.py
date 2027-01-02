"""Host-side experiment registration; credentials never enter executor contracts."""
from copy import deepcopy
import json
from pathlib import Path

from services.common.execution_scope import ExecutionScopes, ExecutionDenied, TOKEN_ENV, check_context


class RobotRegistration:
    def __init__(self, client, experiment_id, context, tasks, budget, *, output_dir=None):
        self.scopes = ExecutionScopes()
        self.tokens = []
        self.context = dict(context)
        if context.get("experiment_id") != experiment_id:
            raise ValueError("experiment context mismatch")
        self.tasks = [{"benchmark": tasks["benchmark"], "suite": name.rsplit("/", 1)[0],
                       "task_name": name.rsplit("/", 1)[1]} for name in tasks["names"]]
        self.seeds = tasks["seeds"]
        client.request("/v1/experiments", {"experiment_id": experiment_id, "tasks": tasks,
                       **({"output_dir": str(output_dir)} if output_dir is not None else {}),
                       **({"budget": budget} if budget is not None else {})})
        # Same-host services already share this database. Methods only receive the train token.
        self.scopes.register_policy(experiment_id, tasks)
        self.train_token = self._issue("train", [*self.seeds["train"], *self.seeds["validation"]])
        self.evaluation_token = self._issue("evaluation", self.seeds["eval"])
        self.client = type(client)(client.url, artifacts=client.artifact_mode,
                                   execution_token=self.evaluation_token)
        self.shared_root = None
        if client.artifact_mode == "share":
            training = type(client)(client.url, artifacts=client.artifact_mode, execution_token=self.train_token)
            try:
                self.shared_root = training.request("/v1/artifacts/root")["path"]
            except Exception:
                self.close()
                raise

    def _issue(self, phase, seeds, *, candidate_id=None):
        token = self.scopes.issue({**self.context, **({"candidate_id": candidate_id} if candidate_id else {})},
            phase=phase, tasks=self.tasks, seeds=seeds, trial_id="active" if candidate_id else None)
        self.tokens.append(token)
        return token

    def training_config(self, config):
        config = deepcopy(config)
        variables = config["method"].setdefault("variables", {})
        variables[TOKEN_ENV] = self.train_token
        variables["PHYSICAL_RSI_ARTIFACTS"] = self.client.artifact_mode
        if self.shared_root:
            variables["PHYSICAL_RSI_SHARED_ARTIFACT_ROOT"] = self.shared_root
        else:
            variables.pop("PHYSICAL_RSI_SHARED_ARTIFACT_ROOT", None)
        return config

    def evaluation_arguments(self, arguments, candidate_id):
        arguments = deepcopy(arguments)
        options = arguments.get("policy_options")
        if options and "config" in options:
            source = Path(options["config"])
            config = json.loads(source.read_text(encoding="utf-8"))
            variables = config["method"].setdefault("variables", {})
            variables["PHYSICAL_RSI_ARTIFACTS"] = "download"
            variables.pop("PHYSICAL_RSI_SHARED_ARTIFACT_ROOT", None)
            variables[TOKEN_ENV] = self._issue(
                "evaluation", self.seeds["eval"], candidate_id=candidate_id)
            target = source.with_name("evaluation-config.json")
            target.write_text(json.dumps(config), encoding="utf-8")
            options["config"] = str(target)
        return arguments

    def authorize_callback(self, token, context):
        scope = self.scopes.resolve(token)
        check_context(scope, context)
        if scope["phase"] != "train" or scope["context"] != self.context:
            raise ExecutionDenied("candidate registration requires this experiment's training credential")

    def submit_evaluation(self, arguments, candidate_id, request_id):
        client = type(self.client)(self.client.url, artifacts=self.client.artifact_mode,
            execution_token=self._issue("evaluation", arguments["seeds"]))
        return client.request("/v1/evaluations", {"arguments": arguments,
            "context": {**self.context, "candidate_id": candidate_id}, "request_id": request_id})

    def cancel_experiment(self):
        return self.client.request(f"/v1/experiments/{self.context['experiment_id']}/cancel", {})

    def resume_experiment(self):
        return self.client.request(f"/v1/experiments/{self.context['experiment_id']}/resume", {})

    def close(self):
        for token in self.tokens:
            self.scopes.revoke(token)
