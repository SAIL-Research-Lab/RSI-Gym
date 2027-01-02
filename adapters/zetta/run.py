"""Prepare native Zetta campaigns and submit their bundles to Gym."""
from hashlib import sha256
import json
import os
from pathlib import Path

from adapters.asp.run import AgentAsPolicyAdapter
from adapters.runtime.runners.base import NativeAgentProcess
from services.common.artifacts import write_json
from services.common.config import load_config
from services.common.experiment import source_revision
from .native import bundle_evaluation_request


class ZettaAdapter(AgentAsPolicyAdapter):
    def prepare(self, config, prepared):
        if config["sandbox"]["backend"] != "local":
            raise ValueError("Zetta currently requires local execution")
        if config["tasks"]["benchmark"] != "libero-pro":
            raise ValueError("Zetta currently requires LIBERO-Pro")
        super().prepare(config, prepared)
        method = prepared["initial_config"]["method"]
        if method.get("evaluation"):
            workspace = Path(method["source_root"])
            experiment = json.loads((workspace.parent / "experiment.json").read_text(encoding="utf-8"))
            previous = experiment["config"]
            method.update(bundle=str(workspace / "bundle.json"),
                          source_root=previous["method"]["source_root"])
            if previous.get("inherit_from") or previous["tasks"]["names"] != config["tasks"]["names"]:
                method["allow_missing_critic_features"] = True
        deployment = load_config(config.get("services_config", "configs/services.yaml"))
        method["vla_checkpoint"] = deployment["provider"]["pi05_libero_rlinf"]["checkpoint"]
        prepared["native"] = prepared["output_dir"] / "workspace"
        prepared["native"].mkdir(exist_ok=True)

    def execute(self, prepared):
        config = prepared["initial_config"]
        task, = prepared["tasks"]
        if existing := config["method"].get("bundle"):
            bundle = Path(existing).expanduser().resolve(strict=True)
            # Gym uses a stable registration ID; native Zetta checks its own bundle digest in eval.
            registered = self._publish(prepared, task, bundle, sha256(bundle.read_bytes()).hexdigest())
            return {"state": "completed", "native": {"evaluation": registered}}

        attempt = self._campaign(prepared, task)
        status = attempt["status"]
        result = {"state": status["state"], "execution": {"record": str(attempt["status_path"])}}
        if attempt["interrupted"] is not None:
            raise attempt["interrupted"]
        if status["state"] == "failed":
            raise RuntimeError(status["errors"][0]["error"])
        if status["state"] != "completed":
            return result
        output = attempt["output_dir"]
        status = json.loads((output / "campaign-result.json").read_text(encoding="utf-8"))
        campaign = Path(json.loads((output / "campaign.json").read_text(encoding="utf-8"))["root"])
        result["native"] = {"campaign": str(campaign)}
        if status["promotions"]:
            promotion = status["promotions"][-1]
            generation = promotion["generation"]
            bundle = campaign / "bundles" / f"generation-{generation:04d}.json"
            result["native"]["evaluation"] = self._publish(prepared, task, bundle, promotion["candidate_sha256"])
        return result

    def _campaign(self, prepared, task):
        config = prepared["initial_config"]
        method = config["method"]
        process = NativeAgentProcess(prepared["output_dir"], sandbox=config["sandbox"],
                                     python=method.get("python"), variables=method.get("variables"))
        previous_campaign = None
        for previous in prepared.get("previous_attempts", ()):
            previous_request = previous / "campaign.json"
            if not previous_request.is_file():
                continue
            campaign = Path(json.loads(previous_request.read_text(encoding="utf-8"))["root"]).resolve()
            if not campaign.is_relative_to(prepared["output_dir"] / "attempts"):
                raise ValueError("Zetta campaign must belong to this experiment")
            if (campaign / "state.json").is_file():
                receipt = json.loads((previous / "execution.json").read_text(encoding="utf-8"))
                if receipt["cleanup"]["backend"] != "confirmed" or (receipt.get("returncode") or 0) < 0:
                    raise ValueError("Zetta resume requires confirmed cleanup of the previous campaign worker")
                previous_campaign = campaign
                break
        attempt = prepared["new_attempt"](task=task, phase="train")

        def command(manifest):
            root = Path(manifest["attempt_dir"])
            request = root / "campaign.json"
            round_limits = ("same_seed_max_rounds", "heldout_max_rounds")
            method_config = {key: val for key, val in method.items()
                             if key not in ("variables", *round_limits)}
            training_config = {**config, "method": method_config, "tasks": {**config["tasks"], "seeds": {
                name: config["tasks"]["seeds"][name] for name in ("train", "validation")
            }}}
            if parent := config.get("inherit_from"):
                training_config["inherit_from"] = str(Path(parent).expanduser().resolve())
            if previous_campaign is not None:
                previous_request = json.loads((previous_campaign.parent / "campaign.json").read_text(encoding="utf-8"))
                previous_config = previous_request["config"]
                for key in round_limits:
                    previous_config["method"].pop(key, None)
                if (any(previous_config.get(key) != training_config.get(key)
                        for key in ("method", "tasks", "llm", "services", "inherit_from"))
                        or previous_config["provider"]["pi05_libero_rlinf"] != training_config["provider"]["pi05_libero_rlinf"]):
                    raise ValueError("Zetta resume requires the original rollout configuration")
            write_json(request, {"config": training_config, "task": task,
                                 "root": str(previous_campaign or root / "campaign"),
                                 "resume": previous_campaign is not None,
                                 "workspace": str(prepared["native"]),
                                 "revision": source_revision(process.execution.runtime_path),
                                 "result_path": str(root / "campaign-result.json")})
            env = process.environment()
            env["PYTHONPATH"] = os.pathsep.join((process.execution.runtime_path, env.get("PYTHONPATH", "")))
            return {"command": [process.python, "-m", "adapters.zetta.native", "--campaign", str(request)],
                    "cwd": str(root), "env": env}

        return process.execute(attempt, command, cancel_event=prepared["cancel_event"], attempts=prepared["attempts"])

    def _publish(self, prepared, task, bundle, candidate_id):
        request = bundle_evaluation_request(task, bundle, prepared["native"])
        return self.propose(request, candidate_id=candidate_id, prepared=prepared, summary="Zetta bundle")
