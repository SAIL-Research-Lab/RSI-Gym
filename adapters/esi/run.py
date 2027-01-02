"""Schedule ESI collection, native data preparation and checkpoint publication."""
import json
import os
from pathlib import Path
import subprocess

from adapters.asp.run import AgentAsPolicyAdapter
from adapters.runtime.runners.base import NativeAgentProcess
from clients.train import TrainClient
from execution import LocalExecution, resolve_python
from services.common.artifacts import write_json
from services.common.config import load_config
from services.common.experiment import prepare_experiment
from .data import checkpoint_identity
from .native import CODEX_TIMEOUT_EXIT_CODE, control_arguments


def _with_policy(prepared, checkpoint, route):
    config = prepared["initial_config"]
    policy = {**checkpoint, "route": route}
    return {**prepared, "initial_config": {**config, "method": {**config["method"], "policy": policy}}}


# TODO Move OpenPI memory reservations and startup locks into the platform GPU
# scheduler, reusing its inventory and accounting for training and simulator peaks.
# TODO Share model routing and transport handling with the LLM gateway. Keep
# teacher decisions and annotation settings that determine the run ID in ESI.
# TODO Handle missing decision IDs and invalid modes in GymEpisode.execute so
# the teacher can retry before any action runs, without a CheckedEpisode wrapper.
class ESIAdapter(AgentAsPolicyAdapter):
    def prepare(self, config, prepared):
        super().prepare(config, prepared)
        method = prepared["method"]
        source = Path(method.get("source_root", "physical-rsi/ESI")).resolve()
        _, revision = prepare_experiment(prepared, source)
        prepared["native"] = prepared["output_dir"] / "workspace"
        prepared["initial_config"]["method"] = method
        prepared["experiment_record"].update(source_revision=revision, tasks=prepared["tasks"])
        if method.get("command_batches") is not None:
            return

        deployment = load_config(config.get("services_config", "configs/services.yaml"))
        train = deployment["train"]
        task = prepared["tasks"][0]
        repository = Path(__file__).resolve().parents[2]
        benchmark_file = repository / "configs" / "benchmarks" / f"{task['benchmark']}.yaml"
        vla = load_config(benchmark_file)["vla"]
        provider = deployment["provider"][vla["provider"]]
        local = LocalExecution()
        method["vla"] = vla
        method["vla_python"] = resolve_python(provider["python"], local)
        method["vla_gpu"] = provider["gpu"]
        runtime = vla["runtime"]
        backend = "rlinf_torch" if runtime == "rlinf" else runtime
        options = config.get("train", {}).get(backend, {})
        checkpoint_path = options["checkpoint"] if "checkpoint" in options else provider["checkpoint"]
        checkpoint = Path(checkpoint_path).expanduser().resolve()
        if runtime == "rlinf":
            env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "JAX_PLATFORMS": "cpu",
                   "PYTHONPATH": os.pathsep.join((str(prepared["native"]), str(repository / "physical-rsi/RPent"),
                                                  os.environ.get("PYTHONPATH", "")))}
            method["policy"] = json.loads(subprocess.check_output(
                [method["vla_python"], "-m", "data_processing.training.rlinf", "inspect",
                 "--checkpoint", str(checkpoint), "--embodiment", task["embodiment"]],
                cwd=prepared["native"], env=env, text=True))
        elif runtime == "openpi":
            openpi = train["openpi"]
            method["openpi_source"] = str(Path(openpi["source"]).expanduser().resolve())
            method["openpi_python"] = resolve_python(openpi["python"], local)
            method["policy"] = checkpoint_identity(prepared["native"], checkpoint)
        else:
            raise ValueError(f"Unsupported ESI VLA runtime: {vla['runtime']}")
        prepared["train_url"] = config["services"].get("train") or f"http://127.0.0.1:{train.get('port', 8300)}"
        method["policy"]["route"] = method.get("evaluation_route", "subtask_feedforward_v1")

    def evaluation(self, candidate, execution_request, prepared):
        candidate, request = super().evaluation(candidate, execution_request, prepared)
        return {**candidate, "policy": prepared["initial_config"]["method"]["policy"]}, request

    def _finalize(self, prepared, result):
        """Read method-side metrics from each archived policy attempt."""
        resumed = prepared.get("resumed_candidates", ())
        for key, entry in prepared["candidates"].items():
            if key in resumed or not entry.get("artifacts_saved") or "metrics" not in entry:
                continue
            directory = prepared["output_dir"] / entry["output_dir"]
            rows = []
            for trial in entry["trials"]:
                path = directory / trial["outcome"]
                attempt = next(parent for parent in path.parents if parent.parent.name == "trials")
                native_result = attempt / "native-result.json"
                if native_result.is_file():
                    metrics = json.loads(native_result.read_text(encoding="utf-8"))["metrics"]
                    if metrics is not None:
                        outcome = json.loads(path.read_text(encoding="utf-8"))
                        rows.append((metrics, outcome["steps_executed"]))

            scores = [row["native_score"] for row, _ in rows if row["native_score"] is not None]
            total = sum(steps for _, steps in rows)
            teacher = sum(row["teacher_steps"] for row, _ in rows)
            entry["metrics"].update(
                native_score=sum(scores) / len(scores) if scores else None,
                native_scored_trials=len(scores),
                teacher_steps=teacher,
                mean_teacher_steps=teacher / len(rows) if rows else None,
                teacher_step_share=teacher / total if total else None,
                interventions=sum(row["interventions"] for row, _ in rows),
            )

    def execute(self, prepared):
        method = prepared["method"]
        task = prepared["tasks"][0]
        root = prepared["output_dir"]
        cancel_event = prepared["cancel_event"]
        if method.get("command_batches") is not None:
            for seed in self._task_seeds(prepared)["train"]:
                if cancel_event is not None and cancel_event.is_set():
                    return {"state": "cancelled"}
                state = self.run_agent(prepared, task, seed, explore=True, evaluation=None, phase="collect")
                if state == "cancelled":
                    return {"state": "cancelled"}
            return {"state": "completed"}

        evaluate = method.get("evaluation") or method.get("mode") == "evaluate"
        vla = method["vla"]
        checkpoint = method["policy"]
        evaluation_route = checkpoint["route"]
        experiment_id = prepared["experiment_record"]["experiment_id"]

        def publish(version, checkpoint, *, wait=False):
            request = {**control_arguments(task, vla=vla), "executor": "asp",
                       "policy_options": {"task": task}}
            receipt = self.propose(request, version=version, candidate_id=f"esi-{version}",
                                   prepared=_with_policy(prepared, checkpoint, evaluation_route))
            key = (method["name"], receipt["candidate_id"])
            if wait and key not in prepared.get("resumed_candidates", ()):
                first, _ = prepared.get("retained_evaluations", {}).get(receipt["candidate_id"], (0, []))
                for job in prepared["candidates"][key]["jobs"][first:]:
                    prepared["robot_client"].wait(job, cancel_event=cancel_event)

        # TODO Reuse submit_baseline while preserving the initial checkpoint
        # and the stable esi-v0 candidate ID used to resume evaluations.
        if evaluate or method.get("evaluate_v0"):
            publish("v0", checkpoint)
        if evaluate:
            return {"state": "completed"}

        service = TrainClient(prepared["train_url"])
        previous_indexes = []
        history = []
        rounds = method.get("rounds", 3)
        for number in range(1, rounds + 1):
            directory = root / "esi" / f"round{number}"
            directory.mkdir(parents=True, exist_ok=True)
            dataset_path = directory / "dataset.json"
            try:
                if cancel_event is not None and cancel_event.is_set():
                    return {"state": "cancelled"}
                if not dataset_path.is_file():
                    self.collect_round(prepared, task, checkpoint, directory, number, previous_indexes)
                dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
                index_manifest = json.loads((Path(dataset["index"]) / "manifest.json").read_text(encoding="utf-8"))
                arguments = {"index": dataset["index"], "norm": dataset["norm"],
                             "index_sha256": index_manifest["files_sha256"]["index.sqlite"],
                             "recipe": method.get("training_recipe", {}),
                             "base_checkpoint": checkpoint["checkpoint"],
                             "rounds": [f"round{i}" for i in range(1, number + 1)],
                             "runtime": vla["runtime"]}
                if vla["runtime"] == "rlinf":
                    arguments.update(embodiment=checkpoint["embodiment"], norm_stats=checkpoint["norm_stats"])
                run_id = service.submit(experiment_id, f"esi-round{number}", arguments)
                try:
                    write_json(directory / "training.json", {"run_id": run_id, "arguments": arguments})
                except (OSError, KeyboardInterrupt):
                    service.cancel(run_id)
                    raise
                checkpoint = service.wait(run_id, cancel_event)
                record = {"round": number, "run_id": run_id, **checkpoint,
                          "base_checkpoint": arguments["base_checkpoint"], "index": dataset["index"],
                          "index_sha256": arguments["index_sha256"]}
                write_json(directory / "result.json", record)
                history.append(record)
                previous_indexes.append(dataset["round_index"])
                write_json(root / "esi-rounds.json", history)
                # Finish the candidate before starting the next collection or training round.
                publish(f"v{number}", checkpoint, wait=number < rounds)
            except InterruptedError:
                if cancel_event is not None and cancel_event.is_set():
                    return {"state": "cancelled"}
                raise
        return {"state": "completed", "execution": {"record": str(root / "esi-rounds.json")}}

    def collect_round(self, prepared, task, checkpoint, directory, number, previous_indexes):
        method = prepared["method"]
        receipts = directory / "archives.json"
        archives = json.loads(receipts.read_text(encoding="utf-8")) if receipts.is_file() else {}
        seeds = self._task_seeds(prepared)["train"]
        if method.get("rollouts_per_round") is not None:
            seeds = seeds[:method["rollouts_per_round"]]
        route = "auto_infer_v1" if number == 1 else "subtask_feedforward_v1"
        rollout_prepared = _with_policy(prepared, checkpoint, route)
        attempts = prepared["attempts"]
        cancel_event = prepared["cancel_event"]
        for seed in seeds:
            if str(seed) in archives:
                continue
            for retry in (False, True):
                attempt_count = len(attempts)
                try:
                    state = self.run_agent(rollout_prepared, task, seed, explore=True, evaluation=None, phase="train")
                except RuntimeError:
                    if len(attempts) == attempt_count:
                        raise
                    attempt = attempts[-1]
                    status = attempt["status"]
                    if (status["returncode"] != CODEX_TIMEOUT_EXIT_CODE
                            or status["cleanup"]["backend"] != "confirmed"):
                        raise
                    status["stop_reason"] = "codex_turn_timeout"
                    write_json(attempt["status_path"], status)
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("ESI collection cancelled") from None
                    if retry:
                        raise
                else:
                    break
            if state == "cancelled":
                raise InterruptedError("ESI collection cancelled")
            output = attempts[-1]["output_dir"]
            native = json.loads((output / "native-result.json").read_text(encoding="utf-8"))
            archives[str(seed)] = native["archive"]
            write_json(receipts, archives)

        # The dataset contains shared absolute paths and is prepared on the launcher host.
        config = prepared["initial_config"]
        local_agent = config.get("sandbox", {}).get("backend", "local") == "local"
        data_python = method.get("data_python", method.get("python") if local_agent else None)
        process = NativeAgentProcess(prepared["output_dir"], python=data_python)
        attempt = prepared["new_attempt"](phase="esi-data", round=number)
        request = directory / "data-request.json"
        vla = method["vla"]
        write_json(request, {"workspace": str(prepared["native"]), "root": str(directory),
            "observation": vla["observation"], "runtime": vla["runtime"],
            "policy": checkpoint,
            "method": {key: method[key] for key in ("openpi_source", "openpi_python", "annotation_workers")
                       if key in method},
            "llm": config["llm"], "round": number, "archives": list(archives.values()),
            "previous_indexes": previous_indexes, "base_checkpoint": checkpoint["checkpoint"],
            "policy_version": checkpoint["checkpoint_sha256"]})

        def command(_manifest):
            env = process.environment()
            env["PYTHONPATH"] = os.pathsep.join((process.execution.runtime_path, env.get("PYTHONPATH", "")))
            return {"command": [process.python, "-u", "-m", "adapters.esi.data", "--request", str(request)],
                    "cwd": str(prepared["native"]), "env": env}

        result = process.execute(attempt, command, cancel_event=prepared["cancel_event"], attempts=prepared["attempts"])
        if result["interrupted"]:
            raise result["interrupted"]
        if result["status"]["state"] == "cancelled":
            raise InterruptedError("ESI data processing cancelled")
        if result["status"]["state"] == "failed":
            raise RuntimeError(result["status"]["errors"][0]["error"])
