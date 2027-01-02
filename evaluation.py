"""Platform evaluation: submit method requests and collect artifacts by candidate."""
from collections import Counter
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
import shutil
import tempfile
from pathlib import Path
from threading import Thread
from uuid import uuid4
from urllib.parse import quote

from services.common.artifacts import write_json
from clients.http import HttpClient
from clients.robot import RobotClient
from services.common.config import safe_config
from services.common.execution_scope import TOKEN_HEADER, ExecutionDenied
from services.common.experiment import cancel_experiment
from services.common.telemetry import HEADER, parse_context


def call_evaluation(candidate, execution_request, *, url=None):
    """Submit a candidate through the platform callback, retaining its ID on retries."""
    candidate.setdefault("candidate_id", uuid4().hex)
    url = url or os.environ["PHYSICAL_RSI_EVALUATION_URL"]
    return HttpClient(url).request("", {"candidate": candidate, "request": execution_request})


def snapshot_workspace(prepared, candidate_id):
    """Copy a candidate's workspace and resolved configuration outside the live tree."""
    source = (prepared["output_dir"] / "workspace").resolve(strict=True)
    parent = prepared["output_dir"] / "candidates"
    parent.mkdir(exist_ok=True)
    destination = parent / candidate_id
    if not destination.resolve().is_relative_to(parent.resolve()):
        raise ValueError("candidate snapshot must stay inside the candidates directory")
    ignored = shutil.ignore_patterns(".git", ".venv*", "venv", "__pycache__",
        ".pytest_cache", ".mypy_cache", ".ruff_cache", ".cache", "*.egg-info",
        "logs", "media", ".env", ".env.*")

    with tempfile.TemporaryDirectory(prefix=".snapshot-", dir=parent) as temporary:
        staged = Path(temporary) / "candidate"
        # Keep outputs/: native methods also store candidate programs there.
        shutil.copytree(source, staged / "workspace", symlinks=True, ignore=ignored)
        write_json(staged / "config.json", safe_config(prepared["initial_config"]))
        staged.rename(destination)
    return destination


def publish(candidate, prepared):
    """Register an immutable workspace snapshot once per candidate identity."""
    method = prepared["method"]["name"]
    candidate = dict(candidate)
    candidate.setdefault("candidate_id", uuid4().hex)
    identity = candidate["candidate_id"]
    candidate["version"] = candidate.get("version") or identity
    key = (method, identity)
    if key in prepared["candidates"]:
        previous = prepared["candidates"][key]
        if any(previous.get(name) != candidate.get(name) for name in ("version", "type")):
            raise ValueError("candidate_id reused for a different candidate")
        return None
    entry = {**candidate, "method": method}
    snapshot = snapshot_workspace(prepared, identity)
    entry["snapshot"] = snapshot.relative_to(prepared["output_dir"]).as_posix()
    write_json(snapshot / "candidate.json", entry)
    prepared["candidates"][key] = entry
    return entry


def submit_baseline(adapter, prepared, execution_request, *, candidate_type):
    """Submit the initial policy for evaluation as v0."""
    candidate = {"type": candidate_type, "version": "v0",
                 "summary": "Evaluate the initial strategy from this workspace"}
    return register(adapter, prepared, candidate, execution_request)


def register(adapter, prepared, candidate, execution_request):
    """Register a candidate and submit its evaluation in the launcher process."""
    candidate = dict(candidate)
    candidate.setdefault("candidate_id", uuid4().hex)
    candidate, execution_request = adapter.evaluation(candidate, dict(execution_request), prepared)
    entry = publish(candidate, prepared)
    newly_registered = entry is not None
    if entry is None:
        key = (prepared["method"]["name"], candidate["candidate_id"])
        if key in prepared.get("resumed_candidates", ()):
            return {"registered": False, "candidate_id": candidate["candidate_id"]}
        entry = prepared["candidates"][key]
    if not entry.get("jobs") or any(not job.get("job_id") for job in entry["jobs"]):
        try:
            request = dict(execution_request)
            write_json(prepared["output_dir"] / entry["snapshot"] / "request.json", safe_config(request))
            submit(entry, request, prepared)
            entry.pop("submission_error", None)
        except Exception as exc:
            entry["submission_error"] = {"error_type": type(exc).__name__, "error": str(exc)}
            raise
        finally:
            prepared["write_result"]()
        if prepared["initial_config"]["method"].get("evaluation"):
            prepared["complete_event"].set()
    return {"registered": newly_registered, "candidate_id": entry["candidate_id"]}


@contextmanager
def callback_server(callback, *, authorize=None):
    """One launcher process owns candidate registration, including concurrent workers."""
    route = "/" + uuid4().hex

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != route:
                self.send_error(404)
                return
            try:
                if authorize is not None:
                    authorize(self.headers.get(TOKEN_HEADER), parse_context(self.headers.get(HEADER, "{}")))
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                result = callback(body["candidate"], body["request"])
                result = {key: result[key] for key in ("candidate_id", "registered") if key in result}
                content, status = json.dumps(result).encode(), 200
            except ExecutionDenied as exc:
                content, status = json.dumps({"detail": str(exc)}).encode(), 403
            except Exception as exc:
                content, status = json.dumps({"detail": str(exc)}).encode(), 500
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *args):
            pass

    # Local and Harbor's existing host network use the launcher's loopback.
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .1}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}{route}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def submit(entry, request, prepared):
    """Submit the reserved seed list as one robot job per candidate."""
    options = prepared["initial_config"].get("evaluation", {})
    workers, video = options.get("workers", 1), options.get("video", True)
    seeds = sorted(set(prepared["initial_config"]["tasks"]["seeds"]["eval"]))
    entry["task"] = {key: request[key] for key in ("benchmark", "suite", "task_name")}
    entry["expected_trials"] = len(seeds)
    entry.setdefault("jobs", [{"seeds": seeds, "job_id": None}])
    entry["output_dir"] = _output_directory(entry, prepared).relative_to(
        Path(prepared["output_dir"]).resolve()).as_posix()
    arguments = {**request, "workers": workers, "no_videos": not video}
    registration = prepared.get("robot_registration")
    if registration:
        arguments = registration.evaluation_arguments(arguments, entry["candidate_id"])
    for index, job in enumerate(entry["jobs"]):
        if job.get("job_id"):
            continue
        selected = {**arguments, "seeds": job["seeds"]}
        request_id = f"{entry['candidate_id']}:{index}"
        if registration:
            receipt = registration.submit_evaluation(selected, entry["candidate_id"], request_id)
        else:
            receipt = RobotClient(prepared["service_url"]).request("/v1/evaluations", {
                "arguments": selected, "context": {**prepared["context"], "candidate_id": entry["candidate_id"]},
                "request_id": request_id})
        job["job_id"] = receipt["job_id"]
        prepared["write_result"]()


def _output_directory(entry, prepared):
    """Group evaluations by task and short version name with a candidate suffix."""
    root = Path(prepared["output_dir"]).resolve() / "evaluation"
    task = entry["task"]
    task_name = f"{task['benchmark']}__{task['suite']}__{task['task_name']}"
    version = f"{Path(entry['version']).name}-{entry['candidate_id'][:8]}"
    destination = (root / task_name / version).resolve()
    if not destination.is_relative_to(root):
        raise ValueError("evaluation version directory escapes the experiment")
    return destination


def _valid_outcome(trial, verdict):
    """Keep task failures and policy time limits. Infrastructure errors have no score."""
    reason = verdict.get("termination_reason")
    return (isinstance(verdict.get("task_success"), bool)
            and reason not in {"reset_timeout", "harness_error"}
            and (trial["state"] == "completed" or
                 (trial["state"] == "failed" and not trial.get("error")
                  and reason in {"policy_error", "program_error", "task_succeeded", "time_limit", "step_limit"})))


def _score(trials, outcomes, expected):
    """Only score one valid outcome per assigned seed, regardless of its source."""
    if len(trials) != len(expected) or sorted(trial["seed"] for trial, _ in outcomes) != expected:
        return None
    passes = sum(trial["state"] == "completed" and verdict["task_success"]
                 for trial, verdict in outcomes)
    return {"successful_trials": passes, "evaluated_trials": len(outcomes),
            "success_rate": passes / len(outcomes)}


def resume_missing_seeds(prepared):
    """Keep verified outcomes and submit only missing seeds against the frozen candidate."""
    expected = sorted(set(prepared["initial_config"]["tasks"]["seeds"]["eval"]))
    for key, entry in prepared["candidates"].items():
        if key not in prepared["resumed_candidates"]:
            continue
        root = _output_directory(entry, prepared)
        trials = entry.get("trials", [])
        counts = Counter(trial["seed"] for trial in trials)
        missing = set(expected)
        retained = []
        for trial in trials:
            seed = trial["seed"]
            # Never choose between conflicting records by their order on disk.
            if seed not in missing or counts[seed] != 1 or not trial.get("outcome"):
                continue
            path = (root / trial["outcome"]).resolve()
            if not path.is_relative_to(root):
                raise ValueError("trial outcome escapes the evaluation directory")
            try:
                verdict = json.loads(path.read_text(encoding="utf-8"))
                run = json.loads(path.with_name("run.json").read_text(encoding="utf-8"))
            except (FileNotFoundError, json.JSONDecodeError):
                continue
            if (run.get("seed") == seed and verdict.get("seed", seed) == seed
                    and all(run.get(k) == v for k, v in entry["task"].items())
                    and _valid_outcome(trial, verdict)):
                missing.remove(seed)
                retained.append((trial, verdict))
        entry["trials"] = sorted((trial for trial, _ in retained), key=lambda trial: trial["seed"])
        entry["evaluated_trials"] = len(retained)
        metrics = _score(entry["trials"], retained, expected)
        if metrics is not None:
            entry.update(state="succeeded", metrics={**entry.get("metrics", {}), **metrics})
            continue
        candidate = entry["candidate_id"]
        snapshot = prepared["output_dir"] / "candidates" / candidate
        request = json.loads((snapshot / "request.json").read_text(encoding="utf-8"))
        prepared["resumed_candidates"].remove(key)
        entry.pop("metrics", None)
        entry["state"] = "incomplete"
        entry["jobs"] = [job for job in entry.get("jobs", ()) if job.get("job_id")]
        prepared.setdefault("retained_evaluations", {})[candidate] = len(entry["jobs"]), retained
        entry["jobs"].append({"seeds": sorted(missing), "job_id": None})
        submit(entry, request, prepared)


def collect(entries, prepared, *, cancel_event=None, wait_for_jobs=True):
    """Archive and score grouped jobs; interrupted experiments are cancelled by the platform."""
    entries = [entry for entry in entries if entry.get("jobs")]
    if not entries:
        return []
    client = (prepared["robot_registration"].client if prepared.get("robot_registration")
              else RobotClient(prepared["service_url"]))
    errors = []
    for entry in entries:
        first, retained = prepared.get("retained_evaluations", {}).get(entry["candidate_id"], (0, []))
        outcomes = list(retained)
        trials = [trial for trial, _ in retained]
        states = []
        artifacts_saved = True
        entry.pop("metrics", None)
        entry.pop("error", None)
        entry.pop("collection_error", None)
        for index, group in enumerate(entry["jobs"][first:], first):
            if not group.get("job_id"):
                states.append(None)
                artifacts_saved = False
                continue
            state = None
            try:
                job_id = group["job_id"]
                if wait_for_jobs:
                    job = client.wait(group, cancel_event=cancel_event)
                else:
                    job = client.wait(group, timeout=120)
                state = job["status"]
                directory = Path() if "batches" in job and len(entry["jobs"]) == 1 else Path(f"group-{index:04d}")
                destination = _output_directory(entry, prepared) / directory
                client.artifacts(job_id, destination, job["output_dir"], videos_only=True)
                for trial in (job.get("result") or {}).get("trials", []):
                    outcome = trial.get("outcome")
                    trials.append({**trial, "job_id": job_id,
                        "outcome": (directory / outcome).as_posix() if outcome else None})
                    if outcome:
                        with client.open(f"/v1/jobs/{job_id}/files/" + quote(outcome, safe="/")) as response:
                            verdict = json.load(response)
                            if _valid_outcome(trial, verdict):
                                outcomes.append((trials[-1], verdict))
                if job.get("error"):
                    entry["error"] = job["error"]
            except (KeyboardInterrupt, InterruptedError):
                if wait_for_jobs:
                    cancel_experiment(prepared)
                    collect(entries, prepared, wait_for_jobs=False)
                raise
            except Exception as exc:
                artifacts_saved = False
                entry["collection_error"] = {"error_type": type(exc).__name__, "error": str(exc)}
                errors.append(exc)
            finally:
                states.append(state)
        entry["state"] = ("cancelled" if "cancelled" in states else
                          "succeeded" if all(state == "succeeded" for state in states) else "failed")
        entry["artifacts_saved"] = artifacts_saved
        evaluated = len(outcomes)
        entry.update(evaluated_trials=evaluated, usage_status="unmeasured",
                     trials=sorted(trials, key=lambda trial: trial["seed"]))
        if entry["state"] == "cancelled" and not wait_for_jobs:
            continue
        expected = sorted(set(prepared["initial_config"]["tasks"]["seeds"]["eval"]))
        positions = {seed: index for index, seed in enumerate(expected)}
        for trial in trials:
            trial["index"] = positions.get(trial["seed"])
        metrics = _score(trials, outcomes, expected) if entry["state"] == "succeeded" else None
        if metrics is None:
            entry["state"] = "incomplete"
            errors.append(RuntimeError(
                f"candidate {entry['candidate_id']} has {evaluated}/{len(expected)} valid trials"))
        else:
            entry["metrics"] = metrics
    return errors


def main(argv=None):
    """Evaluate each task's initial policy using an existing workspace."""
    import argparse

    from main import run
    from services.common.experiment import new_output_directory
    from services.common.artifacts import write_json
    from services.common.config import experiment_config, load_config

    parser = argparse.ArgumentParser(description="Evaluate v0 from an existing method workspace")
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--config", default="configs/aspire.yaml")
    parser.add_argument("--services-config", default="configs/services.yaml")
    parser.add_argument("--execution", choices=("harbor", "local"))
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("--output-dir", help="Override output_dir in the method configuration")
    outputs.add_argument("--resume-dir", type=Path, help="Resume an existing frozen-candidate evaluation")
    args = parser.parse_args(argv)
    config = experiment_config(load_config(args.config), load_config(args.services_config), execution=args.execution)
    config["services_config"] = str(Path(args.services_config).resolve())
    config["method"].update(source_root=str(Path(args.workspace).resolve()), evaluation=True)
    config.pop("inherit_from", None)
    output = (args.resume_dir.resolve(strict=True) if args.resume_dir else
              new_output_directory(args.output_dir or config.get("output_dir") or "runs/evaluation"))
    names = config["tasks"]["names"]
    results = []
    for name in names:
        task_output = output if len(names) == 1 else output / name
        task_config = {**config, "output_dir": str(task_output),
                       "tasks": {**config["tasks"], "names": [name]}}
        resume = bool(args.resume_dir) and (len(names) == 1 or task_output.exists())
        results.append(run(task_config, task_output, resume=resume))
    result = results[0]
    if len(names) > 1:
        result = {"state": "completed" if all(item["state"] == "completed" for item in results) else "failed",
                  "evaluations": [entry for item in results for entry in item["evaluations"]]}
        write_json(output / "result.json", result)
    print("state:", result["state"])
    for entry in result["evaluations"]:
        print("evaluation:", entry["version"], entry.get("state", "registered"), entry.get("metrics", {}))
    print("result:", (output / "result.json").resolve())
    return int(result["state"] != "completed")


if __name__ == "__main__":
    raise SystemExit(main())
