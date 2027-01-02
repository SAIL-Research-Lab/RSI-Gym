"""Public CLI and experiment orchestration over shared platform helpers."""
import argparse
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from threading import Event

from adapters.aspire.run import ASPIREAdapter
from adapters.embodiedevo.run import EmbodiedEvoAdapter
from adapters.esi.run import ESIAdapter
from adapters.harnesspai.run import HarnessPAIAdapter
from adapters.reweave.run import ReWeaveAdapter
from adapters.rpent.run import RPentAdapter
from adapters.zetta.run import ZettaAdapter
from adapters.runtime.monitor import Dashboard
from clients.robot import RobotClient
from services.common.artifacts import write_json
from services.common.config import load_config, load_task_config, experiment_config, safe_config
from services.common.experiment import (
    cancel_experiment, cleanup_jobs, initialize_experiment, initialize_run, load_resume, merge_result,
    new_attempt, new_output_directory, record_error, workspace_lock, write_result,
)
from services.common.telemetry import Span, utc_now
import evaluation as platform_evaluation


METHODS = {"aspire": ASPIREAdapter, "rpent": RPentAdapter, "harnesspai": HarnessPAIAdapter,
           "esi": ESIAdapter, "embodiedevo": EmbodiedEvoAdapter, "zetta": ZettaAdapter,
           "reweave": ReWeaveAdapter}


def finalize(adapter, prepared, result):
    """Preserve each method's native finalization order around platform job cleanup."""
    if adapter.finalize_before_cleanup:
        try:
            adapter._finalize(prepared, result)
        finally:
            cleanup_jobs(prepared, result)
    else:
        try:
            cleanup_jobs(prepared, result)
        finally:
            adapter._finalize(prepared, result)


def run(config, output_dir, *, cancel_event=None, resume=False):
    name = config["method"]["name"]
    if name not in METHODS:
        raise ValueError("unknown method: " + name)
    config = load_task_config(config)
    return run_experiment(METHODS[name](), config, output_dir, cancel_event=cancel_event, resume=resume)


def run_experiment(adapter, config, output_dir, *, cancel_event=None, resume=False):
    """Own identities, credentials and records around the existing method hooks."""
    with workspace_lock(output_dir), ExitStack() as resources:
        output_dir = Path(output_dir).resolve()
        experiment_path = output_dir / "experiment.json"
        prepared = {"output_dir": output_dir, "initial_config": dict(config),
                    "cancel_event": cancel_event, "complete_event": Event(), "attempts": []}
        if resume:
            experiment, candidates = load_resume(output_dir, config)
            prepared.update(resume=True, resumed_candidates=set(candidates))
        else:
            experiment, candidates = initialize_experiment(config), {}
            write_json(experiment_path, experiment)
        prepared["experiment_record"] = experiment
        result = {"experiment_id": experiment["experiment_id"], "workspace_id": experiment["workspace_id"],
                  "state": "running", "execution": {}, "metrics": {}, "artifacts": [],
                  "usage": {}, "errors": [], "native": {}}
        prepared.update(candidates=candidates, new_attempt=partial(new_attempt, prepared),
                        write_result=partial(write_result, prepared), merge_result=partial(merge_result, result))
        interrupted = None
        started = not resume
        try:
            initialize_run(config, prepared)
            robot = RobotClient(config["services"]["robot"], artifacts=config.get("artifacts", "download"))
            if resume:
                # Check the existing ledger before registration can create a new one.
                with Span("experiment.resume", context=prepared["context"]):
                    robot.request("/v1/resources")
            registration = prepared["robot_registration"] = robot.register_experiment(
                experiment_id=experiment["experiment_id"], context=prepared["context"],
                tasks=config["tasks"], budget=config.get("budget"), output_dir=output_dir)
            resources.callback(registration.close)
            if resume:
                registration.resume_experiment()
                started = True
            prepared["robot_client"] = registration.client
            config = registration.training_config(config)
            prepared["initial_config"] = dict(config)
            prepared["method"] = dict(config["method"])
            adapter.prepare(config, prepared)
            experiment["config"] = safe_config(prepared["initial_config"])
            write_json(output_dir / "experiment.json", experiment)
            if resume:
                platform_evaluation.resume_missing_seeds(prepared)
            if resume and config["method"].get("evaluation") and candidates:
                # Re-evaluate the frozen candidate, without publishing a second
                # snapshot of a possibly changed workspace.
                execution = {"state": "completed"}
            else:
                with platform_evaluation.callback_server(
                        partial(platform_evaluation.register, adapter, prepared),
                        authorize=registration.authorize_callback) as url:
                    prepared["evaluation_url"] = url
                    execution = adapter.execute(prepared)
            merge_result(result, execution)
            result["state"] = execution.get("state", "completed")
            if cancel_event is not None and cancel_event.is_set():
                result["state"] = "cancelled"
        except (Exception, KeyboardInterrupt) as exc:
            if not started:
                raise
            record_error(result, exc)
            if isinstance(exc, KeyboardInterrupt):
                interrupted = exc
        finally:
            if started:
                resumed = prepared.get("resumed_candidates", ())
                entries = [entry for key, entry in prepared["candidates"].items() if key not in resumed]
                operations = []
                if result["state"] != "completed":
                    operations.append(partial(cancel_experiment, prepared))
                operations.extend((
                    partial(platform_evaluation.collect, entries, prepared,
                            cancel_event=cancel_event, wait_for_jobs=result["state"] == "completed"),
                    partial(finalize, adapter, prepared, result),
                ))
                for operation in operations:
                    try:
                        for error in operation() or ():
                            record_error(result, error)
                    except (Exception, KeyboardInterrupt) as exc:
                        record_error(result, exc)
                        if isinstance(exc, KeyboardInterrupt):
                            interrupted = exc
                if cancel_event is not None and cancel_event.is_set():
                    result["state"] = "cancelled"
                if result["errors"] and result["state"] != "cancelled":
                    result["state"] = "failed"
                experiment.update(state=result["state"], finished_at=utc_now())
                write_json(experiment_path, experiment)
                report = write_result(prepared, result["state"],
                    execution=result["execution"].get("record"), errors=result["errors"])
        if interrupted is not None:
            raise interrupted
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run a native robotics method over RSIGym services")
    parser.add_argument("--method", choices=tuple(METHODS), help="Select configs/<method>.yaml")
    parser.add_argument("--config", help="Experiment settings (defaults to the selected method or ASPIRE)")
    parser.add_argument("--services-config", default="configs/services.yaml", help="Deployment settings")
    parser.add_argument("--execution", choices=("harbor", "local"), help="Override native Agent execution backend")
    directory = parser.add_mutually_exclusive_group()
    directory.add_argument("--output-dir")
    directory.add_argument("--resume-dir", help="Continue an existing experiment in its original directory")
    parser.add_argument("--no-panel", action="store_true", help="Print events without a live terminal panel")
    args = parser.parse_args(argv)
    experiment = load_config(args.config or f"configs/{args.method or 'aspire'}.yaml")
    config = experiment_config(experiment, load_config(args.services_config), execution=args.execution)
    config["services_config"] = str(Path(args.services_config).resolve())
    requested = Path(args.resume_dir or args.output_dir or config.get("output_dir", "runs/experiment"))
    output = requested if args.resume_dir else new_output_directory(requested)
    if output != requested:
        print(f"实验目录已存在，创建：{output}", flush=True)
    config = {**config, "output_dir": str(output)}
    print(f"实验目录：{output.resolve()}", flush=True)
    with workspace_lock(output), Dashboard(output, config, panel=not args.no_panel):
        result = run(config, output, resume=bool(args.resume_dir))
    print("state:", result["state"])
    for entry in result["evaluations"]:
        print("evaluation:", entry["version"], entry.get("state", "registered"), entry.get("metrics", {}))
    print("result:", (output / "result.json").resolve())
    return int(result["state"] != "completed")


if __name__ == "__main__":
    raise SystemExit(main())
