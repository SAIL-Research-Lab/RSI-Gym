"""RSIGym-style robot jobs: native requests in, native results and artifacts out."""
import argparse
import json
import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response, Query
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from services.common.config import load_config
from services.common.budget import Budget, resource_routes
from services.common.manager import JobManager
from services.common.scheduler import Scheduler
from services.common.gpu import gpu_inventory
from services.common.telemetry import HEADER, parse_context
from services.common.artifacts import ArtifactChanged, CHUNK_BYTES
from clients.http import HttpClient, RequestError
from clients.robot import TERMINAL_JOB_STATES, job_feedback
from .backends import BENCHMARKS
from .job import RobotJobRunner, job_progress
from .slot import SlotPool
from services.common.execution_scope import (
    ExecutionScopes, ExecutionDenied, TOKEN_HEADER, check_context, authorize_execution, authorize_job,
)


class Execution(BaseModel):
    arguments: dict = Field(default_factory=dict)
    context: dict = Field(default_factory=dict)
    request_id: str | None = None


def _log_access(record):
    """Suppress expected readiness polling in Uvicorn's access log."""
    args = record.args
    return not (
        isinstance(args, tuple) and len(args) == 5
        and args[1] == "GET"
        and str(args[2]).partition("?")[0] == "/health"
        and args[4] == 503
    )


def create_app(root, *, runner, scheduler, budget):
    jobs = JobManager(Path(root) / "jobs", runner, scheduler, budget)
    slots = SlotPool(Path(root), jobs)
    if slots.slots:
        runner.slots = slots.slots

    @asynccontextmanager
    async def lifespan(app):
        access_log = logging.getLogger("uvicorn.access")
        access_log.addFilter(_log_access)
        try:
            slots.start()
            yield
        finally:
            access_log.removeFilter(_log_access)
            try:
                jobs.close()
            finally:
                slots.close()

    app = FastAPI(title="robot-server", lifespan=lifespan)
    app.state.jobs = jobs
    app.state.budget = budget
    scopes = ExecutionScopes(budget.database)

    @app.exception_handler(ExecutionDenied)
    async def denied(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=403)

    def execution_scope(request, context=None):
        scope = scopes.resolve(request.headers.get(TOKEN_HEADER))
        supplied = {**(context or {}), **parse_context(request.headers.get(HEADER, "{}"))}
        return scope, check_context(scope, supplied)

    def job_scope(request, job_id, *, control=False, trial_id=None):
        scope, _ = execution_scope(request)
        record = jobs.get(job_id)
        authorize_job(scope, record, control=control, trial_id=trial_id)
        return record

    @app.get("/health")
    def health():
        states = slots.states()
        for status in ("failed", "restarting", "starting"):
            if status in states.values():
                return JSONResponse({"status": status, "slots": states}, status_code=503)
        return {"status": "ok"}

    app.include_router(resource_routes(budget))

    @app.get("/v1/backend")
    def description():
        resources = jobs.gpu_resources()
        return {**runner.description(), "resources": {
            name: {"gpus": [gpu["index"] for gpu in resource["gpus"]], "workers": resource["workers"],
                   "workers_per_gpu": {gpu["index"]: gpu["workers"] for gpu in resource["gpus"]}}
            for name, resource in resources.items()}}

    @app.get("/v1/gpus")
    def gpus(benchmark: str | None = None):
        try:
            resources = jobs.gpu_resources(benchmark)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        inventory = gpu_inventory()
        devices = {item["index"]: item for item in inventory["gpus"]}
        for resource in resources.values():
            for gpu in resource["gpus"]:
                physical = devices.get(gpu["index"])
                gpu.update(uuid=physical["uuid"] if physical else None,
                           memory=physical["memory"] if physical else None,
                           detected=physical is not None)
        return {**inventory, "benchmarks": resources,
                "note": "Each batch reserves workers on one GPU. Memory is sampled for agent decisions."}

    @app.get("/v1/artifacts/root")
    def artifact_root(request: Request):
        scope, context = execution_scope(request)
        if scope["phase"] != "train" or scope["job_id"] is not None or scope["trial_id"] is not None:
            raise ExecutionDenied("shared artifacts require an experiment training credential")
        directory = (jobs.root / context["experiment_id"] / "train").resolve()
        directory.mkdir(parents=True, exist_ok=True)
        return {"path": str(directory)}

    @app.get("/v1/task")
    def task(request: Request):
        try:
            return runner.get_task(dict(request.query_params))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except (OSError, RuntimeError, TimeoutError) as exc:
            raise HTTPException(503, str(exc)) from exc

    @app.post("/v1/executions", status_code=202)
    @app.post("/v1/evaluations", status_code=202)
    def execute(body: Execution, request: Request):
        try:
            header_id = request.headers.get("Idempotency-Key")
            if header_id is not None and body.request_id is not None and header_id != body.request_id:
                raise ValueError("Idempotency-Key differs from request_id")
            request_id = header_id if header_id is not None else body.request_id
            scope, context = execution_scope(request, parse_context(body.context))
            phase = "evaluation" if request.url.path == "/v1/evaluations" else "train"
            arguments = authorize_execution(scope, body.arguments, phase=phase)
            return jobs.submit(arguments, benchmark=runner.benchmark_name(arguments),
                               context=context, request_id=request_id,
                               metered=phase == "train")
        except ExecutionDenied:
            raise
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except (OSError, RuntimeError, TimeoutError) as exc:
            raise HTTPException(503, str(exc)) from exc

    def require_experiment_management(experiment_id, request):
        scope, _ = execution_scope(request)
        if (scope["phase"] != "evaluation" or scope["job_id"] is not None or scope["trial_id"] is not None
                or scope["context"]["experiment_id"] != experiment_id):
            raise ExecutionDenied("only the platform evaluation scope can manage this experiment's jobs")

    @app.post("/v1/experiments/{experiment_id}/resume")
    def resume_experiment(experiment_id: str, request: Request):
        require_experiment_management(experiment_id, request)
        try:
            return jobs.resume_experiment(experiment_id)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/v1/experiments/{experiment_id}/cancel")
    @app.delete("/v1/experiments/{experiment_id}/jobs")
    def experiment_jobs(experiment_id: str, request: Request):
        require_experiment_management(experiment_id, request)
        try:
            if request.method == "POST":
                return jobs.cancel_experiment(experiment_id)
            return jobs.delete_experiment(experiment_id)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/v1/jobs/{job_id}")
    def status(job_id: str, request: Request):
        try:
            record = job_scope(request, job_id)
            return {**record, "progress": job_progress(record)}
        except KeyError as exc:
            raise HTTPException(404, "job not found") from exc

    @app.post("/v1/jobs/{job_id}/cancel")
    def cancel(job_id: str, request: Request):
        try:
            job_scope(request, job_id)
            record = jobs.cancel(job_id)
            return {**record, "progress": job_progress(record)}
        except KeyError as exc:
            raise HTTPException(404, "job not found") from exc

    @app.post("/v1/jobs/{job_id}/control")
    def control(job_id: str, body: dict, request: Request):
        """Forward job-scoped control; the worker owns all simulation calls."""
        try:
            trial_id = body.get("trial_id")
            record = job_scope(request, job_id, control=True, trial_id=trial_id)
            if record["status"] in TERMINAL_JOB_STATES:
                raise HTTPException(409, job_feedback(record))
            if record["arguments"].get("executor") != "asp" or record["status"] != "running":
                raise HTTPException(409, "interactive worker is not running")
            from urllib.parse import urlsplit

            path = "control.json"
            if trial_id is not None:
                if not isinstance(trial_id, str) or not re.fullmatch(r"[0-9]+-[0-9a-f]{32}", trial_id):
                    raise ValueError("invalid trial_id")
                batch, _ = trial_id.split("-", 1)
                path = f"batch-{batch}/trials/{trial_id}/robot/control.json"
            receipt = json.loads(jobs.file(job_id, path)["data"])
            endpoint = receipt["url"]
            if urlsplit(endpoint).hostname != "127.0.0.1":
                raise ValueError("control endpoint must use the worker's loopback")
            return HttpClient(endpoint).request("", body)
        except KeyError as exc:
            raise HTTPException(404, "job not found") from exc
        except FileNotFoundError as exc:
            raise HTTPException(409, "interactive worker is starting") from exc
        except RequestError as exc:
            raise HTTPException(exc.status, exc.detail or str(exc)) from exc
        except ExecutionDenied:
            raise
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(503, "interactive worker unavailable") from exc

    @app.get("/v1/jobs/{job_id}/files")
    def files(job_id: str, request: Request):
        try:
            job_scope(request, job_id)
            return jobs.files(job_id)
        except KeyError as exc:
            raise HTTPException(404, "job not found") from exc

    @app.get("/v1/jobs/{job_id}/files/{path:path}")
    def file(job_id: str, path: str, request: Request, offset: int = Query(0, ge=0),
             limit: int = Query(CHUNK_BYTES, ge=1, le=CHUNK_BYTES), generation: str | None = None,
             prefix_sha256: str | None = None):
        try:
            job_scope(request, job_id)
            result = jobs.file(job_id, path, offset=offset, limit=limit,
                               expected=generation, prefix_sha256=prefix_sha256)
        except KeyError as exc:
            raise HTTPException(404, "job not found") from exc
        except ArtifactChanged as exc:
            raise HTTPException(409, {"reason": str(exc)}) from exc
        except FileNotFoundError as exc:
            raise HTTPException(404, "artifact not found") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return Response(result["data"], media_type="application/octet-stream", headers={
            "X-Artifact-Generation": result["generation"], "X-Artifact-Size": str(result["size"]),
            "X-Artifact-Offset": str(result["offset"]), "X-Artifact-End": str(result["end"])})

    @app.get("/v1/jobs/{job_id}/artifacts")
    def artifacts(job_id: str, request: Request):
        try:
            job_scope(request, job_id)
            archive = jobs.artifacts(job_id)
        except KeyError as exc:
            raise HTTPException(404, "job not found") from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return FileResponse(archive, media_type="application/x-tar")

    return app


def build_app(config, *, benchmark=("libero-pro",)):
    section = config["robot"]
    if section.get("backend") not in benchmark:
        section = {**section, "backend": benchmark[0]}
    budget = Budget(config.get("budget", {}))
    runner = RobotJobRunner(section, execution_config=config.get("sandbox", {}), provider=config.get("provider"))
    scheduler = Scheduler({name: {
        "gpus": section.get("benchmarks", {}).get(name, {}).get("gpus", [0]),
        "workers": section.get("benchmarks", {}).get(name, {}).get("workers", section.get("num_workers", 1)),
    } for name in BENCHMARKS if name in benchmark})
    for name, resource in scheduler.snapshot().items():
        placement = ", ".join(f"GPU {gpu['index']}: {gpu['workers']}" for gpu in resource["gpus"])
        print(f"[robot] {name}: workers={resource['workers']}; {placement}", flush=True)
    return create_app(section.get("data_dir", "runs/robot-server"),
                      runner=runner, scheduler=scheduler, budget=budget)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Start robot execution service")
    parser.add_argument("--config", default="configs/services.yaml")
    parser.add_argument("--benchmark", default="libero-pro", nargs="?", const="libero-pro",
                        choices=("", "libero-pro", "robodojo", "all"))
    args = parser.parse_args(argv)
    config = load_config(args.config)
    benchmark = args.benchmark or "libero-pro"
    benchmarks = ("libero-pro", "robodojo") if benchmark == "all" else (benchmark,)
    import uvicorn
    uvicorn.run(build_app(config, benchmark=benchmarks), host=config["robot"].get("host", "127.0.0.1"),
                port=config["robot"].get("port", 8500))


if __name__ == "__main__":
    main()
