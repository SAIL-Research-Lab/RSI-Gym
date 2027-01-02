"""Loopback training service with one owned execution slot."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import json
from pathlib import Path
from threading import Event, RLock
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from execution import cleanup_status
from services.common.artifacts import write_json
from services.common.config import load_config
from services.common.experiment import workspace_lock
from services.common.processes import process_token, record_cleanup
from services.common.telemetry import utc_now
from .backends.esi import ESITrainingBackend


class Submission(BaseModel):
    experiment_id: str
    request_id: str
    arguments: dict


def create_app(root, backend):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    records, submissions, events = {}, {}, {}
    lock = RLock()
    pool = ThreadPoolExecutor(max_workers=1)
    blocked = None

    def save(record):
        write_json(root / record["run_id"] / "run.json", record)

    for path in root.glob("*/run.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        run_id = record["run_id"]
        if record["status"] in {"queued", "running", "cancelling"}:
            record.update(status="interrupted", finished_at=utc_now())
            save(record)
        records[run_id] = record
        submissions[record["experiment_id"], record["request_id"]] = run_id

    def execute(record, event):
        nonlocal blocked
        output = root / record["run_id"]
        with lock:
            if event.is_set():
                return
            record.update(status="running", started_at=utc_now())
            save(record)
        try:
            if blocked:
                raise RuntimeError(f"previous training cleanup unconfirmed: {blocked}")
            result = backend.execute(record["arguments"], output, cancel_event=event)
            state = {"status": "succeeded", "result": result}
        except InterruptedError:
            state = {"status": "cancelled"}
        except Exception as exc:
            state = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        with lock:
            if error := cleanup_status(output / "process.json"):
                blocked = output
                state = {"status": "failed", "error": error}
            if event.is_set() and state["status"] == "succeeded":
                state = {"status": "cancelled"}
            record.update(state, finished_at=utc_now())
            save(record)
            events.pop(record["run_id"])

    def cancel(record):
        run_id = record["run_id"]
        event = events.get(run_id)
        if event is not None:
            event.set()
            if record["status"] == "queued":
                record.update(status="cancelled", finished_at=utc_now())
                events.pop(run_id)
            else:
                record["status"] = "cancelling"
            save(record)

    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            with lock:
                for run_id in list(events):
                    cancel(records[run_id])
            pool.shutdown(wait=True)

    app = FastAPI(lifespan=lifespan)

    def get(run_id):
        if run_id not in records:
            raise HTTPException(404, "training run not found")
        return records[run_id]

    @app.get("/health")
    def health():
        if blocked is not None:
            raise HTTPException(503, "training process cleanup unconfirmed")
        return {"status": "ready"}

    @app.post("/v1/runs", status_code=202)
    def submit(body: Submission):
        arguments = body.arguments
        key = body.experiment_id, body.request_id
        with lock:
            if key in submissions:
                previous = records[submissions[key]]
                if previous["arguments"] != arguments:
                    raise HTTPException(409, "request_id already used with different training inputs")
                return {"run_id": previous["run_id"]}
            if blocked is not None:
                raise HTTPException(503, "training process cleanup unconfirmed")
            run_id = uuid4().hex
            (root / run_id).mkdir()
            record = {"run_id": run_id, "experiment_id": key[0], "request_id": key[1],
                      "status": "queued", "queued_at": utc_now(), "arguments": arguments}
            save(record)
            records[run_id], submissions[key], events[run_id] = record, run_id, Event()
            pool.submit(execute, record, events[run_id])
            return {"run_id": run_id}

    @app.get("/v1/runs/{run_id}")
    def detail(run_id: str):
        with lock:
            record = dict(get(run_id))
        path = root / run_id
        record["logs"] = {name: str(path / f"{name}.log") for name in ("stdout", "stderr")}
        latest = path / "training/latest.json"
        if latest.is_file():
            record["checkpoint_step"] = json.loads(latest.read_text(encoding="utf-8"))["step"]
        metrics = path / "training/metrics.jsonl"
        if metrics.is_file():
            with metrics.open("rb") as stream:
                stream.seek(max(0, metrics.stat().st_size - 65536))
                lines = stream.readlines()
            for line in reversed(lines):
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                if "step" in item:
                    record["step"] = item["step"]
                    break
        return record

    @app.post("/v1/runs/{run_id}/cancel")
    def cancel_run(run_id: str):
        with lock:
            record = get(run_id)
            cancel(record)
            return {"run_id": run_id, "status": record["status"]}

    return app


def main(argv=None):
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/services.yaml")
    args = parser.parse_args(argv)
    config = load_config(args.config)["train"]
    root = Path(config.get("data_dir", "runs/train-server")).resolve()
    port = config.get("port", 8300)
    # A previous process must be accounted for before a replacement can use the same GPUs.
    with workspace_lock(root):
        for path in root.glob("*/process.json"):
            if cleanup_status(path):
                record = json.loads(path.read_text(encoding="utf-8"))
                current = process_token(record["pid"]) if record.get("pid") else None
                if current is not None and current == record.get("start_token"):
                    raise RuntimeError(f"previous training process may still own GPUs: {path}")
                record_cleanup(path)
        uvicorn.run(create_app(root, ESITrainingBackend(config)), host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
