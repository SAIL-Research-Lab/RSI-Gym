"""Current-service job lifecycle, execution and artifacts over injected modules."""
import json
import os
import shutil
import time
from pathlib import Path
import tarfile
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock, RLock
from uuid import uuid4

from .telemetry import Span, child_context, utc_now
from .artifacts import is_depth_artifact, list_files, read_file
from .budget import BudgetExceeded


def _batch_directory(batch):
    return f"batch-{batch.start:04d}" if batch.seeds is not None else ""


class JobManager:
    """Manage jobs and their GPU worker reservations for this service instance."""

    def __init__(self, root, runner, scheduler, budget):
        self.root, self.runner = Path(root), runner
        self.scheduler, self.budget = scheduler, budget
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock, self.events, self.records = RLock(), {}, {}
        self.archive_locks, self.submissions = {}, {}
        self.queued_clocks, self.closing = {}, False
        self.stopped_experiments = set()
        # ponytail: one process owns this job directory; a shared queue is needed for multiple owners.
        self.pool = ThreadPoolExecutor(max_workers=scheduler.capacity, thread_name_prefix="physical-rsi")

    def gpu_resources(self, benchmark=None):
        """Return GPU worker counts, including reservations blocked by cleanup."""
        with self.lock:
            return self.scheduler.snapshot(benchmark)

    def _finish_job(self, record, status):
        elapsed = (time.perf_counter() - self.queued_clocks.pop(record["job_id"])) * 1000
        record.update(status=status, finished_at=utc_now())
        timings = record["timings"]
        timings["total_ms"] = elapsed
        if "queue_ms" in timings:
            timings["execution_ms"] = elapsed - timings["queue_ms"]
        else:
            timings["queue_ms"] = elapsed

    def _start(self, ready):
        """Persist and launch the batches already reserved by the scheduler."""
        for batch in ready:
            job_id = batch.job_id
            record, event = self.records[job_id], self.events[job_id]
            if record["status"] == "queued":
                record["timings"]["queue_ms"] = (time.perf_counter() - self.queued_clocks[job_id]) * 1000
                record.update(started_at=utc_now(), status="running")
            if batch.seeds is None:
                record.update(gpu=batch.gpu, reserved_workers=batch.workers)
                if "workers" in record["arguments"]:
                    record["arguments"]["workers"] = batch.workers
            else:
                record["batches"][_batch_directory(batch)] = {
                    "gpu": batch.gpu, "workers": batch.workers,
                    "seeds": list(batch.seeds), "status": "running",
                }
            try:
                self._save(record)
                self.pool.submit(self._run, batch, record, event)
            except Exception as exc:
                ready.extend(self._finish_batch(batch, record, event, error=exc))

    @staticmethod
    def _submission_key(record):
        return (record["context"]["experiment_id"], record["submission"]["request_id"])

    def _save(self, record):
        path = self._directory(record) / "job.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, path)

    def _directory(self, record):
        phase = "train" if record["metered"] else "evaluation"
        return self.root / record["context"]["experiment_id"] / phase / record["job_id"]

    def _read_usage(self, record):
        if not record["metered"]:
            return {"usage_status": "unmeasured"}
        experiment = record["context"]["experiment_id"]
        try:
            usage = self.budget.snapshot(experiment, job_id=record["job_id"])["usage"]
            return {"usage": usage, "usage_status": "recorded"}
        except Exception as exc:
            return {"usage_status": "unconfirmed", "usage_error": str(exc)}

    def get(self, job_id):
        with self.lock:
            record = self.records.get(job_id)
            if record is None:
                raise KeyError(job_id)
            record = json.loads(json.dumps(record))
        if record["status"] in {"queued", "running"}:
            record.update(self._read_usage(record))
        return record

    def _find_submission(self, experiment, request_id):
        job_id = self.submissions.get((experiment, request_id))
        if job_id is None:
            return None
        record = self.records[job_id]
        return {"job_id": job_id, "context": record["context"], "request_id": request_id}

    def submit(self, arguments, *, benchmark, context, request_id=None, metered=True):
        experiment = self.budget.scope(context)
        arguments = dict(arguments)
        phase = "train" if metered else "evaluation"
        if any(name.startswith("_") for name in arguments):
            raise ValueError("reserved execution argument")
        job_id = uuid4().hex
        request_id = request_id if request_id is not None else uuid4().hex
        if not isinstance(request_id, str) or not 1 <= len(request_id) <= 128:
            raise ValueError("request_id must be a string of 1..128 characters")
        with self.lock:
            if experiment in self.stopped_experiments:
                raise ValueError("experiment has been stopped")
            previous = self._find_submission(experiment, request_id)
            if previous is not None:
                return previous
            if self.closing:
                raise RuntimeError("robot service is shutting down")
            # Reject unknown benchmark pools before creating a persistent job.
            resources = self.scheduler.snapshot(benchmark)[benchmark]
            diagnostic = arguments.get("diagnostic")
            seeds = None if diagnostic else arguments.get("seeds")
            if seeds is not None and not seeds:
                raise ValueError("execution requires at least one seed")
            distribute = arguments.get("distribute_seeds", False)
            if type(distribute) is not bool:
                raise ValueError("distribute_seeds must be a boolean")
            workers = arguments.get("workers", 1)
            if distribute:
                if not metered or not seeds or arguments.get("executor", "cap") != "cap":
                    raise ValueError("distribute_seeds requires a CaP training batch")
                workers = arguments["workers"] = min(len(seeds), resources["workers"])
            if type(workers) is not int or workers < 1:
                raise ValueError("workers must be a positive integer")
            if not diagnostic and seeds is None:
                workers = 1
            directory = self.root / experiment / phase / job_id
            directory.mkdir(parents=True)
            (directory / "artifacts").mkdir()
            record = {"job_id": job_id, "benchmark": benchmark, "status": "queued", "phase": phase, "metered": metered,
                      "submission": {"request_id": request_id},
                      "context": child_context(context, job_id=job_id),
                      "queued_at": utc_now(), "timings": {},
                      "arguments": arguments, "usage": {},
                      "usage_status": "recorded" if metered else "unmeasured", "result": None,
                      "output_dir": str((directory / "artifacts").resolve())}
            if seeds is not None:
                record["batches"] = {}
            self.records[job_id] = record
            self.events[job_id] = Event()
            self.queued_clocks[job_id] = time.perf_counter()
            self._save(record)
            self.submissions[self._submission_key(record)] = job_id
            self._start(self.scheduler.submit(job_id, benchmark, workers=workers, seeds=seeds,
                evaluation_experiment=experiment if phase == "evaluation" else None))
        return {"job_id": job_id, "context": record["context"], "request_id": request_id}

    def _run(self, batch, record, event):
        output_dir = Path(record["output_dir"]) / _batch_directory(batch)
        result, error, cleanup_error = None, None, None
        try:
            if event.is_set():
                return
            context = record["context"]
            arguments = {**record["arguments"], "_context": context}
            if batch.seeds is not None:
                output_dir.mkdir(parents=True)
                context = child_context(context)
                arguments.update(seeds=list(batch.seeds), workers=batch.workers, _context=context,
                                 _batch_start=batch.start)
            with self.budget.track(context, batch.job_id, metered=record["metered"]) as channel, \
                    Span("job.execution", output_dir / "telemetry/server.jsonl", context=context):
                result, error, cleanup_error = self.runner.execute(
                    arguments, output_dir, gpu=batch.gpu, usage_channel=channel,
                    cancel_event=event, metered=record["metered"], slots=batch.slots)
                if error is not None:
                    # Preserve the execution failure for the usage channel and telemetry span.
                    raise error
        except Exception as exc:
            error = exc
        finally:
            usage = self._read_usage(record)
            with self.lock:
                record.update(usage)
                self._start(self._finish_batch(batch, record, event, result, error, cleanup_error))

    @staticmethod
    def _merge_batch(record, batch, result, exit_code):
        if record["result"] is None:
            record["result"] = {"exit_code": 0, "expected_trials": len(record["arguments"]["seeds"]), "trials": []}
        combined = record["result"]
        combined["exit_code"] = combined["exit_code"] or exit_code
        directory = _batch_directory(batch)
        if trial := result.get("trial"):
            outcome = trial.get("outcome")
            combined["trials"].append({**trial, "index": batch.start,
                "outcome": f"{directory}/{outcome}" if outcome else None})
        for feedback in result.get("feedback", []):
            combined.setdefault("feedback", []).append({**feedback,
                "run_dir": f"{directory}/{feedback['run_dir']}"})

    def _finish_batch(self, batch, record, event, result=None, error=None, cleanup_error=None):
        """Record batch completion and settle its worker reservation."""
        if error is not None:
            record.setdefault("error", str(error))
            record.setdefault("error_type", type(error).__name__)
        if cleanup_error:
            record.setdefault("cleanup_errors", []).append({
                "batch": _batch_directory(batch), "seeds": batch.seeds, "error": cleanup_error})
            record["cleanup_error"] = "; ".join(item["error"] for item in record["cleanup_errors"])
            self.scheduler.cancel(batch.job_id)
        exit_code = result["exit_code"] if result is not None else (-15 if event.is_set() else 1)
        if error is not None or cleanup_error:
            exit_code = exit_code or 1
        if batch.seeds is not None:
            record["batches"][_batch_directory(batch)]["status"] = (
                "cancelled" if event.is_set() else "failed" if exit_code else "succeeded")
            self._merge_batch(record, batch, result or {}, exit_code)
        elif result is not None:
            record["result"] = {**result, "exit_code": exit_code}
        stop_reason = "budget_exhausted" if isinstance(error, BudgetExceeded) else (result or {}).get("stop_reason")
        if stop_reason:
            record["stop_reason"] = stop_reason
        if stop_reason == "budget_exhausted" and record["metered"]:
            self.scheduler.cancel(batch.job_id)

        # Diagnostics start their own simulator. Resident slots take themselves offline.
        block_reservation = bool(cleanup_error and record["arguments"].get("diagnostic"))
        ready = self.scheduler.release(batch, cleanup_failed=block_reservation)
        if not self.scheduler.has_work(batch.job_id):
            if batch.seeds is not None:
                result = record["result"]
                result["trials"].sort(key=lambda trial: trial["index"])
                exit_code = result["exit_code"]
            if record["metered"] and batch.seeds is not None:
                record.update(self._read_usage(record))
            failed = exit_code != 0 or record["usage_status"] == "unconfirmed"
            status = "cancelled" if event.is_set() else "failed" if failed else "succeeded"
            self._finish_job(record, status)
        self._save(record)
        return ready

    def _cancel(self, record):
        if record["status"] in {"queued", "running"}:
            job_id = record["job_id"]
            self.events[job_id].set()
            self.scheduler.cancel(job_id)
            if record["status"] == "queued":
                self._finish_job(record, "cancelled")
                self._save(record)

    def cancel(self, job_id):
        with self.lock:
            self._cancel(self.records[job_id])
        return self.get(job_id)

    def cancel_experiment(self, experiment_id):
        """Close submissions and cancel every owned job, including unacknowledged ones."""
        with self.lock:
            self.stopped_experiments.add(experiment_id)
            jobs = [record["job_id"] for record in self.records.values()
                    if record["context"]["experiment_id"] == experiment_id]
            for job_id in jobs:
                self._cancel(self.records[job_id])
        return {"jobs": [self.get(job_id) for job_id in jobs]}

    def files(self, job_id):
        record = self.get(job_id)
        terminal = record["status"] not in {"queued", "running"}
        return {"job_id": job_id, "files": list_files(Path(record["output_dir"]), terminal=terminal)}

    def file(self, job_id, relative, **options):
        record = self.get(job_id)
        return read_file(Path(record["output_dir"]), relative, **options)

    def artifacts(self, job_id):
        record = self.get(job_id)
        if record["status"] in {"queued", "running"}:
            raise ValueError("full archive requires a terminal job; use file evidence while running")
        videos_only = not record["metered"]
        with self.lock:
            lock = self.archive_locks.setdefault(job_id, Lock())
        with lock:
            directory = self._directory(record)
            archive_path = directory / ("artifacts-videos-only.tar" if videos_only else "artifacts.tar")
            if archive_path.exists():
                return archive_path
            started = time.perf_counter()
            root = Path(record["output_dir"])
            resolved_root = root.resolve()
            temporary = archive_path.with_suffix(".tmp")
            try:
                # Media artifacts are already compressed (PNG/MP4); gzip only
                # spends CPU without shrinking them, and used to dominate the
                # packing time of large evaluation jobs.
                with tarfile.open(temporary, mode="w") as archive:
                    for folder, directories, files in os.walk(root):
                        folder = Path(folder)
                        relative = folder.relative_to(root)
                        directories[:] = sorted(name for name in directories if name != ".runner-home"
                                                and not (videos_only and is_depth_artifact(name)))
                        # Skip keyframe directories before enumerating thousands of images.
                        if videos_only and relative.name == "media" and "media" not in relative.parent.parts:
                            directories[:] = [name for name in directories if name == "videos"]
                            files = [name for name in files if name in {"video-index.json", "videos"}]
                        for name in sorted(files):
                            if videos_only and is_depth_artifact(name):
                                continue
                            path = folder / name
                            if (name != ".runner-home" and not path.is_symlink() and path.is_file()
                                    and path.resolve().is_relative_to(resolved_root)):
                                archive.add(path, arcname=(relative / name).as_posix(), recursive=False)
                temporary.replace(archive_path)
            finally:
                temporary.unlink(missing_ok=True)
            with self.lock:
                record = self.records[job_id]
                record["timings"]["artifact_pack_ms"] = (time.perf_counter() - started) * 1000
                self._save(record)
            return archive_path

    def _closed_experiment_jobs(self, experiment_id):
        records = [record for record in self.records.values()
                   if record["context"]["experiment_id"] == experiment_id]
        if any(record["status"] in {"queued", "running"} or record.get("cleanup_error") for record in records):
            raise ValueError("experiment still has active executions or unconfirmed GPU cleanup")
        return records

    def resume_experiment(self, experiment_id):
        with self.lock:
            self._closed_experiment_jobs(experiment_id)
            self.stopped_experiments.discard(experiment_id)
        return {"resumed": True}

    def delete_experiment(self, experiment_id):
        with self.lock:
            records = self._closed_experiment_jobs(experiment_id)
            for record in records:
                job_id = record["job_id"]
                shutil.rmtree(self._directory(record))
                del self.records[job_id]
                self.events.pop(job_id, None)
                self.archive_locks.pop(job_id, None)
                self.submissions.pop(self._submission_key(record))
                self.queued_clocks.pop(job_id, None)
        return {"deleted_jobs": len(records)}

    def close(self):
        with self.lock:
            self.closing = True
            for record in self.records.values():
                self._cancel(record)
        self.pool.shutdown(wait=True)
