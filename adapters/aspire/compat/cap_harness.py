"""ASPIRE's native cap-harness CLI and artifact conventions over the robot service."""
import argparse
import json
import os
from pathlib import Path
import signal
import sys

from adapters.cap.run import code_package
from clients.robot import RobotClient, episode_summary, publication_lock
from services.common.artifacts import write_json
from services.tooling import provider_config
from .tasks import service_task

def build_parser():
    parser = argparse.ArgumentParser(prog="cap-harness")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("run", "run-batch"):
        sub = commands.add_parser(command)
        sub.add_argument("--benchmark", default="libero-pro")
        sub.add_argument("--suite", required=True)
        sub.add_argument("--task-id", required=True, type=int)
        sub.add_argument("--program", required=True, type=Path)
        sub.add_argument("--output-root", default=Path("outputs"), type=Path)
        sub.add_argument("--flat-run-dir", action="store_true")
        sub.add_argument("--no-videos", action="store_true")
        sub.add_argument("--max-steps", type=int)
        sub.add_argument("--camera-width", type=int, default=800)
        sub.add_argument("--camera-height", type=int, default=512)
        sub.add_argument("--init-mode", choices=("saved", "seeded"), default="saved")
        if command == "run":
            sub.add_argument("--seed", type=int, default=1)
        else:
            sub.add_argument("--seeds", nargs="+", required=True)
            sub.add_argument("--workers", type=int, help=argparse.SUPPRESS)
            sub.add_argument("--results-jsonl", type=Path)
            sub.add_argument("--summary", type=Path)
            sub.add_argument("--log-dir", type=Path)
    return parser


def _write_text(path, text):
    pending = path.with_name(path.name + ".tmp")
    pending.write_text(text, encoding="utf-8")
    pending.replace(path)


def _publish_batch_progress(client, batches_root, output_root, results_jsonl=None):
    """Present completed seed rows under the native ASPIRE output paths."""
    rows = []
    with publication_lock(output_root):
        progress_files = sorted(batches_root.glob("batch-*/batch-results.jsonl"))
        for progress in progress_files or [batches_root / "batch-results.jsonl"]:
            if not progress.is_file():
                continue
            for line in progress.read_text(encoding="utf-8").splitlines(keepends=True):
                if not line.endswith("\n"):
                    continue
                row = json.loads(line)
                if row["run_dir"]:
                    seed_root = progress.parent / f"{row['seed']:04d}"
                    # The worker records the path relative to the seed, including
                    # the benchmark/suite/task directories for non-flat runs.
                    report = seed_root / "seed-result.json"
                    relative = Path(row["run_dir"]).name
                    if report.is_file():
                        relative = json.loads(report.read_text(encoding="utf-8"))["run_dir"]
                    row["run_dir"] = str(seed_root / relative)
                rows.append(row)
            logs = progress.parent / "logs"
            if logs.is_dir():
                client.publish(logs, output_root / "logs")
        # A shared output root can contain several independently named probe results.
        target = results_jsonl or output_root / "batch-results.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        _write_text(target, "".join(json.dumps(row) + "\n" for row in rows))
    return rows


def _write_batch_summary(output_root, batches_root, rows, job):
    missing = [row["seed"] for row in rows if row["run_dir"] is None]
    passes = sum(bool(row["task_success"]) for row in rows if row["ok"])
    evaluated = sum(row["termination_reason"] != "reset_timeout" for row in rows)
    trials = (job.get("result") or {}).get("trials", [])
    relative = batches_root.relative_to(output_root)
    with publication_lock(output_root):
        write_json(output_root / "batch.json", {
            "seeds": len(rows), "runs": len(rows) - len(missing), "missing": missing, "passes": passes,
            "pass_rate": round(passes / evaluated, 6) if evaluated else None,
            "program_errors": sorted(row["seed"] for row in rows if row["ok"] and row["program_ok"] is False),
            "seed_wall_s": round(sum(row["wall_s"] for row in rows), 3),
            "results": sorted(rows, key=lambda row: row["seed"]),
            "episodes": [episode_summary(item, batches_root) for item in (job.get("result") or {}).get("feedback", [])],
            "elapsed_s": round(job.get("timings", {}).get("execution_ms", 0) / 1000, 3),
            "workers": job["arguments"].get("workers", 0),
            "trials": [{**trial, "outcome": (relative / trial["outcome"]).as_posix() if trial.get("outcome") else None}
                       for trial in trials],
        })


def main(argv=None):
    options = vars(build_parser().parse_args(argv))
    options.pop("command")
    options.pop("workers", None)
    output_root = options.pop("output_root").resolve()
    destinations = {name: options.pop(name, None) for name in ("results_jsonl", "summary", "log_dir")}
    try:
        from adapters.aspire.run import ASPIREAdapter
        adapter = ASPIREAdapter()
        source = options.pop("program").resolve()
        candidate = adapter.propose({"program": str(source)})
        # Native reports locate the policy under source/program.py.
        program = code_package("program", {"program.py": source})
        options = service_task(options)
        options["provider"] = provider_config()
        options["benchmark_options"] = {"settle_steps": 10} if options["benchmark"] == "libero-pro" else {}
        if options.get("seeds") is not None:
            options["distribute_seeds"] = True
        if candidate is not None and os.environ.get("PHYSICAL_RSI_EVALUATION_URL"):
            try:
                adapter.publish_program(candidate, {key: options[key]
                    for key in ("benchmark", "suite", "task_name", "init_mode",
                                "max_steps", "camera_width", "camera_height", "benchmark_options", "provider")}, program)
            except (OSError, RuntimeError) as error:
                print(f"platform evaluation: {error}", file=sys.stderr)
        client = RobotClient(os.environ.get("PHYSICAL_RSI_URL", "http://127.0.0.1:8500"))
        submitted = adapter.submit_program(client, options, program)
        batch = options.get("seeds") is not None
        materialized = output_root
        rows = []
        if batch:
            materialized = output_root / ".physical-rsi" / submitted["job_id"]
            output_root.mkdir(parents=True, exist_ok=True)
            with publication_lock(output_root):
                (output_root / "batch.json").unlink(missing_ok=True)
        def publish_artifacts():
            nonlocal rows
            if batch:
                rows = _publish_batch_progress(client, materialized, output_root, destinations["results_jsonl"])
                if destinations["log_dir"] and (output_root / "logs").exists():
                    client.publish(output_root / "logs", destinations["log_dir"])

        publish_artifacts()
        def cancel_job(signum, _frame):
            try:
                client.request(f"/v1/jobs/{submitted['job_id']}/cancel", {}, method="POST")
            finally:
                raise SystemExit(128 + signum)

        previous_handler = signal.signal(signal.SIGTERM, cancel_job)
        try:
            job = client.wait(submitted, materialized, on_artifacts=publish_artifacts)
        finally:
            signal.signal(signal.SIGTERM, previous_handler)
        if batch:
            _write_batch_summary(output_root, materialized, rows, job)
            if destinations["summary"]:
                client.publish(output_root / "batch.json", destinations["summary"])
        result = job.get("result") or {}
        server_root = job["output_dir"]
        feedback = result.get("feedback", [])
        run_dir = output_root / feedback[0]["run_dir"] if options.get("seeds") is None and len(feedback) == 1 else None
        if run_dir is not None:
            print(f"run: {run_dir}")
        for name, stream in (("stdout.log", sys.stdout), ("stderr.log", sys.stderr)):
            logs = sorted(materialized.glob(f"batch-*/{name}")) if batch else []
            for path in logs or [materialized / name]:
                if not path.is_file():
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
                if run_dir is not None and name == "stdout.log":
                    text = "".join(line for line in text.splitlines(keepends=True) if not line.startswith("run: "))
                stream.write(text.replace(server_root, str(materialized)) if server_root else text)
        if run_dir is not None and feedback[0].get("execution"):
            print("episode:", json.dumps(episode_summary(feedback[0], output_root), ensure_ascii=False))
        elif batch:
            print(f"episode feedback: {output_root / 'batch.json'} (episodes)")
        if job.get("error"):
            print(job["error"], file=sys.stderr)
        return result.get("exit_code", 1 if job["status"] != "succeeded" else 0)
    except (OSError, ValueError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
