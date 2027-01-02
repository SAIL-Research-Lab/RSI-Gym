"""Inspect robot services and jobs."""
import argparse
import json
import os
from urllib.parse import urlencode

from services.common.config import experiment_config, load_config
from services.common.telemetry import Span
from .robot import RobotClient


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Inspect a robot task, resources or jobs")
    parser.add_argument("action", choices=tuple(HANDLERS))
    parser.add_argument("--config", help="Deployment settings (default: configs/services.yaml)")
    parser.add_argument("--experiment-id")
    parser.add_argument("--job-id")
    parser.add_argument("--suite")
    parser.add_argument("--task-name")
    parser.add_argument("--benchmark", help="Requested benchmark; overrides the robot deployment default")
    parser.add_argument("--output-dir")
    parser.add_argument("--paths", nargs="+", help="Evidence path patterns, e.g. '*.log' or '*/keyframes/*'")
    return parser, parser.parse_args(argv)


def create_client(args):
    url = os.environ.get("PHYSICAL_RSI_URL")
    if args.config is not None or not url:
        config = experiment_config({}, load_config(args.config or "configs/services.yaml"))
        url = config["services"]["robot"]
    return RobotClient(url)


def require(args, *names):
    missing = ["--" + name.replace("_", "-") for name in names if not getattr(args, name)]
    if missing:
        raise argparse.ArgumentError(None, f"{args.action} requires " + " and ".join(missing))


def query_gpus(client, args):
    query = "?" + urlencode({"benchmark": args.benchmark}) if args.benchmark else ""
    return client.request("/v1/gpus" + query)


def query_resources(client, args):
    require(args, "experiment_id")
    with Span("resources.inspect", context={"experiment_id": args.experiment_id}):
        return client.request("/v1/resources")


def query_task(client, args):
    require(args, "suite", "task_name")
    query = {"suite": args.suite, "task_name": args.task_name}
    if args.benchmark:
        query["benchmark"] = args.benchmark
    return client.request("/v1/task?" + urlencode(query))


def query_status(client, args):
    require(args, "job_id")
    return client.request(f"/v1/jobs/{args.job_id}")


def list_files(client, args):
    require(args, "job_id")
    return client.request(f"/v1/jobs/{args.job_id}/files")


def cancel_job(client, args):
    require(args, "job_id")
    return client.request(f"/v1/jobs/{args.job_id}/cancel", {})


def download_artifacts(client, args, download, **kwargs):
    require(args, "job_id", "output_dir")
    job = client.request(f"/v1/jobs/{args.job_id}")
    changed = download(args.job_id, args.output_dir, job["output_dir"], **kwargs)
    return {"downloaded": sorted(changed)}


def download_evidence(client, args):
    return download_artifacts(client, args, client.sync_evidence, paths=args.paths)


def download_archive(client, args):
    return download_artifacts(client, args, client.artifacts)


HANDLERS = {
    "status": query_status,
    "task": query_task,
    "resources": query_resources,
    "gpus": query_gpus,
    "cancel": cancel_job,
    "files": list_files,
    "evidence": download_evidence,
    "archive": download_archive,
}


def main(argv=None):
    parser, args = parse_args(argv)
    client = create_client(args)
    try:
        result = HANDLERS[args.action](client, args)
    except argparse.ArgumentError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
