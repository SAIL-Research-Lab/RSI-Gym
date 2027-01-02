"""Method-independent platform tools over the existing robot client (stdio MCP)."""
from fnmatch import fnmatch
import os
from pathlib import Path
from typing import Annotated
from urllib.parse import quote, urlencode

from pydantic import Field

from clients.robot import RobotClient, job_feedback
from services.common.artifacts import CHUNK_BYTES


def job_summary(job):
    summary = job_feedback(job)
    summary.update({key: job[key] for key in (
        "benchmark", "gpu", "queued_at", "started_at", "finished_at", "usage"
    ) if key in job})
    progress = job.get("progress", {})
    summary.update({key: progress[key] for key in ("workers", "seeds", "last_progress_at") if key in progress})
    trials = progress.get("trials", (job.get("result") or {}).get("trials", []))
    summary.update(trial_count=len(trials), trials=[
        {key: trial[key] for key in ("seed", "state", "task_success", "outcome", "error") if key in trial}
        for trial in trials])
    return summary


def create_server(client):
    from mcp.server.fastmcp import FastMCP, Image

    server = FastMCP("platform")

    def job_path(job_id):
        return "/v1/jobs/" + quote(job_id, safe="")

    @server.tool()
    def task(benchmark: str, suite: str, task_name: str) -> dict:
        """Read an exact task's public instruction, initialization rules and benchmark notes."""
        return client.request("/v1/task?" + urlencode(
            {"benchmark": benchmark, "suite": suite, "task_name": task_name}))

    @server.tool()
    def resources() -> dict:
        """Read this experiment's token/physical-step budget, usage and remaining allowance."""
        return client.request("/v1/resources")

    @server.tool()
    def gpus(benchmark: str = "") -> dict:
        """Inspect GPU memory and benchmark worker availability; the platform schedules jobs."""
        return client.request("/v1/gpus" + ("?" + urlencode({"benchmark": benchmark}) if benchmark else ""))

    @server.tool()
    def status(job_id: str) -> dict:
        """Read job progress and recorded training episodes. Pass episode paths to read for details."""
        return job_summary(client.request(job_path(job_id)))

    @server.tool()
    def cancel(job_id: str) -> dict:
        """Cancel an accessible job, including a queued or running job."""
        return job_summary(client.request(job_path(job_id) + "/cancel", {}))

    @server.tool()
    def files(job_id: str, pattern: str = "*", offset: Annotated[int, Field(ge=0)] = 0,
              limit: Annotated[int, Field(ge=1, le=200)] = 50) -> dict:
        """List artifact metadata, filtered by a glob and paginated; no file contents."""
        entries = [entry for entry in client.request(job_path(job_id) + "/files")["files"]
                   if fnmatch(entry["path"], pattern)]
        return {"files": entries[offset:offset + limit], "total": len(entries),
                "next_offset": offset + limit if offset + limit < len(entries) else None}

    @server.tool()
    def read(job_id: str, path: str, offset: Annotated[int, Field(ge=0)] = 0,
             limit: Annotated[int, Field(ge=1, le=32768)] = 4096):
        """Read a UTF-8 artifact byte range or a PNG/JPEG/WebP image (up to 1 MiB inline)."""
        image_format = {".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg", ".webp": "webp"}.get(
            Path(path).suffix.lower())
        query = {"offset": 0 if image_format else offset, "limit": CHUNK_BYTES if image_format else limit}
        with client.open(job_path(job_id) + "/files/" + quote(path, safe="/") + "?" + urlencode(query)) as response:
            data = response.read()
            size = int(response.headers["X-Artifact-Size"])
            end = int(response.headers["X-Artifact-End"])
        if image_format:
            if end < size:
                return {"path": path, "size": size,
                        "message": "Image exceeds the 1 MiB inline limit."}
            return Image(data=data, format=image_format)
        return {"path": path, "content": data.decode("utf-8", errors="replace"), "size": size,
                "next_offset": end if end < size else None}

    return server


def main():
    client = RobotClient(os.environ["PHYSICAL_RSI_URL"])
    create_server(client).run(transport="stdio")


if __name__ == "__main__":
    main()
