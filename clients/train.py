"""Client for submitting and waiting for training jobs."""
from contextlib import suppress
import time

from .http import HttpClient


class TrainClient(HttpClient):
    def submit(self, experiment_id, request_id, arguments):
        return self.request("/v1/runs", {"experiment_id": experiment_id, "request_id": request_id,
                                         "arguments": arguments})["run_id"]

    def cancel(self, run_id):
        with suppress(OSError, RuntimeError):
            self.request(f"/v1/runs/{run_id}/cancel", {})

    def wait(self, run_id, cancel_event=None):
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise KeyboardInterrupt("training cancelled")
                run = self.request(f"/v1/runs/{run_id}")
                if run["status"] == "succeeded":
                    return run["result"]
                if run["status"] in {"failed", "cancelled", "interrupted"}:
                    break
                time.sleep(.5)
        except (Exception, KeyboardInterrupt):
            self.cancel(run_id)
            raise
        raise RuntimeError(f"training {run_id} {run['status']}: {run.get('error', '')}")
