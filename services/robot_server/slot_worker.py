"""Child process that prewarms a simulator and executes one job at a time."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
import json
import os
from pathlib import Path
from queue import Queue
import signal
import sys
from threading import Lock, Thread
import time
import traceback
from uuid import uuid4

# Native entrypoints install these handlers; each execution restores the slot's own.
_SIGNALS = tuple(getattr(signal, name) for name in ("SIGTERM", "SIGINT", "SIGALRM") if hasattr(signal, name))
_ENTRYPOINTS = {f"services.robot_server.executors.{name}.worker" for name in ("asp", "cap")}
JOB_ENV = {"PHYSICAL_RSI_CONTEXT", "PHYSICAL_RSI_METERED", "PHYSICAL_RSI_USAGE_URL",
           "PHYSICAL_RSI_EXECUTOR", "PHYSICAL_RSI_EXECUTION_ID", "PHYSICAL_RSI_PROVIDERS",
           "PHYSICAL_RSI_TRACE_FILE"}


class SlotStopping(BaseException):
    """The pool is stopping this process; unwind past ordinary error handling."""


def execute(request, environment):
    """Run one entrypoint as its own process would: environment, directory, logs and exit code."""
    saved_environment, saved_directory = dict(os.environ), os.getcwd()
    handlers = {number: signal.getsignal(number) for number in _SIGNALS}
    sys.stdout.flush()
    sys.stderr.flush()
    saved_streams = os.dup(1), os.dup(2)
    code = 1
    try:
        for name in JOB_ENV:
            os.environ.pop(name, None)
        os.environ.update(request["env"])
        os.chdir(request["cwd"])
        with open("stdout.log", "w", encoding="utf-8") as stdout, \
                open("stderr.log", "w", encoding="utf-8") as stderr:
            os.dup2(stdout.fileno(), 1)
            os.dup2(stderr.fileno(), 2)
            try:
                request_file = Path("input/request.json").absolute()
                code = import_module(request["entrypoint"]).main(
                    ["--request", str(request_file)], environment=environment)
            except SystemExit as exc:
                code = exc.code
            except BaseException:
                traceback.print_exc(file=sys.stderr)
                raise
            finally:
                sys.stdout.flush()
                sys.stderr.flush()
    finally:
        os.dup2(saved_streams[0], 1)
        os.dup2(saved_streams[1], 2)
        for stream in saved_streams:
            os.close(stream)
        os.chdir(saved_directory)
        os.environ.clear()
        os.environ.update(saved_environment)
        for number, handler in handlers.items():
            signal.signal(number, handler)
    if code is None:
        return 0
    return code if type(code) is int else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    directory = parser.parse_args(argv).directory.resolve()

    def stop(signum, frame):
        raise SlotStopping

    from services.robot_server.backends import build_wrapper

    environment = build_wrapper({"backend": os.environ["PHYSICAL_RSI_BENCHMARK"]})
    environment.phases = []
    environment.warm()
    signal.signal(signal.SIGTERM, stop)

    requests, lock, route = Queue(), Lock(), "/" + uuid4().hex
    status = {"state": "idle", "running": None, "finished": None, "exit_code": None}

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, body):
            content = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            if self.path != route + "/state":
                self.send_error(404)
                return
            with lock:
                phases = [phase.copy() for phase in environment.phases]
                now = time.monotonic()
                self.reply(200, {**status, "pid": os.getpid(), "phases": phases, "sampled_at": now})

        def do_POST(self):
            if self.path != route + "/run":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 1024 * 1024:
                    raise ValueError("invalid request size")
                request = json.loads(self.rfile.read(length))
                if (not isinstance(request, dict) or set(request) != {"id", "entrypoint", "cwd", "env"}
                        or not isinstance(request["id"], str) or not isinstance(request["cwd"], str)
                        or not Path(request["cwd"]).is_absolute()
                        or not isinstance(request["entrypoint"], str) or request["entrypoint"] not in _ENTRYPOINTS
                        or not isinstance(request["env"], dict) or not request["env"].keys() <= JOB_ENV
                        or any(not isinstance(value, str) for value in request["env"].values())):
                    raise ValueError("invalid slot request")
            except ValueError as exc:
                self.reply(400, {"detail": str(exc)})
                return
            with lock:
                if status["state"] != "idle":
                    self.reply(409, {"detail": "slot is busy"})
                    return
                environment.phases = []
                status.update(state="running", running=request["id"])
            requests.put(request)
            self.reply(202, {})

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    Thread(target=server.serve_forever, kwargs={"poll_interval": .1}, daemon=True).start()
    receipt, temporary = directory / "ready.json", directory / "ready.tmp"
    temporary.write_text(json.dumps({"url": f"http://127.0.0.1:{server.server_port}{route}",
                                     "pid": os.getpid()}), encoding="utf-8")
    temporary.chmod(0o600)
    temporary.replace(receipt)
    try:
        while True:
            request = requests.get()
            try:
                code = execute(request, environment)
            except SlotStopping:
                raise
            except BaseException:
                traceback.print_exc()
                with lock:
                    status.update(state="broken", running=None, finished=request["id"], exit_code=1)
                continue
            with lock:
                status.update(state="idle", running=None, finished=request["id"], exit_code=code)
    except SlotStopping:
        return 143
    finally:
        try:
            environment.close()
        finally:
            receipt.unlink(missing_ok=True)
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    raise SystemExit(main())
