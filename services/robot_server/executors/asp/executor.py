"""Prepare an interactive AsP session or one evaluation trial."""
import json
import os
from pathlib import Path
import sys

from services.common.artifacts import write_json
from services.tooling.providers import PROVIDER_ENV, provider_config
from ..base import BaseExecutor


class AsPExecutor(BaseExecutor):
    def __init__(self, process_runner=None, *, runner_python=None, provider=None):
        super().__init__(process_runner)
        self.provider = provider_config(provider)
        self.runner_python = runner_python or sys.executable
        if os.path.dirname(self.runner_python):
            self.runner_python = str(Path(self.runner_python).expanduser().resolve())

    def execute(self, arguments, output_dir, *, benchmark, usage_channel, cancel_event=None, metered=True):
        arguments = dict(arguments)
        context = arguments.pop("_context", {})
        root = Path(output_dir).resolve()
        arguments["benchmark"] = benchmark.benchmark
        env = {**benchmark.runtime_env(), "PHYSICAL_RSI_BENCHMARK": benchmark.benchmark,
               PROVIDER_ENV: json.dumps(provider_config(self.provider, arguments.get("provider")))}

        def run_environment(args, directory, episode_context, stopped):
            request = directory / "input" / "request.json"
            request.parent.mkdir(parents=True, exist_ok=True)
            write_json(request, {"arguments": args, "context": episode_context})
            return self.run_native(["--request", str(request)], directory,
                entrypoint="services.robot_server.executors.asp.worker", python=benchmark.python_executable,
                env=env, context=episode_context, usage_channel=usage_channel, cancel_event=stopped)

        if not metered:
            from .worker import run_trial

            return run_trial(arguments, root, context, cancel_event, run_environment, self.runner_python)
        result = run_environment(arguments, root, context, cancel_event)
        result["feedback"] = [
            {"run_dir": path.parent.relative_to(root).as_posix(), **json.loads(path.read_text(encoding="utf-8"))}
            for path in sorted(root.rglob("feedback.json"))]
        return result
