"""Shared native-process setup for robot executors."""
import json
from pathlib import Path

from execution import LocalExecution


class BaseExecutor:
    """Run a native entrypoint with the selected environment, metering and logs."""

    def __init__(self, process_runner=None):
        self.process_runner = LocalExecution() if process_runner is None else process_runner

    def run_native(self, arguments, output_dir, *, entrypoint, python, env,
                   context, usage_channel=None, cancel_event=None, worker_setup=None, check=None):
        """Launch a trusted module exporting main(); arguments are already prepared by the caller."""
        output_dir = Path(output_dir).resolve()
        env = dict(env)
        env["PHYSICAL_RSI_CONTEXT"] = json.dumps(context)
        env["PHYSICAL_RSI_METERED"] = "1" if usage_channel is not None else "0"
        if usage_channel is not None:
            env.update(usage_channel.env)
        else:
            env.pop("PHYSICAL_RSI_USAGE_URL", None)

        def poll():
            if usage_channel is not None:
                usage_channel.check()
            if check is not None:
                check()

        bootstrap = output_dir / "input" / "worker.py"
        bootstrap.parent.mkdir(parents=True, exist_ok=True)
        setup = ""
        if worker_setup is not None:
            module, name = worker_setup.split(":", 1)
            setup = f"from {module} import {name}\n{name}()\n"
        bootstrap.write_text(setup +
            f"if __name__ == '__main__':\n    from {entrypoint} import main\n"
            "    raise SystemExit(main())\n", encoding="utf-8")
        with (output_dir / "stdout.log").open("w", encoding="utf-8") as stdout, \
                (output_dir / "stderr.log").open("w", encoding="utf-8") as stderr:
            outcome = self.process_runner.run(
                {"command": [python, str(bootstrap), *arguments], "entrypoint": entrypoint,
                 "cwd": str(output_dir), "env": env,
                 "process_record": str(output_dir / "process.json")},
                {"execution_id": context.get("job_id", output_dir.name), "output_dir": str(output_dir)},
                stdout, stderr, cancel_event=cancel_event,
                check=poll if usage_channel is not None or check is not None else None)
        return {"exit_code": outcome.returncode}
