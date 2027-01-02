"""Execute the native LIBERO seed audit as a metered robot job."""
from .base import BaseExecutor

AUDIT_OPTIONS = {"suite", "task_name", "init_mode", "seeds", "held_out", "development"}


class AuditSeedingExecutor(BaseExecutor):
    def execute(self, arguments, output_dir, *, benchmark, usage_channel, cancel_event=None, metered=True):
        if benchmark.benchmark != "libero-pro":
            raise ValueError("the native audit_seeding script requires LIBERO-Pro")
        context = arguments.get("_context", {})
        command = [arguments["check"]]
        command += ["--" + name.replace("_", "-") + "=" + str(arguments[name])
                    for name in sorted(AUDIT_OPTIONS & arguments.keys()) if arguments[name] is not None]
        return self.run_native(
            command, output_dir, entrypoint="services.robot_server.executors.audit_seeding",
            python=benchmark.python_executable,
            env={**benchmark.runtime_env(), "PHYSICAL_RSI_BENCHMARK": benchmark.benchmark}, context=context,
            usage_channel=usage_channel, cancel_event=cancel_event,
            worker_setup="services.robot_server.executors.audit_seeding:prepare_worker")


def prepare_worker():
    """Meter the environments owned by the native audit."""
    from cap_harness.libero.adapter import LiberoAdapter
    from cap_harness.libero.registry import LiberoSuiteRegistry
    from services.robot_server.backends.base import meter_adapter

    loader = LiberoSuiteRegistry.get_init_states
    def get_init_states(self, task):
        return list(loader(self, task))
    LiberoSuiteRegistry.get_init_states = get_init_states
    meter_adapter(LiberoAdapter, "_create_environment")


def main(argv=None):
    import argparse
    import sys

    from cap_harness.libero.audit import main as native_main
    from services.robot_server.backends.libero import LiberoProWrapper

    # Resolve inside the native process, after robot.variables/runtime_env apply.
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--task-name", required=True)
    args, remaining = parser.parse_known_args(argv)
    task = LiberoProWrapper(benchmark="libero-pro").get_task(args.suite, args.task_name)
    original = sys.argv
    try:
        sys.argv = [original[0], *remaining, f"--suite={args.suite}", f"--task-id={task.task_id}"]
        return native_main()
    finally:
        sys.argv = original
