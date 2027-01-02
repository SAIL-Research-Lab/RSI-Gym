"""Read native registries in their Python environment, without creating a simulator."""
import argparse
import json
from pathlib import Path
import sys

from execution import LocalExecution

from . import BENCHMARKS, build_wrapper


def request_task(wrapper, *, suite, task_name):
    """Look up one named task in its configured native runtime."""
    if (not isinstance(suite, str) or not suite.strip()
            or not isinstance(task_name, str) or not task_name.strip()):
        raise ValueError("suite and task_name must be nonempty strings")
    if Path(wrapper.python_executable).resolve() == Path(sys.executable).resolve() and not wrapper.variables:
        try:
            return wrapper.feedback(wrapper.get_task(suite, task_name))["task"]
        except ValueError:
            raise
        except Exception as exc:
            raise RuntimeError(f"task lookup failed for {wrapper.benchmark}: {exc}") from exc
    arguments = [f"--suite={suite}", f"--task-name={task_name}"]
    result = LocalExecution({"timeout_sec": 60}).capture({
        "command": [wrapper.python_executable, "-X", "utf8", "-m",
                    "services.robot_server.backends.query", wrapper.benchmark, *arguments],
        "cwd": str(Path(__file__).resolve().parents[3]), "env": wrapper.runtime_env()})
    lines = [line for line in result.stdout.splitlines() if line.startswith("PHYSICAL_RSI_RESULT=")]
    if len(lines) != 1:
        raise RuntimeError(f"native task query returned no unambiguous result: {result.stderr[-2000:]}")
    try:
        data = json.loads(lines[0].split("=", 1)[1])
    except json.JSONDecodeError as exc:
        raise RuntimeError("native task query returned invalid JSON") from exc
    if isinstance(data, dict) and "error_type" in data:
        error = ValueError if data["error_type"] == "ValueError" else RuntimeError
        raise error(data["error"])
    if result.returncode:
        raise RuntimeError(f"native task query failed: {result.stderr[-2000:]}")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=tuple(BENCHMARKS))
    parser.add_argument("--suite", required=True)
    parser.add_argument("--task-name", required=True)
    args = parser.parse_args(argv)
    status = 0
    try:
        wrapper = build_wrapper({"backend": args.benchmark})
        result = request_task(wrapper, suite=args.suite, task_name=args.task_name)
    except ValueError as exc:
        result, status = {"error_type": "ValueError", "error": str(exc)}, 1
    except Exception as exc:
        result, status = {"error_type": type(exc).__name__, "error": str(exc)}, 1
    print("PHYSICAL_RSI_RESULT=" + json.dumps(result, ensure_ascii=False))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
