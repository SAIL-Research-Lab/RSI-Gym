"""Run one native RPent invocation inside its prepared workspace."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys

from adapters.runtime.codex_config import codex_settings
from services.common.artifacts import write_json
from services.common import components
from services.tooling import provider_config
from .compat.agent import configure_model, install_prompts, install_publishing, install_platform_mcp


def prepare_request(request):
    """Resolve native runtime inputs identically for training and evaluation."""
    config = json.loads(Path(request["config"]).read_text(encoding="utf-8"))
    method = {**config["method"], "mode": "explore" if request["explore"] else "evaluate"}
    sandbox = config.get("sandbox", {})
    in_container = sandbox.get("backend") == "harbor"
    services = sandbox.get("services", {}) if in_container else {}
    connections = {"env": services.get("robot", config["services"]["robot"])}
    connections.update({name: provider["url"] for name, provider in provider_config(config.get("provider")).items()})
    binding = config["llm"]
    video = (config.get("evaluation", {}).get("video", True) if request.get("robot_job")
             else config.get("video", True))
    return {**request, "method": method,
            "llm": {**binding, "base_url": services.get("llm", binding["base_url"])},
            "connections": connections, "video": video,
            "frozen_resources": config.get("frozen_resources", {}),
            "memory": str(Path(request["workspace"]) / "memory" / "gym")}


def native_arguments(request):
    """Translate the resolved method configuration into native CLI arguments."""
    method, binding = request["method"], request["llm"]
    model, effort = binding["model"], method["reasoning_effort"]
    if method["planner"] == "codex":
        settings = codex_settings()
        model, effort = settings["model"], settings["reasoning_effort"]
    elif method["planner"] == "api":
        model = f"{binding['protocol']}:{model}"
    arguments = ["--robot", "gym", "--platform-request", str(Path(request["output_dir"]) / "runtime.json"),
        "--planner", method["planner"], "--model", model,
        "--memory-profile", "local", "--memory-dir", request["memory"],
        "--output-dir", request["output_dir"], "--max-turns", str(method["max_turns"]),
        "--reasoning-effort", effort]
    if method["planner"] == "api":
        arguments += ["--base-url", binding["base_url"]]
    if request["explore"]:
        arguments += ["--explore", "--explore-sessions", str(method["explore_sessions"]),
                      "--explore-attempts-per-session", str(method["attempts_per_session"])]
    if "harness.memory" in request.get("frozen_resources", {}):
        arguments += ["--no-auto-merge-memory"]
    if method.get("planner_timeout_s") is not None:
        arguments += ["--planner-timeout-s", str(method["planner_timeout_s"])]
    return arguments


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    request = json.loads(parser.parse_args(argv).request.read_text(encoding="utf-8"))
    state = {"task": request["task"], "seed": request["seed"], "proposals": [],
             "mode": "explore" if request["explore"] else "evaluate", "exit_code": None}
    robot, cleanup_errors = None, []
    previous_argv = sys.argv
    try:
        request = prepare_request(request)
        native = Path(request["workspace"]).resolve()
        os.environ["RPENT_REPO_ROOT"] = str(native)
        sys.path.insert(0, str(native))
        cli = importlib.import_module("rpent.cli.main")
        robot = importlib.import_module("robots.gym")
        from adapters.rpent.run import RPentAdapter

        adapter = RPentAdapter()
        platform_prompt = adapter.platform_prompt if request["method"]["planner"] in {"claude_code", "codex"} else ""
        platform_prompt = "\n\n".join(filter(None, (platform_prompt, request.get("asp_prompt"),
            adapter.training_prompt if request["explore"] else "",
            components.prompt(request["frozen_resources"]))))
        benchmark = request["task"]["benchmark"]
        install_prompts(robot, native, platform_prompt, request["task"].get("environment_instructions", ""),
                        benchmark=benchmark)

        def publish(summary):
            receipt = adapter.propose(request["evaluation"], summary=summary)
            state["proposals"].append(receipt)
            # The agent receives registration evidence, never held-out metrics.
            return {"candidate_id": receipt["candidate_id"], "registered": receipt["registered"]}

        output = Path(request["output_dir"])
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "runtime.json", request)
        configure_model(request, output)
        install_platform_mcp(cli, request)
        if request["explore"]:
            install_publishing(cli, publish, frozen_memory="harness.memory" in request["frozen_resources"])
        sys.argv = ["rpent", *native_arguments(request)]
        state["exit_code"] = cli.main()
    except BaseException as exc:
        state["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        sys.argv = previous_argv
        if robot is not None:
            try:
                robot.close_runtime()
            except Exception as exc:
                cleanup_errors.append({"type": type(exc).__name__, "message": str(exc)})
        if cleanup_errors:
            state["cleanup_errors"] = cleanup_errors
        write_json(request["result_path"], state)
    return 1 if cleanup_errors else state["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
