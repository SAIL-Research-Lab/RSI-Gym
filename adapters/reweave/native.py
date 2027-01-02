"""ReWeave entry point in the AsP worker's isolated method interpreter."""
import argparse
import json
import os
from pathlib import Path

from services.common.artifacts import write_json
from services.common.telemetry import HEADER, current_context


def prepare_request(request):
    config = json.loads(Path(request["config"]).read_text(encoding="utf-8"))
    method, llm = config["method"], config["llm"]
    if llm["protocol"] != "anthropic":
        raise ValueError("ReWeave requires an Anthropic Gym route")
    sandbox = config.get("sandbox", {})
    services = sandbox.get("services", {}) if sandbox.get("backend") == "harbor" else {}
    workspace = Path(request["workspace"]).resolve()
    if not (workspace / "reweave").is_dir():
        raise ValueError("missing ReWeave workspace")
    # Only the Gym gateway receives model requests. Never reuse a host login.
    context = {k: v for k, v in current_context().items() if k != "request_id"}
    url = services.get("llm", llm["base_url"]).rstrip("/").removesuffix("/v1")
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)
    os.environ.update(REWEAVE_REPO_ROOT=str(workspace), ANTHROPIC_BASE_URL=url,
                      ANTHROPIC_API_KEY="physical-rsi-gateway",
                      ANTHROPIC_CUSTOM_HEADERS=f"{HEADER}: {json.dumps(context)}")
    connections = {name: item["url"] for name, item in config["provider"].items()}
    connections["env"] = services.get("robot", config["services"]["robot"])
    connections["vla"] = connections[method["vla_provider"]]
    video_config = config.get("evaluation", {}) if request.get("robot_job") else config
    return {**request, "method": method, "model": llm["model"], "connections": connections,
            "video": video_config.get("video", False)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    path = parser.parse_args().request.resolve()
    request = json.loads(path.read_text(encoding="utf-8"))
    try:
        request = prepare_request(request)
        from .workspace import HARNESS

        if request["method"].get("evolution") and not request.get("robot_job"):
            from .evolution import evolve

            result = evolve(request, path)
        elif (Path(request["workspace"]) / HARNESS).is_file():
            from .evolution import replay

            result = replay(request)
        elif request.get("robot_job") and request["method"].get("evolution"):
            raise ValueError("cannot evaluate a missing ReWeave Harness")
        else:
            raise ValueError("expected configured search or a frozen ReWeave snapshot")
    except Exception as exc:
        write_json(request["result_path"], {"task": request["task"], "seed": request["seed"],
                                           "execution_ok": False, "error": f"{type(exc).__name__}: {exc}"})
        raise
    write_json(request["result_path"], result)
    return 0 if result["execution_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
