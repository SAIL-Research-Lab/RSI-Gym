"""Run one upstream workspace session on a Gym training job or evaluation trial."""
import argparse
from contextlib import ExitStack, suppress
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from adapters.asp.run import TrainingRobotJob
from adapters.runtime.codex_config import codex_headers, codex_limits, codex_settings
from clients.http import RequestError
from clients.robot import TERMINAL_JOB_STATES, RobotClient, job_feedback
from clients.tasks import task_identity
from services.common.telemetry import HEADER, current_context
from .workspace import UPSTREAM_ROOT, freeze_harness, stage_agent_workspace


class PlaygroundClient(RobotClient):
    def start_control(self, arguments, **kwargs):
        # An expired Playground job must queue for a new worker. Startup has its
        # own timeout. Restore the snippet's remaining time before env.reset.
        timer = signal.setitimer(signal.ITIMER_REAL, 0)
        try:
            return super().start_control(arguments, **kwargs)
        finally:
            signal.setitimer(signal.ITIMER_REAL, *timer)


def configure_agent(directory, config):
    """Stage only the Gym gateway route for the agent container."""
    url = config["llm"]["sandbox_url"]
    directory.mkdir()
    os.environ["EMBODIEDEVO_CODEX_HOME"] = str(directory)
    if config["llm"].get("protocol") == "anthropic":
        # Upstream stages a Codex home for both presets. Never copy the user's home.
        (directory / "config.toml").touch()
        context = current_context()
        context.pop("request_id", None)
        return {
            "ANTHROPIC_BASE_URL": url.rstrip("/").removesuffix("/v1"),
            "ANTHROPIC_API_KEY": "physical-rsi-gateway",
            "ANTHROPIC_CUSTOM_HEADERS": f"{HEADER}: {json.dumps(context)}",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        }
    (directory / "config.toml").write_text(
        'model_provider = "physical_rsi"\n'
        '[model_providers.physical_rsi]\n'
        'name = "Physical RSI"\n'
        f'base_url = {json.dumps(url)}\n'
        'wire_api = "responses"\n'
        'supports_websockets = false\n'
        f'http_headers = {codex_headers(config["llm"]["model"])}\n',
        encoding="utf-8",
    )
    return {}


def serve(session, cfg, socket_dir, agent_env):
    from orchestrator.session import ExecutionTimeout
    from orchestrator.session_client import receive, send
    from orchestrator.session_runner import agent_command, stop_process

    address = socket_dir / "session.sock"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(address))
        address.chmod(0o600)
        listener.listen()
        listener.settimeout(0.5)
        container, command = agent_command(cfg, session.run, socket_dir, session.phase)
        # Native home staging only copies a subset of Codex settings.
        if cfg.agent.preset == "codex":
            for override in codex_limits().splitlines():
                command[-1:-1] = ["-c", override]
        else:
            index = command.index(cfg.agent.image)
            command[index:index] = [part for k, v in agent_env.items() for part in ("--env", f"{k}={v}")]
            # Non-interactive acceptEdits alone rejects the session client.
            command[-1:-1] = ["--allowedTools=Bash"]
        # The Gym agent connects directly to the platform gateway.
        proxy_variables = {"HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY"}
        for index in reversed(range(1, command.index(cfg.agent.image))):
            if command[index - 1] == "--env" and command[index].partition("=")[0] in proxy_variables:
                del command[index - 1:index + 1]
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            while not session.closed and process.poll() is None:
                try:
                    connection, _ = listener.accept()
                except TimeoutError:
                    remaining = session.status()["seconds_remaining"]
                    if remaining is not None and remaining <= 0:
                        session.closed, session.reason = True, "time_budget"
                    continue
                with connection, suppress(ConnectionError, TimeoutError):
                    connection.settimeout(10)
                    with connection.makefile("rwb") as stream:
                        request = receive(stream)
                        try:
                            response = session.handle(request)
                        except (ValueError, PermissionError, RequestError, ExecutionTimeout) as exc:
                            response = {"ok": False, "error": str(exc), "status": session.status()}
                        session.record_rpc(request, response)
                        send(stream, response)
                if session.phase == "test" and session.env.done and not session.closed:
                    session.closed, session.reason = True, "official_episode_end"
            if not session.closed:
                session.closed = True
                session.valid = process.returncode == 0
                session.reason = "agent_exited" if session.valid else "agent_failed"
            session.save()
        finally:
            try:
                if process.poll() is None:
                    removed = subprocess.run(["docker", "rm", "-f", container],
                                             capture_output=True, text=True, timeout=30)
                    if removed.returncode and process.poll() is None:
                        raise RuntimeError(f"Could not remove the EmbodiedEvo agent: {removed.stderr.strip()}")
            finally:
                stop_process(process)


def execute(request):
    sys.path.insert(0, str(UPSTREAM_ROOT))
    from orchestrator.config import Agent
    from orchestrator.session import Session
    from .session import GymCodeTask

    class GymSession(Session):
        robot_job = None

        def status(self):
            status = super().status()
            if self.robot_job is not None:
                status["robot_job"] = self.robot_job
                status["observation_stale"] = self.robot_job["status"] in TERMINAL_JOB_STATES
            return status

        def handle(self, request):
            operation = request.get("op")
            self.robot_job = None
            if training_job is not None and operation in ("status", "finish"):
                feedback = job_feedback(self.env.control.status())
                if operation == "status" or feedback["status"] in TERMINAL_JOB_STATES:
                    self.robot_job = feedback
                if operation == "finish" and feedback["status"] == "failed":
                    self.env.success = self.env.terminated = False
                    self.env.truncated = True
            return super().handle(request)

    config = json.loads(Path(request["config"]).read_text(encoding="utf-8"))
    output, workspace = Path(request["output_dir"]), Path(request["workspace"])
    task = request["task"]
    claude = config["llm"].get("protocol") == "anthropic"
    settings = config["llm"] if claude else codex_settings()
    agent = Agent(preset="claude" if claude else "codex", model=settings["model"],
                  reasoning_effort=settings.get("reasoning_effort"),
                  timeout_sec=None, isolation="docker",
                  image="embodiedevo-agent:claude" if claude else "embodiedevo-agent:latest",
                  network="filtered", cpus=4, memory_mb=8192)
    cfg = SimpleNamespace(agent=agent, baseline=False)
    exploring = request["explore"]
    phase = "playground" if exploring else "test"
    output.mkdir(parents=True)
    stage_agent_workspace(cfg, output, workspace, phase=phase, task_name=task["task_name"],
                          recipe_dir=config["method"].get("recipe_dir", config["tasks"].get("recipe_dir")))

    client = PlaygroundClient if exploring else RobotClient
    robot = client(config["services"]["robot"])
    training_job = None
    with ExitStack() as resources:
        if "robot_job" in request:
            control = robot.bind_control(request["robot_job"])
        else:
            training_job = TrainingRobotJob(robot, {**task_identity(task), "seed": request["seed"]})
            control = training_job.control
            resources.callback(training_job.close)
        socket_dir = Path(resources.enter_context(TemporaryDirectory(prefix="embodiedevo-")))
        agent_env = configure_agent(socket_dir / "provider", config)
        env = GymCodeTask(control, training_job=training_job)
        session = GymSession(env, output, phase=phase, seed=request["seed"], budget=100,
                             seconds=None, execution_seconds=1200, fps=env.fps)
        serve(session, cfg, socket_dir, agent_env)
    if session.valid and exploring:
        freeze_harness(session.workspace, workspace)
    return int(not session.valid)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    request = json.loads(parser.parse_args(argv).request.read_text(encoding="utf-8"))

    def stop(signum, _frame):
        signal.signal(signum, signal.SIG_IGN)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    try:
        return execute(request)
    finally:
        result = Path(request["output_dir"]) / "session-result.json"
        if result.is_file():
            shutil.copyfile(result, request["result_path"])


if __name__ == "__main__":
    raise SystemExit(main())
