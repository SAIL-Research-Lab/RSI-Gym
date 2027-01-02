"""Native method processes and coding-agent command construction."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys

from services.common.telemetry import utc_now, HEADER, headers as context_headers
from services.common.artifacts import write_json
from services.common import components
from adapters.runtime.records import claude_transcripts, archive_conversation
from execution import execution_backend, resolve_python
from adapters.runtime import freezing
from adapters.runtime.codex_config import CODEX_CONFIG
from services.tooling import PROVIDER_ENV, provider_config
from adapters.runtime.mcp import server_config


class NativeAgentProcess:
    """Execute one method command in the directory and context supplied by its caller."""

    def __init__(self, root: Path, *, sandbox: dict | None = None,
                 variables: dict | None = None, python: str | None = None):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.backend = (sandbox or {}).get("backend", "local")
        self.execution = execution_backend(sandbox, self.root)
        if self.backend == "harbor":
            self.execution.deployment["mounts"] = [*sandbox.get("mounts", []),
                {"source": CODEX_CONFIG, "target": f"{self.execution.runtime_path}/{CODEX_CONFIG}", "read_only": True}]
        self.python = resolve_python(python, self.execution, mounts=(sandbox or {}).get("mounts", []))
        self.variables = dict(variables or {})
        self.services = (sandbox or {}).get("services", {})

    def environment(self):
        return self.execution.environment(self.variables)

    def execute(self, manifest, build_spec, *, cancel_event=None, complete_event=None,
                check=None, attempts=None):
        """Save logs and execution state while the backend owns process termination."""
        output = Path(manifest["attempt_dir"])
        output.mkdir(parents=True, exist_ok=True)
        identity = manifest["attempt_id"]
        status = {**manifest.get("execution_metadata", {}), "experiment_id": manifest["context"]["experiment_id"],
                  "attempt_id": identity, "state": "running", "status": "running",
                  "backend": self.backend, "returncode": None, "stop_reason": None,
                  "started_at": utc_now(), "cleanup": {"backend": "not_started"},
                  "logs": {name: str(output / f"{name}.log") for name in ("stdout", "stderr")}, "errors": []}
        attempt = {"manifest": manifest, "status": status, "status_path": output / "execution.json",
                   "output_dir": output, "spec": None, "interrupted": None}
        if attempts is not None:
            attempts.append(attempt)
        write_json(attempt["status_path"], status)
        try:
            spec = attempt["spec"] = build_spec(manifest)
            frozen = components.bind(manifest.get("frozen_resources", {}), spec["cwd"])
            if frozen:
                spec["read_only_paths"] = list(dict.fromkeys([
                    *spec.get("read_only_paths", []),
                    *(path for paths in frozen.values() for path in paths)]))
                freezing.prepare(spec, {**manifest, "frozen_resources": frozen})
            spec.setdefault("process_record", str(output / "process.json"))
            spec["env"].update(PHYSICAL_RSI_CONTEXT=json.dumps(manifest["context"]),
                               PHYSICAL_RSI_JOB_DIR=str(output / ".jobs"))
            shared_root = spec["env"].get("PHYSICAL_RSI_SHARED_ARTIFACT_ROOT")
            if shared_root:
                spec["shared_paths"] = [shared_root]
            if manifest.get("evaluation_url"):
                spec["env"]["PHYSICAL_RSI_EVALUATION_URL"] = manifest["evaluation_url"]
            else:
                spec["env"].pop("PHYSICAL_RSI_EVALUATION_URL", None)
            spec["write_paths"] = list(dict.fromkeys([*spec.get("write_paths", []), str(output / ".jobs")]))
            if spec.get("runtime"):
                status["runtime"] = spec["runtime"]

            def on_start(update):
                status.update({key: value for key, value in update.items() if key != "cleanup"})
                status["cleanup"]["backend"] = update.get("cleanup", "pending")
                write_json(attempt["status_path"], status)

            with (output / "stdout.log").open("wb") as stdout, (output / "stderr.log").open("wb") as stderr:
                outcome = self.execution.run(spec, {"execution_id": identity, "output_dir": str(output)},
                    stdout, stderr, cancel_event, on_start, complete_event=complete_event, check=check)
            status["returncode"] = outcome.returncode
            if outcome.cancelled:
                status.update(status="cancelled", stop_reason="user_cancelled")
            elif outcome.completed or outcome.returncode == 0:
                status.update(status="exited", stop_reason="normal_exit")
            else:
                status.update(status="failed", stop_reason="nonzero_exit")
                status["errors"].append({"error_type": "RunnerExitError",
                    "error": f"native runner exited with status {outcome.returncode}; see {output}"})
        except KeyboardInterrupt as exc:
            status.update(status="cancelled", stop_reason="keyboard_interrupt")
            attempt["interrupted"] = exc
        except Exception as exc:
            status.update(status="failed", stop_reason="launch_or_execution_error")
            status["errors"].append({"error_type": type(exc).__name__, "error": str(exc)})
        finally:
            if status["cleanup"]["backend"] in {"pending", "unconfirmed"}:
                status["cleanup"]["backend"] = "unconfirmed"
                if not status["errors"]:
                    status["errors"].append({"error_type": "RuntimeError", "error": "execution backend cleanup unconfirmed"})
            status["state"] = ("cancelled" if status["status"] == "cancelled" else
                               "failed" if status["status"] == "failed" or status["errors"] else "completed")
            status.pop("pid", None)
            status.pop("start_token", None)
            status["finished_at"] = utc_now()
            write_json(attempt["status_path"], status)
        return attempt

    def report(self, attempt):
        """Return method-independent execution content."""
        status = attempt["status"]
        return {"attempt_id": status["attempt_id"],
                "state": status["state"], "errors": list(status["errors"]),
                "execution": {**{name: status[name] for name in
                    ("backend", "status", "returncode", "stop_reason", "cleanup", "logs")},
                    "record": str(attempt["status_path"])}}


def native_model_binding(settings):
    """Native Anthropic clients append /v1 themselves; service clients keep their URL."""
    binding = dict(settings)
    if binding.get("protocol") == "anthropic" and binding.get("base_url"):
        binding["base_url"] = binding["base_url"].removesuffix("/v1")
    return binding


def coding_agent_command(process, manifest, method):
    """Prepare coding CLI inputs, model headers and optional component freezing."""
    binding = native_model_binding({**manifest["llm"],
        **({"base_url": process.services["llm"]} if "llm" in process.services else {})})
    values = {"attempt_id": manifest["attempt_id"], "attempt_dir": manifest["attempt_dir"],
              "experiment_id": manifest["experiment_id"], "experiment_dir": manifest["experiment_dir"],
              **{name: binding[name] for name in ("model", "base_url") if name in binding}}

    def substitute(match):
        return values[match[1]]

    command = [re.sub(r"\{([A-Za-z_]\w*)\}", substitute, argument) for argument in method["runner"]]
    claude = Path(command[0]).name.lower() in {"claude", "claude.exe", "claude.cmd"}
    if claude:
        if process.backend == "harbor":
            command.extend(["--permission-mode", "bypassPermissions"])
        command.extend(["--allowedTools", "Bash,Read,Edit,Write,Agent,Skill,Monitor,mcp__platform__*",
                        "--add-dir", manifest["attempt_dir"]])
    env = process.environment()
    env[PROVIDER_ENV] = json.dumps(provider_config(manifest.get("config", {}).get("provider")))
    endpoint = {"openai": "OPENAI_BASE_URL", "anthropic": "ANTHROPIC_BASE_URL"}[binding["protocol"]]
    env[endpoint] = binding["base_url"]
    if binding["protocol"] == "anthropic":
        env.setdefault("ANTHROPIC_API_KEY", "physical-rsi-gateway")
        context = {name: value for name, value in manifest["context"].items() if name != "request_id"}
        custom = [line for line in env.get("ANTHROPIC_CUSTOM_HEADERS", "").splitlines()
                  if line.partition(":")[0].strip().lower() != HEADER]
        custom.extend(f"{name}: {value}" for name, value in context_headers(context).items())
        env["ANTHROPIC_CUSTOM_HEADERS"] = "\n".join(custom)
    env.update(PHYSICAL_RSI_URL=process.services.get("robot", manifest["service_url"]),
               PHYSICAL_RSI_EXPERIMENT_DIR=manifest["experiment_dir"],
               PHYSICAL_RSI_PYTHON=process.execution.python, PHYSICAL_RSI_NATIVE_PYTHON=process.python,
               GIT_CEILING_DIRECTORIES=str(Path(manifest["native_root"]).parent))
    if "task_file" in manifest:
        env["PHYSICAL_RSI_TASK_MAP"] = manifest["task_file"]
    env["PATH"] = manifest["client_bin"] + os.pathsep + env.get("PATH", "")
    env["PYTHONPATH"] = os.pathsep.join((process.execution.runtime_path,
        *manifest.get("python_paths", []), env.get("PYTHONPATH", "")))
    env["PHYSICAL_RSI_CONTEXT"] = json.dumps(manifest["context"])
    if claude:
        config = server_config(process.execution.python, env)
        command.extend(["--mcp-config", json.dumps({"mcpServers": {"platform": {"type": "stdio", **config}}})])
    command = [process.execution.python if argument == sys.executable else argument for argument in command]
    paths = [manifest["native_root"], *manifest.get("write_paths", [])]
    if "adapters.runtime.runners.codex" in command:
        for path in manifest.get("write_paths", []):
            command.extend(["--add-dir", path])
        paths.append(str(Path(manifest["attempt_dir"]) / "codex-home"))
    runtime = {}
    if claude:
        env["CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS"] = "0"
        env["BASH_MAX_TIMEOUT_MS"] = "604800000"
        transcript_dir = env.setdefault("CLAUDE_CONFIG_DIR", str(Path(env.get("HOME", Path.home())) / ".claude"))
        paths.append(transcript_dir)
        runtime["transcript_dir"] = transcript_dir
    prompt = "\n\n".join(filter(None, (manifest["prompt"], components.prompt(manifest.get("frozen_resources", {})))))
    return {"command": command, "cwd": manifest["native_root"], "env": env,
            "input": prompt, "write_paths": paths, "runtime": runtime}


def archive_coding_conversation(attempt):
    """Archive coding-agent transcripts separately from generic process execution."""
    manifest, status, spec = attempt["manifest"], attempt["status"], attempt["spec"]
    output = attempt["output_dir"]
    archive_conversation(output / "conversation.jsonl", claude_transcripts(
        manifest["attempt_id"], spec["env"].get("CLAUDE_CONFIG_DIR") if spec else None),
        prompt=spec["input"] if spec else manifest["prompt"],
        stdout=(output / "stdout.log").read_text(encoding="utf-8", errors="replace")
        if (output / "stdout.log").exists() else "")
    status["logs"]["conversation"] = str(output / "conversation.jsonl")
    write_json(attempt["status_path"], status)
