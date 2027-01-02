"""Method-independent Codex gateway binding."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from adapters.runtime.codex_config import codex_headers, codex_limits, codex_settings
from adapters.runtime.mcp import codex_overrides, server_config


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--attempt-dir", type=Path, required=True)
    parser.add_argument("--add-dir", type=Path, action="append", default=[])
    args = parser.parse_args(argv)
    executable = shutil.which("codex")
    if not executable:
        parser.error("Codex CLI is not installed or not on PATH")
    home = (args.attempt_dir / "codex-home").resolve()
    home.mkdir(parents=True, exist_ok=True)
    settings = codex_settings()
    provider = ('{name="Physical RSI", base_url=' + json.dumps(args.base_url)
                + ', wire_api="responses", http_headers=' + codex_headers(args.model) + '}')
    command = [executable, "exec"]
    command += ["--json", "--skip-git-repo-check", "--ignore-user-config",
                "-c", "model_reasoning_effort=" + json.dumps(settings["reasoning_effort"]),
                "-c", 'model_provider="physical_rsi"',
                "-c", "model_providers.physical_rsi=" + provider,
                "-c", 'approval_policy="never"',
                "-c", 'sandbox_mode="workspace-write"', "-m", settings["model"], "-"]
    if os.environ.get("PHYSICAL_RSI_URL"):
        # The shell's platform clients submit robot jobs and candidate evaluations over HTTP.
        command += ["-c", "sandbox_workspace_write.network_access=true"]
    if job_dir := os.environ.get("PHYSICAL_RSI_JOB_DIR"):
        args.add_dir.append(Path(job_dir))
    for path in args.add_dir:
        path.mkdir(parents=True, exist_ok=True)
        command += ["--add-dir", str(path.resolve())]
    config = server_config(os.environ.get("PHYSICAL_RSI_PYTHON", sys.executable), os.environ)
    for override in (*codex_limits(settings).splitlines(), *codex_overrides(config)):
        command += ["-c", override]
    if os.environ.get("PHYSICAL_RSI_CODEX_HOOKS"):
        hooks = json.loads(os.environ["PHYSICAL_RSI_CODEX_HOOKS"])
        command += ["--enable", "hooks", "--dangerously-bypass-hook-trust"]
        # Only platform-generated hooks are injected; the isolated user config stays ignored.
        for event, groups in hooks.items():
            handler = groups[0]["hooks"][0]
            value = ('[{matcher=' + json.dumps(groups[0]["matcher"]) + ',hooks=[{type="command",command='
                     + json.dumps(handler["command"]) + ',timeout=15}]}]')
            command += ["-c", f"hooks.{event}={value}"]
    env = {**os.environ, "CODEX_HOME": str(home)}
    process = subprocess.Popen(command, stdin=sys.stdin, stdout=subprocess.PIPE, env=env)
    try:
        for line in process.stdout:
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
        return process.wait()
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait()


if __name__ == "__main__":
    raise SystemExit(main())
