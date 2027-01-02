"""Run Claude Code for HarnessPAI and adapt its events to the round transcript."""
import asyncio
from contextlib import suppress
import json
import os
from pathlib import Path
import signal
import sys
import tempfile

from adapters.runtime.runners.base import native_model_binding
from services.common.telemetry import HEADER, append_record, child_context, utc_now


async def _messages(stream, events, result, record):
    # Persist tool identities as they arrive, even if the final result never arrives.
    async for line in stream:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("type") == "result":
            result.update(event)
            for denial in event.get("permission_denials", []):
                record("permission_denied", tool=denial.get("tool_name"), tool_id=denial.get("tool_use_id"))
        elif event.get("type") in ("assistant", "user"):
            for block in event["message"].get("content", []):
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_use":
                    inputs = block.get("input") or {}
                    item = {"type": block["name"]}
                    if block["name"] == "Bash":
                        item = {"type": "command_execution", "command": inputs.get("command", "")}
                    events.append({"type": "item.completed", "item": item})
                    record("tool_use", tool=block["name"], tool_id=block.get("id"),
                           path=inputs.get("file_path") or inputs.get("path"),
                           description=(inputs.get("description") or "")[:180])
                elif block.get("type") == "tool_result":
                    record("tool_result", tool_id=block.get("tool_use_id"), error=bool(block.get("is_error")))


async def run_claude(prompt, *, cwd, model, sandbox, ephemeral, timeout_s, verbose,
                     base_url, config_dir, read_dirs=(), harbor=False, confirming=False):
    command = ["claude", "--print", "--verbose", "--output-format", "stream-json",
               "--model", model, "--setting-sources", "", "--strict-mcp-config",
               "--permission-mode", "dontAsk"]
    if ephemeral:
        command.append("--no-session-persistence")
    tools = "Read,Glob,Grep,Bash,TodoWrite"
    allowed = ["Bash"]
    for path in map(Path, read_dirs):
        suffix = "" if path.is_file() else "/**"
        allowed.append(f"Read(/{path.resolve()}{suffix})")
    shell_sandbox = {"enabled": True, "failIfUnavailable": True, "allowUnsandboxedCommands": False}
    if harbor:
        # An unprivileged Harbor container cannot mount a second /proc.
        shell_sandbox["enableWeakerNestedSandbox"] = True
    if sandbox == "workspace-write":
        tools += ",Edit,Write"
        allowed.extend(["Edit(./**)", "Write(./**)"])
        if Path(cwd).name == "candidate" and not confirming:
            command.extend(["--append-system-prompt",
                "You are in one timed HarnessPAI coding turn. Work directly in the supplied target files. "
                "The task, framework template, API and graph plan are already in the prompt. "
                "Read the relevant targets together, then make a concrete Edit or Write immediately. "
                "On a fresh task implement an executable policy first. On resume make a focused fix using "
                "the latest round report. Use the task contract and feedback as supplied. "
                "Do not look for simulator assets, BDDL, old video or image files. "
                "Limit shell use to reading the listed files together and checking syntax. "
                "Do not simulate episodes, create mock tools or run extra tests. The framework performs "
                "preflight and tests the strategy in the simulator immediately after you return. "
                "Wrap up as soon as the strategy and its entry point are implemented."])
    else:
        shell_sandbox["filesystem"] = {"denyWrite": [str(Path(cwd).resolve())]}
    settings = {"sandbox": shell_sandbox, "permissions": {"allow": allowed}}
    # A timeout review already includes the package and needs no filesystem access.
    if confirming:
        # The default coding role still asks for shell actions with an empty tool list.
        command.extend(["--system-prompt",
                        "Perform a static review of the Python source supplied in the message. "
                        "All input is inline. No tools are available. Respond in plain text only. "
                        "Put READY or BLOCKED alone on the first line, then give one sentence of evidence."])
    command.extend(["--settings", json.dumps(settings), "--tools", "" if confirming else tools])

    binding = native_model_binding({"protocol": "anthropic", "base_url": base_url})
    context = child_context()
    context.pop("request_id")
    env = {**os.environ, "ANTHROPIC_BASE_URL": binding["base_url"],
           "ANTHROPIC_API_KEY": "physical-rsi-gateway",
           "ANTHROPIC_CUSTOM_HEADERS": f"{HEADER}: {json.dumps(context)}",
           "CLAUDE_CONFIG_DIR": str(config_dir), "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
           "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}
    env.pop("ANTHROPIC_AUTH_TOKEN", None)
    # Harbor provides its own Claude CLI and socat built for the container's libraries.
    if not harbor:
        env["PATH"] = os.pathsep.join((str(Path(sys.executable).parent), env.get("PATH", "")))

    def record(kind, **fields):
        append_record(Path(config_dir).parent / "claude.stream.jsonl",
                      {"at": utc_now(), "span_id": context["span_id"], "event": kind, **fields})

    timed_out = False
    events = []
    result = {}
    record("start", sandbox=sandbox)
    with tempfile.TemporaryFile() as stdin, tempfile.TemporaryFile() as errors:
        stdin.write(prompt.encode())
        stdin.seek(0)
        process = await asyncio.create_subprocess_exec(
            *command, cwd=cwd, env=env, stdin=stdin, stdout=asyncio.subprocess.PIPE,
            stderr=errors, start_new_session=True, limit=32 * 1024 * 1024)
        completion = asyncio.gather(_messages(process.stdout, events, result, record), process.wait())
        try:
            await asyncio.wait_for(asyncio.shield(completion), timeout_s)
        except asyncio.TimeoutError:
            timed_out = True
        finally:
            if not completion.done() or completion.cancelled() or completion.exception():
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
            await process.wait()
            await completion
        errors.seek(0)
        stderr = errors.read()
    ok = not timed_out and process.returncode == 0 and result.get("subtype") == "success" and not result.get("is_error")
    record("finish", ok=ok, timed_out=timed_out, returncode=process.returncode)
    last_text = result.get("result", "") if ok else ""
    usage = result.get("usage", {})
    stderr_text = stderr.decode("utf-8", errors="replace").strip()
    if ok:
        events.append({"type": "item.completed", "item": {"type": "agent_message", "text": last_text}})
        events.append({"type": "turn.completed", "usage": usage})
    else:
        reason = f"Claude Code timed out after {timeout_s}s" if timed_out else (
            "\n".join(result.get("errors", [])) or result.get("result") or result.get("subtype"))
        stderr_text = "\n".join(filter(None, (reason, stderr_text))) or "Claude Code exited without a result"
        events.append({"type": "item.completed", "item": {"type": "error", "message": stderr_text}})
        if verbose:
            print(stderr_text, file=sys.stderr, flush=True)
    return {"ok": ok, "timed_out": timed_out, "last_text": last_text, "usage": usage,
            "events": events, "stderr": stderr_text, "returncode": process.returncode}
