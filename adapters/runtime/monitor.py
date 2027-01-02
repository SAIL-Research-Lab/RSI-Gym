"""Read existing experiment evidence into a terminal panel; never drive the experiment."""
from collections import Counter, deque
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shlex
from threading import Event, Thread
import time

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.text import Text

from services.common.config import load_config
from services.common.artifacts import open_regular
from .records import claude_transcripts


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def short_path(value):
    path = str(value).replace("\\", "/")
    if "/workspace/" in path:
        path = path.split("/workspace/", 1)[1]
    parts = path.rstrip("/").split("/")
    return "/".join(parts[-2:]) if len(parts) > 2 else path


def tool_summary(name, arguments):
    if name in {"Read", "Write", "Edit", "MultiEdit"}:
        return ("READ" if name == "Read" else "EDIT", f"{name}: {short_path(arguments.get('file_path', 'file'))}")
    if name in {"Glob", "Grep"}:
        return "SEARCH", f"{name}: {arguments.get('pattern', '')}"
    if name == "Bash":
        command = arguments.get("command", "")
        try:
            lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
            lexer.whitespace_split = True
            tokens = list(lexer)
            # Display the first actual command after cwd/environment setup, never execute it.
            segments, segment = [], []
            for token in tokens + [";"]:
                if token in {"&&", "||", ";", "|"}:
                    if segment:
                        segments.append(segment)
                    segment = []
                else:
                    segment.append(token)
            tokens = next((part for part in segments if part[0] not in {"cd", "export"}), [])
            while tokens and (tokens[0] == "env" or re.match(r"^[A-Za-z_]\w*=", tokens[0])):
                tokens.pop(0)
        except ValueError:
            tokens = []
        label = "RUN"
        if any(token.endswith("/cap-harness") or token == "cap-harness" for token in tokens) and any(
                word in tokens for word in ("run", "run-batch")):
            label = "TEST"
        elif any(word.endswith("/run_validation.py") or word == "run_validation.py" for word in tokens):
            label = "VALIDATE"
        detail = arguments.get("description")
        if not detail:
            if "-c" in tokens:
                tokens = tokens[:tokens.index("-c") + 1] + ["<inline code>"]
            if "<<" in tokens:
                tokens = tokens[:tokens.index("<<")] + ["<inline script>"]
            detail = " ".join(short_path(token) if "/" in token else token for token in tokens[:8]) or "shell command"
        return label, f"Run: {detail}"
    return name.upper(), f"{name}: {arguments.get('description', '')}".rstrip(": ")


def result_summary(name, value, error):
    lines = [line.strip() for line in str(value).splitlines() if line.strip()]
    if error:
        reason = next((line for line in reversed(lines) if re.search(r"error|exception|failed|exit code|timed out|denied", line, re.I)),
                      lines[-1] if lines else "No error details")
        return f"{name} failed: {reason[:180]}"
    exit_line = next((line for line in lines if re.match(r"(?:Exit code|Process exited with code)\b", line, re.I)), None)
    return f"{name} completed" + (f" · {exit_line}" if exit_line else "")


class Dashboard:
    def __init__(self, root, config, *, panel=True, console=None):
        self.root, self.config = Path(root), config
        self.console = console or Console()
        self.panel = panel and self.console.is_terminal and os.environ.get("TERM") != "dumb"
        self.started = self.activity = time.time()
        self.attempt = None
        self.offsets, self.pending, self.jobs, self.job_tasks = {}, {}, {}, {}
        self.requests, self.episodes = set(), set()
        self.passed_tasks = set()
        self.usage, self.calls = Counter(), 0
        self.events, self.buffer = deque(maxlen=100), []
        self.state, self.current = "starting", "Waiting for Agent startup"
        self.latest_task = ("", None)
        self.status, self.log = {}, None
        self.stop = Event()
        self.secrets = [value for key, value in os.environ.items()
                        if key.endswith(("KEY", "TOKEN", "SECRET")) and len(value) >= 8]

    def clean(self, value):
        text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", str(value))
        text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text)
        for secret in sorted(self.secrets, key=len, reverse=True):
            text = text.replace(secret, "<redacted>")
        return text

    def emit(self, source, message, *, error=False, summary=None, label=None):
        record = {"time": datetime.now().astimezone().isoformat(timespec="seconds"),
                  "source": source, "message": self.clean(message), "error": error}
        if summary is not None:
            record["summary"] = self.clean(summary)
        if label:
            record["label"] = label
        self.activity = time.time()
        self.events.append(record)
        if self.log:
            self.log.write(json.dumps(record, ensure_ascii=False) + "\n")
            self.log.flush()
        else:
            self.buffer.append(record)
        if not self.panel:
            self.console.print(self.event_text(record))

    def lines(self, path):
        """Keep partial UTF-8/JSON lines for the next poll, including after truncation."""
        try:
            with open_regular(path) as stream:
                offset = self.offsets.get(path, 0)
                if path.stat().st_size < offset:
                    offset = self.offsets[path] = 0
                stream.seek(offset)
                while line := stream.readline():
                    if not line.endswith(b"\n"):
                        break
                    self.offsets[path] = stream.tell()
                    yield line.decode("utf-8", errors="replace").rstrip()
        except OSError:
            return

    def agent_event(self, event, agent="main"):
        if not isinstance(event, dict):
            return
        sdk_role = {"AssistantMessage": "assistant", "UserMessage": "user"}.get(event.get("type"))
        message = event if sdk_role else event.get("message", {})
        if not isinstance(message, dict):
            return
        content = message.get("content", [])
        if sdk_role == "user" and message.get("parent_tool_use_id"):
            content = [{"type": "tool_result", "tool_use_id": message["parent_tool_use_id"], "content": content}]
        if not isinstance(content, list):
            return
        if sdk_role and event.get("error"):
            self.emit("agent", f"Claude Agent SDK error: {event['error']}", error=True)
        for block in content:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            # RPent serializes SDK dataclasses; nested blocks have fields but no type tag.
            if sdk_role and not kind:
                if "tool_use_id" in block:
                    kind = "tool_result"
                elif "id" in block and "name" in block and "input" in block:
                    kind = "tool_use"
                elif "thinking" in block:
                    kind = "thinking"
                elif "text" in block:
                    kind = "text"
            if kind in {"text", "thinking"} and (sdk_role or event.get("type")) == "assistant":
                text = block.get("thinking" if kind == "thinking" else "text", "")
                if not text.strip() or re.fullmatch(r"\s*<thinking>\s*</thinking>\s*", text):
                    continue
                self.emit("agent" if agent == "main" else agent, text,
                          error=bool(event.get("isApiErrorMessage")),
                          label="THINK" if kind == "thinking" else None)
            elif kind == "tool_use":
                arguments = block.get("input", {})
                name = block.get("name", "tool")
                detail = next((arguments[key] for key in ("command", "file_path", "description", "pattern")
                               if arguments.get(key)), "")
                label, summary = tool_summary(name, arguments)
                self.current = summary
                self.pending[block["id"]] = name
                self.emit("tool", f"{agent} · {name}: {detail}",
                          summary=f"{summary}" + (f" · {agent}" if agent != "main" else ""), label=label)
            elif kind == "tool_result":
                name = self.pending.pop(block.get("tool_use_id"), "tool")
                result = block.get("content", "")
                if isinstance(result, list):
                    result = "\n".join(item.get("text", "") for item in result if isinstance(item, dict))
                error = bool(block.get("is_error"))
                self.emit("result", f"{name}: {str(result)[:2000]}", error=error,
                          summary=result_summary(name, result, error))

    def codex_event(self, event):
        kind = event.get("type")
        item = event.get("item") or {}
        action = item.get("type")
        if kind == "error" or (kind == "item.completed" and action == "error") or kind == "turn.failed":
            self.emit("agent", event.get("message") or (event.get("error") or {}).get("message")
                      or item.get("message") or "Codex turn failed", error=True)
        elif action in {"command_execution", "command_executed"}:
            command = item.get("command", "")
            try:
                args = shlex.split(command)
            except ValueError:
                args = []
            if len(args) >= 3 and Path(args[0]).name in {"bash", "sh", "zsh"} and args[1] in {"-c", "-lc", "-cl"}:
                command = args[2]
            label, summary = tool_summary("Bash", {"command": command})
            if kind == "item.completed" and (code := item.get("exit_code")) is not None:
                summary = f"Exit {code} · {summary.removeprefix('Run: ')}"
            self.codex_tool(kind, item, label, summary)
        elif action in {"mcp_tool_call", "collab_tool_call"}:
            tool = item.get("tool") or "tool"
            if action == "mcp_tool_call":
                self.codex_tool(kind, item, "MCP", f"{item.get('server') or 'MCP'}.{tool}")
            else:
                name = {"spawn_agent": "Start agent", "send_input": "Send to agent", "wait": "Wait for agents",
                        "close_agent": "Close agent", "resume_agent": "Resume agent"}.get(tool, tool)
                self.codex_tool(kind, item, "AGENTS", name)
        elif kind == "item.completed" and action in {"file_change", "patch"}:
            paths = ", ".join(short_path(change["path"]) for change in (item.get("changes") or []))
            self.emit("tool", f"Files: {paths or 'patch'}", label="EDIT", error=item.get("status") == "failed")
        elif kind == "item.completed" and action in {"agent_message", "reasoning"}:
            text = item.get("text")
            if isinstance(text, str) and text.strip():
                self.emit("agent", text, label="THINK" if action == "reasoning" else None)

    def codex_tool(self, kind, item, label, summary):
        identity = item.get("id")
        if kind == "item.started":
            if identity is not None:
                self.pending[identity] = summary
            self.current = summary
            self.emit("tool", summary, label=label)
        elif kind == "item.completed":
            self.pending.pop(identity, None)
            error = item.get("error")
            if isinstance(error, dict):
                error = error.get("message")
            result = item.get("result")
            if isinstance(result, dict) and result.get("is_error"):
                error = error or "\n".join(part.get("text", "") for part in result.get("content", [])
                                           if isinstance(part, dict) and part.get("text"))
            status = item.get("status") or "completed"
            failed = bool(error) or status in {"failed", "declined"} or item.get("exit_code") not in (None, 0)
            self.current = f"{summary} · {'failed' if failed else status}"
            output = error or item.get("aggregated_output") or ""
            detail = result_summary(summary, output, True) if failed and output else self.current
            self.emit("result", detail, label=label, error=failed)

    def poll_agent(self):
        codex = self.attempt / "codex.stream.jsonl"
        transcripts = sorted(self.attempt.glob("native/*.stream.jsonl"))
        if codex.is_file():
            transcripts.insert(0, codex)
        if not transcripts:
            config_dir = self.config.get("method", {}).get("variables", {}).get("CLAUDE_CONFIG_DIR")
            config_dir = read_json(self.attempt / "execution.json").get("runtime", {}).get("transcript_dir") or config_dir
            transcripts = list(claude_transcripts(self.attempt.name, config_dir or os.environ.get("CLAUDE_CONFIG_DIR")))
        if not transcripts:
            for line in self.lines(self.attempt / "stdout.log"):
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    event = None
                if isinstance(event, dict) and event.get("type") in {
                    "thread.started", "turn.started", "turn.completed", "turn.failed",
                    "item.started", "item.updated", "item.completed", "error",
                }:
                    self.codex_event(event)
                    continue
                self.current = line
                self.emit("agent", line, error=line.startswith("[error]"))
        for path in transcripts:
            agent = path.stem if path.parent.name == "subagents" else "main"
            for line in self.lines(path):
                try:
                    event = json.loads(line)
                    if path == codex:
                        self.codex_event(event)
                    else:
                        self.agent_event(event, agent)
                except (ValueError, TypeError, AttributeError, KeyError):
                    continue
        for line in self.lines(self.attempt / "stderr.log"):
            self.emit("agent", line, error=bool(re.search(r"error|failed|exception", line, re.I)))

    def poll_requests(self):
        directory = Path(self.services.get("llm", {}).get("data_dir", "runs/llm-server")) / "requests"
        for path in directory.glob("*.jsonl"):
            if path in self.requests:
                continue
            for line in self.lines(path):
                try:
                    request = json.loads(line)
                except ValueError:
                    continue
                if request.get("context", {}).get("attempt_id") != self.attempt.name:
                    continue
                self.requests.add(path)
                if request.get("endpoint") != "/messages/count_tokens":
                    self.calls += 1
                    self.usage.update(request.get("usage", {}))
                if request.get("status") == "error":
                    status = request.get("http_status") or (429 if request.get("stop_reason") == "budget_exhausted"
                                                           else request.get("upstream_http_status"))
                    detail = f"HTTP {status} · " if status is not None else ""
                    self.emit("llm_server", f"Model request failed: {detail}"
                              f"{request.get('error_type', 'unknown')}", error=True)

    def record_episode(self, job, episode, identity):
        if identity in self.episodes or type(episode.get("task_success")) is not bool:
            return
        seed = episode.get("seed")
        if seed is None:
            return
        self.episodes.add(identity)
        args = job["arguments"]
        if episode["task_success"] and args.get("task_name") is not None:
            self.passed_tasks.add((args.get("benchmark"), args.get("suite"), args["task_name"]))
        self.emit("result", f"{args.get('suite')}/{args.get('task_name')} · "
                  f"seed {seed}: {'Task completed' if episode['task_success'] else 'Task unsuccessful'}",
                  label="PASS" if episode["task_success"] else "FAIL")

    def poll_jobs(self):
        directory = Path(self.services.get("robot", {}).get("data_dir", "runs/robot-server")) / "jobs"
        experiment_id = read_json(self.root / "experiment.json").get("experiment_id")
        for path in (directory / experiment_id).glob("*/*/job.json"):
            job = read_json(path)
            # Keep following known jobs until their final state, even after an attempt switch.
            if job.get("context", {}).get("attempt_id") != self.attempt.name and job.get("job_id") not in self.jobs:
                continue
            job_id, state = job["job_id"], job["status"]
            args = job["arguments"]
            state_changed = self.jobs.get(job_id) != state
            if state_changed:
                self.jobs[job_id] = state
                detail = f"{args.get('suite')}/{args.get('task_name')} · seeds {args.get('seeds', args.get('seed', 'unknown'))}"
                self.emit("robot_server", f"Job {job_id[:8]} {state} · {detail}" +
                          (f" · {job['error']}" if job.get("error") else ""), error=state == "failed")
                self.current = detail
                task = (args.get("benchmark"), args.get("suite"), args.get("task_name"))
                self.job_tasks[job_id] = task
                if job.get("queued_at", "") >= self.latest_task[0]:
                    self.latest_task = (job.get("queued_at", ""), task)
            # Collect live outcomes and one final pass after the native process stops.
            if state not in {"queued", "running"} and not state_changed:
                continue
            artifacts = path.parent / "artifacts"
            for outcome_path in artifacts.rglob("outcome.json"):
                outcome = read_json(outcome_path)
                identity = read_json(outcome_path.with_name("run.json"))
                self.record_episode(job, {**outcome, "seed": identity.get("seed")},
                                    (job_id, outcome_path.parent.relative_to(artifacts).as_posix()))

    def poll(self):
        latest = max(self.root.glob("attempts/*/execution.json"),
                     key=lambda path: read_json(path).get("started_at", ""), default=None)
        if latest is not None and latest.parent != self.attempt:
            if self.log:
                self.log.close()
            self.attempt = latest.parent
            self.pending.clear()
            self.log = (self.attempt / "events.jsonl").open("a", encoding="utf-8")
            for record in self.buffer:
                self.log.write(json.dumps(record, ensure_ascii=False) + "\n")
            self.buffer.clear()
            self.emit("exp", f"Session {self.attempt.parent.parent.name} · attempt {self.attempt.name}",
                      summary="Agent session started")
        log_dir = os.environ.get("PHYSICAL_RSI_SERVICE_LOG_DIR")
        if log_dir:
            for name in ("robot_server", "llm_server", "sam3", "vla", "pyroki", "graspnet", "curobo"):
                for line in self.lines(Path(log_dir) / f"{name}.log"):
                    if re.search(r'HTTP/[0-9.]+" 2[0-9]{2}', line):
                        continue
                    sync = re.search(r'"GET /v1/jobs/[^ /]+/files/([^ ?]+)(?:\?[^ ]*)? HTTP/[0-9.]+" 409\b', line)
                    if name == "robot_server" and sync and not re.search(r'ERROR|CRITICAL|Traceback', line):
                        self.emit(name, line, summary=f"File updated; sync will retry: {short_path(sync[1])}", label="SYNC")
                        continue
                    if (name == "llm_server" and re.search(r'"HEAD /api/hello HTTP/[0-9.]+" 404\b', line)
                            and not re.search(r'ERROR|CRITICAL|Traceback', line)):
                        self.emit(name, line, summary="Optional CLI probe returned 404", label="INFO")
                        continue
                    self.emit(name, line, error=bool(re.search(r'ERROR|CRITICAL|Traceback|HTTP/[0-9.]+" [45][0-9]{2}', line)))
        if self.attempt:
            self.status = read_json(self.attempt / "execution.json")
            state = self.status.get("state", "running")
            if self.state != state:
                self.state = state
                reason = "; ".join(error["error"] for error in self.status.get("errors", []))
                self.emit("exp", f"Status: {state}" + (f" · {reason}" if reason else ""),
                          error=state in {"failed", "error", "invalid"})
            self.poll_agent()
            self.poll_requests()
            self.poll_jobs()

    def event_text(self, event, *, latest=False):
        label = "ERROR" if event["error"] else event.get("label", {"robot_server": "ROBOT", "llm_server": "LLM",
                "sam3": "SAM3", "vla": "VLA", "pyroki": "PYROKI",
                "graspnet": "GRASPNET", "curobo": "CUROBO",
                "exp": "EXP", "tool": "TOOL", "result": "RESULT"}.get(event["source"], "AGENT"))
        style = {"ERROR": "bold white on red", "FAIL": "bold white on red", "PASS": "bold white on green",
                 "ROBOT": "cyan", "LLM": "green", "SAM3": "magenta", "VLA": "bright_magenta", "PYROKI": "blue",
                 "GRASPNET": "bright_yellow", "CUROBO": "bright_cyan",
                 "EXP": "yellow", "READ": "cyan", "EDIT": "magenta", "THINK": "dim cyan",
                 "SEARCH": "cyan", "TEST": "yellow", "VALIDATE": "yellow", "RUN": "magenta",
                 "MCP": "cyan", "AGENTS": "magenta"}.get(label, "white")
        text = Text(no_wrap=True, overflow="ellipsis")
        text.append(f"{event['time'][11:19]} ", style="dim")
        text.append(f" {label} ", style=style)
        text.append("  " + " ".join(event.get("summary", event["message"]).split())[:250],
                    style="red" if event["error"] else "default")
        if latest:
            text.pad_right(max(0, self.console.width - 4 - text.cell_len))
            text.stylize_before("on grey15")
        return text

    def render(self):
        elapsed = int(time.time() - self.started)
        active = sum(state in {"queued", "running"} for state in self.jobs.values())
        waiting = f"Waiting for simulation ({active} jobs)" if active else (
            "Tools running: " + ", ".join(set(self.pending.values())) if self.pending else "Waiting for model/Agent events")
        if self.state not in {"starting", "running"}:
            waiting = "Checking results" if self.state == "verifying" else "Attempt ended"
        status_style = "bold white on red" if self.state in {"failed", "error", "invalid", "crashed"} else (
            "bold white on green" if self.state == "completed" else "bold white on blue")
        header = Text("Status: ", no_wrap=True, overflow="ellipsis")
        header.append(f" {self.state.upper()} ", style=status_style)
        header.append(f" · {waiting}   Elapsed: {elapsed // 3600:02}:{elapsed // 60 % 60:02}:{elapsed % 60:02}\n")
        header.append(f"Action: {self.clean(self.current).replace(chr(10), ' ')[:150]}\n")
        header.append(f"Model: {self.config.get('llm', {}).get('model', 'unknown')} · Requests: {self.calls} · "
                      f"Tokens in/cache/out: {self.usage['input']}/{self.usage['cached_input']}/{self.usage['output']}\n")
        experiment = read_json(self.root / "experiment.json")
        tasks = experiment.get("tasks", [])
        names = {(task["benchmark"], task["suite"], task["task_name"]):
                 task["task_name"] for task in tasks}
        current_tasks = list(dict.fromkeys(self.job_tasks[job_id] for job_id, state in self.jobs.items()
                                          if state in {"queued", "running"}))
        if not current_tasks and self.latest_task[1] is not None:
            current_tasks = [self.latest_task[1]]
        if current_tasks:
            task_label = ", ".join(names.get(task, f"{task[1]}/{task[2]}") for task in current_tasks)
        elif len(names) == 1:
            task_label = next(iter(names.values()))
        else:
            selected = self.config.get("tasks", {}).get("names", [])
            task_label = selected[0] if len(selected) == 1 else "pending"
        header.append(f"Tokens total: {sum(self.usage.values()):,} · Last activity: {int(time.time() - self.activity)}s ago · Task: ")
        header.append(self.clean(task_label), style="bold")
        attempted = {task for task in self.job_tasks.values() if task[2] is not None}
        header.append(f"\nProgress: Tasks attempted: {len(attempted)} · Tasks passed: {len(self.passed_tasks)}")
        method = self.config.get("method", {}).get("name", "experiment")
        title = "RPent" if method == "rpent" else method.upper()
        top = Panel(header, title=Text(f"{title} · {self.root.name}"), border_style="cyan")
        height = len(self.console.render_lines(top, self.console.options, pad=False))
        recent = list(self.events)[-max(1, self.console.height - height - 2):]
        events = Text("\n").join(self.event_text(event, latest=index == len(recent) - 1)
                                 for index, event in enumerate(recent))
        events.no_wrap, events.overflow = True, "ellipsis"
        return Group(top,
                     Panel(events, title="Event Log", border_style="blue"))

    def __enter__(self):
        self.services = load_config(self.config.get("services_config", "configs/services.yaml"))
        self.live = Live(self.render(), console=self.console, screen=True, auto_refresh=False) if self.panel else None
        if self.live:
            self.live.start()
        self.emit("exp", "Watching Agent activity, model usage and robot results")

        def watch():
            reported = set()
            while not self.stop.is_set():
                try:
                    self.poll()
                    if self.live:
                        self.live.update(self.render(), refresh=True)
                except Exception as exc:
                    message = f"Monitor read failed (experiment continues): {type(exc).__name__}: {exc}"
                    if message not in reported:
                        self.emit("exp", message, error=True)
                        reported.add(message)
                self.stop.wait(.5)
        self.thread = Thread(target=watch, name="experiment-dashboard", daemon=True)
        self.thread.start()
        return self

    def __exit__(self, kind, error, traceback):
        self.stop.set()
        self.thread.join()
        try:
            try:
                self.poll()
            except Exception as exc:
                self.emit("exp", f"Final monitor read failed: {exc}", error=True)
            if kind:
                self.state = "interrupted" if kind is KeyboardInterrupt else "crashed"
                self.emit("exp", str(error) or self.state, error=True)
            elif (state := read_json(self.root / "result.json").get("state")) in {"completed", "failed", "cancelled"}:
                self.state = state
                self.emit("exp", f"Experiment status: {state}", error=state == "failed")
        finally:
            if self.live:
                self.live.stop()
                self.console.print(self.render())
            if self.log:
                self.log.close()
                self.console.print(Text(f"[EXP] Event log: {self.attempt / 'events.jsonl'}"))
