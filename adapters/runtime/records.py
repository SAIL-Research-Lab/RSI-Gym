"""Native coding-agent transcripts and conversation archives."""
from datetime import datetime
import json
from pathlib import Path
from services.common.artifacts import open_regular


def claude_transcripts(conversation_id, config_dir=None):
    projects = Path(config_dir or Path.home() / ".claude") / "projects"
    for transcript in projects.glob(f"*/{conversation_id}.jsonl"):
        yield transcript
        yield from (transcript.with_suffix("") / "subagents").glob("*.jsonl")


def archive_conversation(destination, transcripts, *, prompt="", stdout=""):
    """Archive messages and tool results, omitting repeated API request blobs."""
    events = []
    for path in transcripts:
        agent = path.stem if path.parent.name == "subagents" else "main"
        with open_regular(path) as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if not isinstance(event, dict):
                    continue
                stamp = event.get("timestamp")
                kind = event.get("type")
                if kind in {"user", "assistant"} and isinstance(event.get("message"), dict):
                    message = event["message"]
                    record = {"agent": agent, "role": message.get("role", kind),
                              "content": message.get("content", "")}
                    for key in ("id", "model", "stop_reason", "usage"):
                        if message.get(key) is not None:
                            record[key] = message[key]
                    for key in ("uuid", "parentUuid", "parent_tool_use_id", "isApiErrorMessage"):
                        if event.get(key) is not None:
                            record[key] = event[key]
                elif kind in {"attachment", "system"}:
                    record = {key: value for key, value in event.items()
                              if key in {"type", "subtype", "content", "attachment", "message"}}
                    record["agent"] = agent
                else:
                    continue
                if stamp:
                    record["timestamp"] = stamp
                events.append(record)
    if not events:
        events = [{"agent": "main", "role": "user", "content": prompt}]
        # Generic runners and disabled native session persistence still retain output.
        for line in stdout.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                event = {"role": "assistant", "content": line}
            if not isinstance(event, dict):
                event = {"role": "assistant", "content": line}
            events.append(event)
    events.sort(key=lambda event: datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00")).timestamp()
                if event.get("timestamp") else float("-inf"))
    destination = Path(destination)
    pending = destination.with_suffix(".tmp")
    pending.write_text("".join(json.dumps(event, ensure_ascii=False) + "\n" for event in events), encoding="utf-8")
    pending.replace(destination)
    return len(events)
