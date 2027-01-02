"""Codex transcript readers for ASPIRE's iterative-debugging watchdog."""
from glob import escape
import json
import os
from pathlib import Path
import sys


def transcript_for(subagent_dirs: list[Path], agent_id: str) -> Path | None:
    for directory in subagent_dirs:
        for path in sorted(directory.rglob("rollout-*.jsonl"), reverse=True):
            # Forks can contain the parent's history. Only the first record identifies the writer.
            try:
                with path.open("rb") as stream:
                    meta = json.loads(stream.readline())["payload"]
                spawn = meta["source"]["subagent"]["thread_spawn"]
            except (OSError, ValueError, KeyError, TypeError):
                continue  # Main sessions have a string source. New files can be incomplete.
            if isinstance(spawn, dict) and agent_id in (meta.get("id"), spawn.get("agent_path")):
                return path
    print(f"No Codex subagent found for {agent_id!r}. Use the spawn_agent task_name or UUID.", file=sys.stderr)
    if "--once" in sys.argv:
        raise SystemExit(2)
    return None  # The child may not have flushed its first record yet.


def last_command(transcript: Path) -> str:
    command = ""
    try:
        with transcript.open("rb") as stream:
            for line in stream:
                if b'"command"' not in line and b'"thread_settings_applied"' not in line:
                    continue
                try:
                    payload = json.loads(line)["payload"]
                except (ValueError, KeyError, TypeError):
                    continue
                if payload.get("type") == "thread_settings_applied":
                    command = ""  # Discard commands inherited from the parent.
                    continue
                item = payload.get("item") or payload
                if item.get("type") not in {"CommandExecution", "exec_command_begin", "exec_command_end"}:
                    continue
                args = item.get("command")
                if isinstance(args, list) and args:
                    command = args[2] if len(args) == 3 and args[1] in ("-lc", "-c") else " ".join(args)
    except OSError:
        return "<unreadable>"
    return command[:300] or "<no shell command in the transcript>"


if __name__ == "__main__":
    workspace = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(workspace / ".claude/skills/iterative-debugging/scripts"))
    import watchdog

    watchdog.DEFAULT_SUBAGENT_GLOB = escape(str(Path(os.environ["CODEX_HOME"]) / "sessions"))
    watchdog.transcript_for = transcript_for
    watchdog.last_command = last_command
    raise SystemExit(watchdog.main())
