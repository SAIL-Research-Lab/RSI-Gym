"""Standalone CLI hook: explain frozen writes without hiding original tool errors."""
import json
from pathlib import Path
import re
import sys


def protected(path, cwd, registered):
    path = Path(path)
    path = (Path(cwd) / path if not path.is_absolute() else path).resolve()
    for component, roots in registered.items():
        for root in map(Path, roots):
            if path == root or path.is_relative_to(root) or root.is_relative_to(path):
                return component, root
    return None


def response(event, policy):
    kind = event["hook_event_name"]
    tool = event.get("tool_name", "")
    arguments = event.get("tool_input", {})
    cwd = event.get("cwd", ".")
    registered = policy["components"]
    targets = []
    if isinstance(arguments, dict):
        if tool in {"Write", "Edit", "MultiEdit", "NotebookEdit"}:
            targets = [arguments.get("file_path") or arguments.get("notebook_path")]
        elif tool == "apply_patch":
            targets = re.findall(r"^\*\*\* (?:Add File|Update File|Delete File|Move to): (.+)$",
                                 arguments.get("command", ""), re.M)
    if kind == "PreToolUse":
        for path in targets:
            if path and (match := protected(path, cwd, registered)):
                component, root = match
                return {"hookSpecificOutput": {"hookEventName": kind, "permissionDecision": "deny",
                    "permissionDecisionReason": f"[COMPONENT_FROZEN] {component} is read-only at {root}. "
                        "This tool call did not execute. Keep proposals outside the frozen component; "
                        "continue allowed program iteration without retrying through another tool."}}
        return {}
    output = event.get("error", event.get("tool_response", ""))
    text = json.dumps(output, ensure_ascii=False) if not isinstance(output, str) else output
    if not any(marker in text.lower() for marker in ("read-only file system", "permission denied", "errno 30", "errno 13")):
        return {}
    # Only explain errors that name an actual frozen path, not unrelated permission failures.
    for component, roots in registered.items():
        for value in roots:
            root = Path(value)
            mentions = [str(root)]
            try:
                mentions.append(str(root.relative_to(Path(cwd))))
            except ValueError:
                pass
            if any(re.search(re.escape(path) + r"(?=[/\\\s\"':]|$)", text) for path in mentions):
                return {"hookSpecificOutput": {"hookEventName": kind,
                    "additionalContext": f"[COMPONENT_FROZEN] A write to {component} ({root}) was denied "
                        "by the experiment's read-only boundary. That write did not take effect; the "
                        "command may have completed other operations. Preserve the original error, "
                        "keep proposals outside this component, and continue allowed program iteration."}}
    return {}


def main():
    try:
        policy = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
        result = response(json.load(sys.stdin), policy)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Component freeze check failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
