"""Optional coding-CLI hooks that explain the experiment's frozen paths."""
import json
from pathlib import Path
import shlex
import shutil

from services.common.artifacts import write_json


def prepare(spec, manifest):
    """Attach hooks for supported CLIs; other native commands need no hooks."""
    registered = manifest.get("frozen_resources", {})
    if not registered:
        return spec
    executable = Path(spec["command"][0]).name.lower()
    claude = executable in {"claude", "claude.exe", "claude.cmd"}
    codex = "adapters.runtime.runners.codex" in spec["command"]
    if not (claude or codex):
        return spec
    directory = Path(manifest["attempt_dir"]) / "freeze"
    directory.mkdir(parents=True, exist_ok=False)
    policy = {"components": registered}
    write_json(directory / "policy.json", policy)
    shutil.copyfile(Path(__file__).with_name("freeze_hook.py"), directory / "hook.py")
    hook_command = shlex.join([spec["env"]["PHYSICAL_RSI_PYTHON"], str(directory / "hook.py"),
                               str(directory / "policy.json")])
    hooks = {event: [{"matcher": "Write|Edit|MultiEdit|NotebookEdit|apply_patch|Bash", "hooks": [
        {"type": "command", "command": hook_command, "timeout": 15}]}]
        for event in ("PreToolUse", "PostToolUse", "PostToolUseFailure")}
    if claude:
        write_json(directory / "claude.json", {"disableAllHooks": False, "hooks": hooks})
        spec["command"].extend(["--settings", str(directory / "claude.json")])
    else:
        # The Codex adapter injects inline hooks despite --ignore-user-config.
        hooks.pop("PostToolUseFailure")
        spec["env"]["PHYSICAL_RSI_CODEX_HOOKS"] = json.dumps(hooks)
    spec.setdefault("read_only_paths", []).append(str(directory))
    return spec
