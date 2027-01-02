"""Resolve method-owned component declarations and bind frozen workspace paths."""
from pathlib import Path
import re

from services.common.config import load_config


COMPONENTS = {"harness", "data", "model", "verifier", "improver"}


def load(freezing_file, training):
    """Expand the experiment's frozen selections into declared relative paths."""
    if not isinstance(training, dict) or set(training) - {"frozen_components"}:
        raise ValueError("training supports frozen_components only")
    names = training.get("frozen_components", [])
    if not isinstance(names, list) or any(not isinstance(name, str) for name in names):
        raise ValueError("training.frozen_components must be a list of component names")
    names = ["harness.skills" if name == "skills" else name for name in names]
    for name in names:
        if not re.fullmatch(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*", name) or name.split(".")[0] not in COMPONENTS:
            raise ValueError(f"unknown frozen component: {name}")
    if not names:
        return {}
    registered = load_config(freezing_file) if freezing_file is not None else {}
    result = {}
    for name in sorted(set(names)):
        matches = {key: value["paths"] for key, value in registered.items()
                   if key == name or key.startswith(name + ".")}
        if not matches:
            raise NotImplementedError("component freezing is not implemented: " + name)
        result.update(matches)
    return result


def bind(registered, workspace):
    """Resolve frozen paths inside this workspace, rejecting linked aliases."""
    root = Path(workspace).resolve()
    result = {}
    for name, paths in registered.items():
        result[name] = []
        for value in paths:
            relative = Path(value)
            path = (root / relative).absolute()
            if relative.is_absolute() or path.resolve() != path or not path.is_relative_to(root) or path == root or not path.exists():
                raise ValueError(f"frozen resource must exist inside its workspace without aliases: {path}")
            for entry in [path, *path.rglob("*")] if path.is_dir() else [path]:
                if entry.is_symlink() or not entry.exists():
                    raise ValueError(f"frozen resource contains a linked or missing entry: {entry}")
                if entry.is_file():
                    if entry.stat().st_nlink != 1:
                        raise ValueError(f"frozen resources cannot have writable hard-link aliases: {entry}")
                elif not entry.is_dir():
                    raise ValueError(f"unsupported frozen resource: {entry}")
            result[name].append(str(path))
        if not result[name]:
            raise ValueError(f"frozen component has no resources: {name}")
    return result


def prompt(registered):
    """Describe the same frozen selections to CLI and native SDK agents."""
    if not registered:
        return ""
    paths = "\n".join(f"- {name}: {', '.join(values)}" for name, values in registered.items())
    return (
        "Frozen components (paths relative to this method's workspace):\n" + paths + "\n"
        "Read these components normally, but keep their contents unchanged. "
        "This overrides native instructions to write, distil or publish into these paths. "
        "Keep temporary notes and candidate drafts in the current run's output directory, "
        "outside the frozen paths; do not use them as replacement persistent state in later runs. "
        "After COMPONENT_FROZEN or a read-only error, continue allowed work without retrying "
        "the write through another tool, alias or replacement directory."
    )
