"""Independent RPent source and memory workspaces."""
import json
from pathlib import Path
import shutil

from services.common.experiment import source_revision


IGNORE = shutil.ignore_patterns(".git", ".venv*", "__pycache__", ".pytest_cache",
    ".ruff_cache", "*.egg-info", ".coverage", "logs", "outputs", "datacollection",
    "checkpoints", "resources", "rlinf")


def copy_for_inheritance(source, destination):
    """Retain learned memory and method code without old native runs or dependencies."""
    shutil.copytree(source, destination, ignore=IGNORE)


def prepare(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.is_relative_to(source):
        raise ValueError("RPent workspace must be outside its source tree")
    if not (source / "rpent/cli/main.py").is_file():
        raise ValueError(f"not an RPent source tree: {source}")
    if not destination.exists():
        copy_for_inheritance(source, destination)
    receipt = source / "UPSTREAM.json"
    revision = source_revision(source)
    if revision == "local-source" and receipt.is_file():
        revision = json.loads(receipt.read_text(encoding="utf-8"))["commit"]
    return revision


def prepare_memory(native, initial=None):
    """Materialize initial memory once; inherited memory takes precedence."""
    memory = native / "memory" / "gym"
    if not memory.exists() and initial:
        shutil.copytree(Path(initial).expanduser().resolve(strict=True), memory)
    memory.mkdir(parents=True, exist_ok=True)
    return memory
