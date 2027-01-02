"""Stage phase-specific agent workspaces and publish only learned knowledge."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from services.common.artifacts import write_json
from services.common.experiment import source_revision


UPSTREAM_ROOT = Path(__file__).resolve().parents[2] / "physical-rsi" / "EmbodiedEvo"
KNOWLEDGE = ("skills", "lessons")
_PYTHON_CACHE = "__pycache__"
_IGNORE_PYTHON_CACHE = shutil.ignore_patterns(_PYTHON_CACHE)


def prepare_workspace(source, destination, *, evaluating):
    destination.mkdir(exist_ok=True)
    if evaluating:
        shutil.copytree(source / "frozen_harness", destination / "frozen_harness", symlinks=True)
    return source_revision(UPSTREAM_ROOT.parents[1])


def copy_inherited_workspace(source, destination):
    """Keep inherited experience separate from the target's final freeze."""
    shutil.copytree(source / "frozen_harness", destination / "initial_harness", symlinks=True)


def stage_agent_workspace(cfg, output, workspace, *, phase, task_name, recipe_dir=None):
    from orchestrator.files import hashes
    from orchestrator.recipes import append_recipe
    from orchestrator.session_runner import create_workspace

    inputs = output / "inputs"
    harness = workspace / "frozen_harness"
    if not harness.exists():
        harness = workspace / "initial_harness"
    # Use the method's phase instructions. Never mix starter examples into a snapshot.
    ignore = shutil.ignore_patterns(_PYTHON_CACHE, *KNOWLEDGE) if harness.exists() else _IGNORE_PYTHON_CACHE
    shutil.copytree(UPSTREAM_ROOT / "tasks/RoboDojo/Workspace", inputs, ignore=ignore)
    shutil.copyfile(Path(__file__).with_name("primitives.md"), inputs / "primitives" / "primitives.md")
    if recipe_dir:
        directory = UPSTREAM_ROOT.parents[1] / recipe_dir
        write_json(output / "recipe.json", append_recipe(inputs, task_name, directory=directory))
    agent_workspace = create_workspace(cfg, output, inputs, phase=phase)
    if harness.exists():
        expected = json.loads((harness / "freeze.json").read_text(encoding="utf-8"))
        actual = hashes(harness)
        # Legacy manifests can list caches omitted by the evaluation snapshot.
        expected = {
            name: digest for name, digest in expected.items()
            if name in actual or _PYTHON_CACHE not in Path(name).parts
        }
        if actual != expected:
            raise ValueError("Frozen Playground experience differs from its manifest")
        for component in KNOWLEDGE:
            shutil.copytree(harness / component, agent_workspace / component,
                            dirs_exist_ok=True, ignore=_IGNORE_PYTHON_CACHE)


def freeze_harness(source, workspace):
    from orchestrator.files import hashes

    with TemporaryDirectory(prefix=".freeze-", dir=workspace) as temporary:
        staged = Path(temporary) / "frozen_harness"
        staged.mkdir()
        for component in KNOWLEDGE:
            shutil.copytree(source / component, staged / component,
                            symlinks=True, ignore=_IGNORE_PYTHON_CACHE)
        write_json(staged / "freeze.json", hashes(staged))
        staged.rename(workspace / "frozen_harness")
