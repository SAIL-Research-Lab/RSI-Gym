"""Prepare an ordinary mutable native ASPIRE workspace, with compatible commands."""
import os
from pathlib import Path
import shutil
import sys

from services.common.experiment import source_revision

MODES = ("iterative-debugging", "evosearch")


def copy_for_inheritance(source, destination):
    """Copy ASPIRE code and learned skills without prior episodes or dependencies."""
    excluded = shutil.ignore_patterns(
        ".git", ".venv*", "__pycache__", ".pytest_cache", "outputs", "assets", "third_party", ".physical-rsi-bin")

    def ignore(directory, names):
        skipped = excluded(directory, names)
        # Legacy probe logs link to the source run's temporary robot jobs.
        if Path(directory) == Path(source):
            skipped.update({".claude-records", "attempts"})
        return skipped

    shutil.copytree(source, destination, ignore=ignore)


def prepare(source, destination, *, interpreter=None):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    revision = source_revision(source)
    if destination.is_relative_to(source):
        raise ValueError("workspace must be outside the native source directory")
    if not destination.exists():
        shutil.copytree(source, destination,
                        ignore=shutil.ignore_patterns(".git", ".venv*", "__pycache__", ".pytest_cache", "outputs", "assets", "third_party"))
    # Installed dependency trees stay in the environment; native method scripts retain relative config paths.
    config = source / ".libero"
    if config.is_dir() and not (destination / ".libero").exists():
        shutil.copytree(config, destination / ".libero")
    (destination / "outputs").mkdir(exist_ok=True)
    install_clients(destination, interpreter=interpreter)
    return revision


def install_clients(native, *, interpreter=None):
    project = str(Path(__file__).resolve().parents[2])
    interpreter = interpreter or sys.executable
    for folder in (".physical-rsi-bin", ".venv-libero/bin", ".venv-robosuite/bin", ".venv-robodojo/bin"):
        target = native / folder
        target.mkdir(parents=True, exist_ok=True)
        for name in ("cap-harness", "python", "python3", "uv"):
            module = "cap_harness" if name == "cap-harness" else "python"
            call = "main()" if name == "cap-harness" else f"main(launcher={name!r})"
            wrapper = (f"#!{interpreter}\nimport sys\nsys.path.insert(0, {project!r})\n"
                       f"from adapters.aspire.compat.{module} import main\n"
                       f"if __name__ == '__main__':\n    raise SystemExit({call})\n")
            command = target / name
            command.write_text(wrapper, encoding="utf-8")
            command.chmod(0o755)
            if os.name == "nt":
                (target / (name + ".cmd")).write_text(f'@"{sys.executable}" "%~dp0{name}" %*\n', encoding="utf-8")
