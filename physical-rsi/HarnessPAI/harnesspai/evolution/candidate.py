"""Build an isolated, importable candidate package for one evolution run.

The writer, the pre-flight and the rollouts all operate on this copy; the verified
code library is never touched while a candidate is in flight.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import shutil

from harnesspai import config


def _repo_root() -> Path:
    return config.ROOT


def _source_root(task_module: str) -> Path:
    """The import root that holds ``task_module`` (normally this repo)."""
    top = task_module.split(".", 1)[0]
    if (_repo_root() / top).is_dir():
        return _repo_root()
    spec = importlib.util.find_spec(top)
    if spec is None or not spec.submodule_search_locations:
        raise ModuleNotFoundError(f"cannot locate package root for {task_module!r}")
    return Path(next(iter(spec.submodule_search_locations))).resolve().parent


def _candidate_target(source: Path, candidate_root: Path, source_root: Path) -> Path:
    try:
        relative = source.resolve().relative_to(source_root.resolve())
    except ValueError as exc:
        raise ValueError(
            f"evolution target must be inside {source_root}: {source}"
        ) from exc
    return candidate_root / relative


def _extend_package_init(source: Path, destination: Path, package_root: Path) -> None:
    content = source.read_text(encoding="utf-8")
    path_line = f"__path__.append({str(package_root)!r})\n"
    future_line = "from __future__ import annotations\n"
    if future_line in content:
        content = content.replace(
            future_line,
            future_line + "\n" + path_line,
            1,
        )
    else:
        content = future_line + "\n" + path_line + "\n" + content
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content, encoding="utf-8")


def _link_if_available(candidate_root: Path, name: str, source: Path) -> None:
    if not source.exists():
        return
    destination = candidate_root / name
    if destination.exists() or destination.is_symlink():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(source, target_is_directory=source.is_dir())


def prepare_candidate_workspace(
    run_dir: str | Path,
    targets: list[str],
    task_module: str,
    resume_from: str | Path | None = None,
) -> tuple[Path, list[str], dict[str, str]]:
    """Copy the task package into an isolated import root.

    The returned target paths are the only files the writer should edit. The
    original paths remain untouched until the caller explicitly promotes the
    validated candidate.
    """
    source_root = _source_root(task_module)
    candidate_root = Path(run_dir).resolve() / "candidate"
    resume_candidate: Path | None = None
    if resume_from is not None:
        resume_run = Path(resume_from).resolve()
        resume_candidate = (
            resume_run if resume_run.name == "candidate" else resume_run / "candidate"
        )
        if not resume_candidate.is_dir():
            raise FileNotFoundError(
                f"resume candidate directory does not exist: {resume_candidate}"
            )
        if resume_candidate.resolve() == candidate_root.resolve():
            raise ValueError("resume_from must differ from the new run_dir")

    if candidate_root.exists() or candidate_root.is_symlink():
        if candidate_root.is_symlink() or candidate_root.is_file():
            candidate_root.unlink()
        else:
            shutil.rmtree(candidate_root)
    if resume_candidate is not None:
        shutil.copytree(
            resume_candidate,
            candidate_root,
            symlinks=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    else:
        candidate_root.mkdir(parents=True, exist_ok=True)

    module_path = source_root.joinpath(*task_module.split("."))
    source_package: Path | None = None
    if module_path.is_dir():
        source_package = module_path
    elif module_path.with_suffix(".py").is_file():
        source_package = module_path.parent
    if source_package is not None and resume_candidate is None:
        candidate_package = candidate_root / source_package.relative_to(source_root)
        shutil.copytree(
            source_package,
            candidate_package,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

    candidate_targets: list[str] = []
    for raw_target in targets:
        source = Path(raw_target).resolve()
        destination = _candidate_target(source, candidate_root, source_root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.is_file() and not (
            resume_candidate is not None and destination.is_file()
        ):
            shutil.copy2(source, destination)
        candidate_targets.append(str(destination))

    # Every regular package above the task package must keep resolving to the real
    # tree for everything that is not in the candidate: append the original dir to
    # the candidate package's __path__.
    parts = task_module.split(".")
    for depth in range(1, len(parts)):
        package_dir = source_root.joinpath(*parts[:depth])
        init = package_dir / "__init__.py"
        if init.is_file():
            _extend_package_init(
                init, candidate_root.joinpath(*parts[:depth], "__init__.py"), package_dir
            )

    _link_if_available(candidate_root, "runs", config.RUNS_DIR)
    _link_if_available(candidate_root, "data", config.ROOT / "data")
    _link_if_available(candidate_root, "third_party", source_root / "third_party")

    existing_pythonpath = os.environ.get("PYTHONPATH", "")
    pythonpath_parts = [str(candidate_root), str(source_root), str(config.ROOT)]
    if existing_pythonpath:
        pythonpath_parts.append(existing_pythonpath)
    candidate_env = {
        "PYTHONPATH": os.pathsep.join(dict.fromkeys(pythonpath_parts)),
        "HARNESSPAI_CANDIDATE_ROOT": str(candidate_root),
    }
    if resume_candidate is not None:
        candidate_env["HARNESSPAI_RESUME_FROM"] = str(resume_candidate.parent)
    return candidate_root, candidate_targets, candidate_env


__all__ = ["prepare_candidate_workspace"]
