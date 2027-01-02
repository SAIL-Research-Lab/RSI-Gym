"""Executable Code Memory (L4): promoted, verified task packages.

Sits beside ``memory``; skills point here through their "refers to" links.
Layout: ``code_library/<bench>/<suite>/<task_pkg>/`` (an importable package, run
with ``python -m harnesspai.code_library.<bench>.<suite>.<task_pkg>``).

Packages are created here by scaffolding + evolution and promoted back here; there
is no external fallback (third_party/cap-x is the pristine upstream capx).
"""

from __future__ import annotations

from pathlib import Path

from harnesspai import config

_LOCAL = config.CODE_LIBRARY_DIR


def _local_dir(bench: str, suite_dir: str, task_pkg: str) -> Path:
    return _LOCAL / bench.lower() / suite_dir / task_pkg


def package_dir(bench: str, suite_dir: str, task_pkg: str) -> Path:
    """Task package directory (may not exist yet)."""
    return _local_dir(bench, suite_dir, task_pkg)


def promote_dir(bench: str, suite_dir: str, task_pkg: str) -> Path:
    """Where a verified candidate is promoted: always the local code library."""
    return _local_dir(bench, suite_dir, task_pkg)


def task_module(bench: str, suite_dir: str, task_pkg: str) -> str:
    """``python -m`` module path for the task package resolved by :func:`package_dir`."""
    d = package_dir(bench, suite_dir, task_pkg)
    return ".".join(["harnesspai.code_library", *d.relative_to(_LOCAL).parts])
