"""Promote a verified candidate into the code library.

Only called after a full episode batch passes on every suite. The copy is staged
and rolled back on any error, so a failed promote leaves the library exactly as it
was.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path


def promote(targets: list[str], dest_pkg_dir: Path) -> list[str]:
    """Copy the validated candidate target files into ``dest_pkg_dir``.

    Returns the promoted destination paths ([] when nothing changed)."""
    sources = [Path(target) for target in targets]
    missing = [str(source) for source in sources if not source.is_file()]
    names = [source.name for source in sources]
    if missing or len(names) != len(set(names)):
        reason = f"missing={missing}" if missing else "duplicate target basenames"
        print(f"[promote] aborted before code_library changed: {reason}")
        return []

    dest_pkg_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(
        prefix=f".{dest_pkg_dir.name}.promote-", dir=dest_pkg_dir.parent))
    staged_dir = staging / "new"
    backup_dir = staging / "backup"
    staged_dir.mkdir()
    backup_dir.mkdir()
    replaced: list[tuple[Path, Path | None]] = []
    try:
        for source in sources:
            shutil.copy2(source, staged_dir / source.name)
        dest_pkg_dir.mkdir(parents=True, exist_ok=True)
        for source in sources:
            destination = dest_pkg_dir / source.name
            backup = backup_dir / source.name if destination.is_file() else None
            if backup is not None:
                shutil.copy2(destination, backup)
            os.replace(staged_dir / source.name, destination)
            replaced.append((destination, backup))
    except Exception as exc:  # noqa: BLE001
        for destination, backup in reversed(replaced):
            if backup is not None and backup.is_file():
                os.replace(backup, destination)
            else:
                destination.unlink(missing_ok=True)
        print(f"[promote] rolled back; code_library unchanged: {exc}")
        return []
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return [str(dest_pkg_dir / source.name) for source in sources]
