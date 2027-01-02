"""Task identity contracts used to guard code evolution rollouts."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any


_IDENTITY_MARKER = "HARNESSPAI_TASK_IDENTITY="
_CONFIG_INSPECTOR = r'''
import importlib
import json
import sys

task_module = sys.argv[1]
config_names = [f"{task_module}.config"]
if "." in task_module:
    config_names.append(f"{task_module.rsplit('.', 1)[0]}.config")
config = None
config_name = None
errors = []
for candidate in config_names:
    try:
        config = importlib.import_module(candidate)
        config_name = candidate
        break
    except Exception as exc:
        errors.append(f"{candidate}: {type(exc).__name__}: {exc}")
if config is None:
    raise RuntimeError("unable to import task config: " + " | ".join(errors))
print("HARNESSPAI_TASK_IDENTITY=" + json.dumps({
    "config_module": config_name,
    "config_file": getattr(config, "__file__", None),
    "module_task_id": getattr(config, "TASK_ID", None),
    "task_name": getattr(config, "TASK_NAME", None),
    "task_instruction": getattr(config, "TASK_INSTRUCTION", None),
    "graph_files": getattr(config, "_GRAPH_FILES", None),
}, sort_keys=True))
'''


@dataclass(frozen=True)
class TaskIdentityReport:
    """The static identity facts and validation errors for one task package."""

    expected_task_id: int
    module: str
    graph_path: str
    graph_task_id: int | None
    module_task_id: int | None
    task_name: str | None
    task_instruction: str | None
    graph_files: dict[str, Any] | None
    config_file: str | None
    cross_task_imports: tuple[str, ...]
    errors: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict[str, Any]:
        return {
            "expected_task_id": self.expected_task_id,
            "module": self.module,
            "graph_path": self.graph_path,
            "graph_task_id": self.graph_task_id,
            "module_task_id": self.module_task_id,
            "task_name": self.task_name,
            "task_instruction": self.task_instruction,
            "graph_files": self.graph_files,
            "config_file": self.config_file,
            "cross_task_imports": list(self.cross_task_imports),
            "errors": list(self.errors),
            "ok": self.ok,
        }


def _read_graph_task_id(graph_path: str | Path) -> int | None:
    try:
        graph = json.loads(Path(graph_path).read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError):
        return None
    value = graph.get("task_id")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _module_task_number(task_module: str) -> int | None:
    matches = re.findall(r"(?:^|\.)task(\d+)(?:$|\.)", task_module)
    if not matches:
        return None
    return int(matches[-1])


def _cross_task_imports(
    config_file: str | None,
    config_module: str | None,
    task_id: int,
) -> tuple[str, ...]:
    if not config_file:
        return ()
    package_dir = Path(config_file).resolve().parent
    violations: list[str] = []
    for source_path in sorted(package_dir.glob("*.py")):
        try:
            tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
        except (OSError, SyntaxError):
            continue
        for node in ast.walk(tree):
            imported_names: list[str] = []
            if isinstance(node, ast.Import):
                imported_names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if node.level == 0:
                    imported_names = [
                        f"{module}.{alias.name}" if module else alias.name
                        for alias in node.names
                    ]
                elif config_module:
                    package_parts = config_module.rsplit(".", 1)[0].split(".")
                    keep_count = len(package_parts) - (node.level - 1)
                    base_parts = package_parts[:max(keep_count, 0)]
                    imported_names = [
                        ".".join(base_parts + [module, alias.name]).strip(".")
                        for alias in node.names
                    ]
            for imported_name in imported_names:
                imported_task_ids = [
                    int(value)
                    for value in re.findall(
                        r"(?:^|\.)task(\d+)(?:$|\.)", imported_name
                    )
                ]
                if any(imported_task_id != task_id for imported_task_id in imported_task_ids):
                    violations.append(
                        f"{source_path.name}:{getattr(node, 'lineno', 0)} imports "
                        f"{imported_name}"
                    )
    return tuple(violations)


def _inspect_config(
    task_module: str,
    *,
    python_exe: str | None,
    env: dict[str, str] | None,
    cwd: str | Path | None,
) -> tuple[dict[str, Any] | None, str]:
    child_env = None
    if env is not None:
        child_env = os.environ.copy()
        child_env.update(env)
    try:
        process = subprocess.run(
            [python_exe or sys.executable, "-c", _CONFIG_INSPECTOR, task_module],
            capture_output=True,
            text=True,
            timeout=60.0,
            env=child_env,
            cwd=str(cwd or Path.cwd()),
        )
    except subprocess.TimeoutExpired:
        return None, "task config inspection timed out after 60s"
    if process.returncode != 0:
        stderr = (process.stderr or process.stdout or "").strip()
        return None, f"task config inspection failed: {stderr[-1200:]}"
    for line in reversed((process.stdout or "").splitlines()):
        if line.startswith(_IDENTITY_MARKER):
            try:
                return json.loads(line[len(_IDENTITY_MARKER):]), ""
            except json.JSONDecodeError as exc:
                return None, f"task config identity was not valid JSON: {exc}"
    return None, "task config inspection returned no identity record"


def validate_task_identity(
    task_module: str,
    *,
    task_id: int,
    graph_path: str | Path,
    python_exe: str | None = None,
    env: dict[str, str] | None = None,
    cwd: str | Path | None = None,
) -> TaskIdentityReport:
    """Validate graph, package, and config identity before any rollout starts."""
    graph_path = Path(graph_path)
    graph_task_id = _read_graph_task_id(graph_path)
    inspected, inspection_error = _inspect_config(
        task_module, python_exe=python_exe, env=env, cwd=cwd,
    )
    inspected = inspected or {}
    config_module = inspected.get("config_module")
    if not isinstance(config_module, str):
        config_module = None
    module_task_id = inspected.get("module_task_id")
    if not isinstance(module_task_id, int) or isinstance(module_task_id, bool):
        module_task_id = None
    graph_files = inspected.get("graph_files")
    if not isinstance(graph_files, dict):
        graph_files = None
    task_name = inspected.get("task_name")
    if not isinstance(task_name, str):
        task_name = None
    task_instruction = inspected.get("task_instruction")
    if not isinstance(task_instruction, str):
        task_instruction = None
    config_file = inspected.get("config_file")
    if not isinstance(config_file, str):
        config_file = None
    cross_task_imports = _cross_task_imports(config_file, config_module, task_id)

    errors: list[str] = []
    if not graph_path.is_file():
        errors.append(f"graph does not exist: {graph_path}")
    if graph_task_id is None:
        errors.append(f"graph has no integer task_id: {graph_path}")
    elif graph_task_id != task_id:
        errors.append(f"graph task_id={graph_task_id}, expected task_id={task_id}")
    if inspection_error:
        errors.append(inspection_error)
    if module_task_id is None:
        errors.append(f"{task_module} config does not expose integer TASK_ID")
    elif module_task_id != task_id:
        errors.append(
            f"runtime config TASK_ID={module_task_id}, expected task_id={task_id}"
        )
    module_task_id_from_name = _module_task_number(task_module)
    if module_task_id_from_name is not None and module_task_id_from_name != task_id:
        errors.append(
            f"task module name encodes task_id={module_task_id_from_name}, "
            f"expected task_id={task_id}"
        )
    if graph_files is None:
        errors.append(f"{task_module} config does not expose _GRAPH_FILES")
    else:
        graph_file_values = [str(value) for value in graph_files.values()]
        expected_graph_name = f"task{task_id}.json"
        if expected_graph_name not in graph_file_values:
            errors.append(
                f"config graph files={graph_file_values!r}, "
                f"expected one entry named {expected_graph_name!r}"
            )
    for violation in cross_task_imports:
        errors.append(f"cross-task import is forbidden: {violation}")

    return TaskIdentityReport(
        expected_task_id=task_id,
        module=task_module,
        graph_path=str(graph_path),
        graph_task_id=graph_task_id,
        module_task_id=module_task_id,
        task_name=task_name,
        task_instruction=task_instruction,
        graph_files=graph_files,
        config_file=config_file,
        cross_task_imports=cross_task_imports,
        errors=tuple(errors),
    )


def format_identity_failure(report: TaskIdentityReport) -> str:
    """Render a concise, actionable preflight failure for logs and agents."""
    return "\n".join([
        "TASK IDENTITY PREFLIGHT FAILED (hard blocker; no rollout started):",
        f"- module={report.module}",
        f"- expected task_id={report.expected_task_id}",
        f"- graph task_id={report.graph_task_id}",
        f"- runtime config TASK_ID={report.module_task_id}",
        f"- runtime TASK_INSTRUCTION={report.task_instruction!r}",
        f"- graph={report.graph_path}",
        f"- cross-task imports={list(report.cross_task_imports)}",
        *[f"- error={error}" for error in report.errors],
        "- Fix task identity/config/graph wiring before tuning policy behavior.",
    ])


__all__ = [
    "TaskIdentityReport",
    "format_identity_failure",
    "validate_task_identity",
]
