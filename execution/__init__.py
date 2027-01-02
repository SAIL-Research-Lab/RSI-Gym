"""Select process execution shared by methods and services."""
import json
from pathlib import Path, PurePosixPath

from .local import LocalExecution, ExecutionResult, EXECUTION_OPTIONS


def cleanup_status(path):
    """Read the execution layer's cleanup result without terminating anything."""
    path = Path(path)
    if not path.is_file():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("cleanup") != "confirmed":
        return record.get("cleanup_error") or "execution cleanup was not confirmed"
    return None


def resolve_python(configured, backend, *, mounts=()):
    """Resolve an optional method interpreter in its actual execution environment."""
    if not configured:
        return backend.python
    if "/" not in configured and "\\" not in configured:
        return configured
    repository = Path(LocalExecution.runtime_path)
    for mount in mounts:
        if "target" not in mount:
            continue
        source = repository / Path(mount["source"]).expanduser()
        target = repository / mount["target"]
        host_path = repository / Path(configured).expanduser()
        if source == target and host_path.is_relative_to(source):
            relative = host_path.relative_to(source)
            if ".." not in relative.parts:
                # Match Harbor's explicit mount point, preserving the environment alias.
                return str(target.parent.resolve() / target.name / relative)
    if isinstance(backend, LocalExecution):
        return str((Path(backend.runtime_path) / Path(configured).expanduser()).absolute())
    return str(PurePosixPath(backend.runtime_path) / configured)


def execution_backend(config, root):
    """Choose an explicit execution implementation without downgrading isolation."""
    config = dict(config or {})
    services = config.pop("services", {})
    mounts = config.pop("mounts", [])
    if not isinstance(services, dict) or set(services) - {"robot", "llm"} or any(
            not isinstance(url, str) or not url.startswith(("http://", "https://")) for url in services.values()):
        raise ValueError("sandbox.services must map robot/llm to HTTP service URLs")
    unknown = set(config) - EXECUTION_OPTIONS
    if unknown:
        raise ValueError("unknown execution options: " + ", ".join(sorted(unknown)))
    backend = config.get("backend", "local")
    if backend == "local":
        return LocalExecution(config)
    if backend == "harbor":
        from .harbor import HarborExecution
        return HarborExecution(config, root, deployment={"mounts": mounts})
    raise ValueError("sandbox.backend must be local or harbor")
