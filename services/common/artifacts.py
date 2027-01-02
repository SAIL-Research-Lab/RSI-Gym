"""Shared file IO, artifact integrity and bounded evidence reads."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat

CHUNK_BYTES = 1024 * 1024


def is_depth_artifact(name):
    """Recognize a depth array file or a directory of per-step depth arrays."""
    name = name.lower()
    return name in {"depth.npy", "depth.npz"} or name.endswith(
        ("_depth.npy", "_depth.npz", "-depth.npy", "-depth.npz"))


def write_json(path, value):
    path = Path(path)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def open_regular(path):
    """Read an ordinary file without following Agent-controlled links or opening a FIFO.

    Linux/WSL uses descriptor-relative traversal for every component, closing the
    check/open race. Windows is for local debugging and rejects resolved aliases.
    """
    path = Path(path).absolute()
    if os.name == "posix":
        directory = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY)
        try:
            for component in path.parts[1:-1]:
                child = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
                os.close(directory)
                directory = child
            descriptor = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        finally:
            os.close(directory)
    else:
        if path.resolve() != path:
            raise OSError("linked record paths are not allowed")
        descriptor = os.open(path, os.O_RDONLY | os.O_BINARY)
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise OSError("record must be an ordinary file")
    return os.fdopen(descriptor, "rb")


class ArtifactChanged(ValueError):
    pass


def generation(stat):
    # Windows stat/fstat disagree on ctime (creation versus metadata-change time).
    identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    return hashlib.sha256(repr(identity).encode()).hexdigest()


def resolve_file(root, relative):
    name = PurePosixPath(relative)
    if (not relative or name.is_absolute() or ".." in name.parts or "\\" in relative
            or ":" in relative):
        raise ValueError("invalid artifact path")
    path = root.joinpath(*name.parts)
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("invalid artifact path")
    if not path.is_file():
        raise FileNotFoundError(relative)
    return path


def list_files(root, *, terminal=False):
    sealed = {path.parent for path in root.rglob("manifest.json") if not path.is_symlink()}
    files = []
    for path in sorted(root.rglob("*")):
        if ".runner-home" in path.relative_to(root).parts:
            continue
        try:
            path = resolve_file(root, path.relative_to(root).as_posix())
            if path.suffix in {".tmp", ".download"}:
                continue
            stat = path.stat()
        except (FileNotFoundError, ValueError):
            continue
        files.append({"path": path.relative_to(root).as_posix(), "size": stat.st_size,
                      "generation": generation(stat),
                      "kind": "append" if path.suffix in {".log", ".jsonl"} else "snapshot",
                      "sealed": terminal or any(parent in sealed for parent in path.parents)})
    return files


def read_file(root, relative, *, offset=0, limit=CHUNK_BYTES, expected=None, prefix_sha256=None):
    if offset < 0 or not 0 < limit <= CHUNK_BYTES:
        raise ValueError("invalid artifact range")
    path = resolve_file(root, relative)
    with open_regular(path) as stream:
        stat = os.fstat(stream.fileno())
        version = generation(stat)
        if expected is not None and expected != version:
            raise ArtifactChanged("generation_changed")
        if offset > stat.st_size:
            raise ArtifactChanged("prefix_changed")
        if offset and prefix_sha256 is not None:
            digest, remaining = hashlib.sha256(), offset
            while remaining:
                chunk = stream.read(min(65536, remaining))
                if not chunk:
                    raise ArtifactChanged("prefix_changed")
                digest.update(chunk)
                remaining -= len(chunk)
            if digest.hexdigest() != prefix_sha256:
                raise ArtifactChanged("prefix_changed")
        stream.seek(offset)
        data = stream.read(min(limit, stat.st_size - offset))
        if generation(os.fstat(stream.fileno())) != version:
            raise ArtifactChanged("generation_changed")
    return {"data": data, "generation": version, "size": stat.st_size,
            "offset": offset, "end": offset + len(data)}


def prepare_references(root, result):
    """Normalize registered references and fingerprint files; stop on the first error."""
    def relative(value):
        path = Path(value)
        path = (path if path.is_absolute() else root / path).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"result file reference escapes experiment: {value}")
        return path, path.relative_to(root).as_posix()

    for artifact in result["artifacts"]:
        if "path" not in artifact:
            continue  # Service evidence may instead identify a service and job.
        path, artifact["path"] = relative(artifact["path"])
        checksum = hashlib.sha256()
        with open_regular(path) as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(block)
        artifact["sha256"] = checksum.hexdigest()
    execution = result["execution"]
    for mapping, name in [(execution, "record"), *[(execution.get("logs", {}), key)
                           for key in execution.get("logs", {})]]:
        if name in mapping:
            _, mapping[name] = relative(mapping[name])
