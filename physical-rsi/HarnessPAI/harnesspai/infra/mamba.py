"""micromamba environments: one per benchmark and one per model service."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from harnesspai import config

_CHECK_SNIPPET = """
import importlib, sys
bad = []
for m in sys.argv[1:]:
    try:
        importlib.import_module(m)
    except Exception as e:
        bad.append(f"{m}: {type(e).__name__}: {str(e)[:120]}")
print("python", sys.version.split()[0])
print("\\n".join(bad) if bad else "all imports ok")
sys.exit(1 if bad else 0)
"""


def micromamba() -> str:
    exe = shutil.which("micromamba") or str(Path.home() / ".local/bin/micromamba")
    if not Path(exe).exists():
        raise FileNotFoundError("micromamba not found on PATH or ~/.local/bin")
    return exe


def mamba_env(root: Path) -> dict[str, str]:
    return {**os.environ, "MAMBA_ROOT_PREFIX": str(root)}


def run_in(key: str, argv: list[str], **kwargs) -> subprocess.CompletedProcess:
    """Run ``argv`` inside env ``key`` (configs/envs.yaml)."""
    spec = config.env_spec(key)
    cmd = [micromamba(), "run", "-p", str(spec.prefix), *argv]
    return subprocess.run(cmd, env=mamba_env(spec.mamba_root), **kwargs)


def popen_in(key: str, argv: list[str], **kwargs) -> subprocess.Popen:
    spec = config.env_spec(key)
    env = {**mamba_env(spec.mamba_root), **kwargs.pop("env", {})}
    cmd = [micromamba(), "run", "-p", str(spec.prefix), *argv]
    return subprocess.Popen(cmd, env=env, **kwargs)


def exists(key: str) -> bool:
    return config.env_spec(key).python.exists()


def check(key: str) -> tuple[bool, str]:
    """Import every module listed under ``checks`` inside the env."""
    spec = config.env_spec(key)
    if not spec.python.exists():
        return False, f"missing: {spec.prefix}"
    proc = subprocess.run(
        [str(spec.python), "-c", _CHECK_SNIPPET, *spec.checks],
        capture_output=True, text=True, cwd=config.ROOT,
        env={**os.environ, "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl"},
    )
    return proc.returncode == 0, (proc.stdout.strip() or proc.stderr.strip()[-500:])


def setup(key: str) -> int:
    """Create env ``key`` from environments/<spec>.yml and run its .post.sh."""
    spec = config.env_spec(key)
    if not spec.spec:
        raise ValueError(f"env {key!r} has no spec (pre-existing env {spec.name!r})")
    script = config.ENVIRONMENTS_DIR / "setup.sh"
    return subprocess.call(["bash", str(script), spec.spec],
                           env={**os.environ, "HARNESSPAI_HOME": str(config.ROOT),
                                "HARNESSPAI_MAMBA_ROOT": str(spec.mamba_root)})
