"""Model services (SAM3, Molmo, pi0.5, ...), one instance per GPU, each in its own env."""

from __future__ import annotations

import os
import shlex
import signal
import socket
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from harnesspai import config
from harnesspai.infra import mamba


@dataclass(frozen=True)
class Service:
    name: str
    env: str
    cmd: str
    cwd: str | None
    port_base: int
    gpu_stride: int
    health: str | None
    vars: dict[str, str]

    def port(self, gpu: int) -> int:
        return self.port_base + self.gpu_stride * gpu


def _fmt(text: str, **kw) -> str:
    return text.format(root=config.ROOT, models=_cfg()["models_dir"], **kw)


def _cfg() -> dict:
    return config.load_yaml("services")


def get(name: str) -> Service:
    s = _cfg()["services"][name]
    return Service(
        name=name, env=s["env"], cmd=s["cmd"], cwd=s.get("cwd"),
        port_base=s["port"]["base"], gpu_stride=s["port"].get("gpu_stride", 0),
        health=s.get("health"), vars=s.get("vars") or {},
    )


def names() -> list[str]:
    return list(_cfg()["services"])


def host() -> str:
    return str(_cfg()["host"])


def endpoint(name: str, gpu: int = 0) -> str:
    return f"http://{host()}:{get(name).port(gpu)}"


def fleet_gpus() -> list[int]:
    return [int(g) for g in _cfg().get("fleet_gpus") or [0]]


def _listening(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((host(), port)) == 0


def healthy(name: str, gpu: int = 0) -> bool:
    svc = get(name)
    port = svc.port(gpu)
    if not _listening(port):
        return False
    if not svc.health:
        return True
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://{host()}:{port}{svc.health}", timeout=2) as r:
            return 200 <= r.status < 300
    except Exception:
        return False


def _paths(name: str, gpu: int) -> tuple[Path, Path]:
    d = config.LOGS_DIR / "services" / name
    d.mkdir(parents=True, exist_ok=True)
    return d / f"g{gpu}.log", d / f"g{gpu}.pid"


def up(name: str, gpu: int = 0) -> str:
    svc = get(name)
    port = svc.port(gpu)
    if _listening(port):
        return f"{name}@gpu{gpu}: already listening on {port}"
    env = {k: _fmt(str(v)) for k, v in {**_cfg().get("common_env", {}), **svc.vars}.items()}
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    argv = shlex.split(_fmt(svc.cmd, port=port, gpu=gpu))
    log, pid = _paths(name, gpu)
    with log.open("ab") as out:
        proc = mamba.popen_in(
            svc.env, argv, env=env, cwd=_fmt(svc.cwd) if svc.cwd else None,
            stdout=out, stderr=out, start_new_session=True,
        )
    pid.write_text(str(proc.pid))
    return f"{name}@gpu{gpu}: started pid={proc.pid} port={port} log={log}"


def wait(name: str, gpu: int = 0, timeout: float = 600) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if healthy(name, gpu):
            return True
        time.sleep(3)
    return False


def down(name: str, gpu: int = 0) -> str:
    _, pid = _paths(name, gpu)
    if not pid.exists():
        return f"{name}@gpu{gpu}: no pid file"
    p = int(pid.read_text())
    try:
        os.killpg(p, signal.SIGTERM)
    except ProcessLookupError:
        pass
    pid.unlink()
    return f"{name}@gpu{gpu}: stopped pid={p}"
