"""LIBERO env / obs helpers and the openpi websocket client for pi0.5 rollouts.

Mirrors openpi ``examples/libero/main.py`` (env construction, quaternion
conversion, per-suite step budgets). Simulator imports stay inside functions.
"""

from __future__ import annotations

import math
import pathlib
import re

import numpy as np

LIBERO_ENV_RESOLUTION = 512  # env render resolution (only affects video clarity; pi0.5 still gets 224)
LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]

# Per-suite max rollout steps (longest training demo per openpi examples/libero/main.py).
MAX_STEPS = {
    "libero_spatial": 220,  # longest demo 193
    "libero_object": 280,   # longest demo 254
    "libero_goal": 300,     # longest demo 270
    "libero_10": 520,       # longest demo 505
    "libero_10_swap": 520,  # perturbation of libero_10; same scenes/demos
    "libero_10_task": 520,
    "libero_90": 400,       # longest demo 373
}


def get_benchmark_dict():
    # LIBERO-PRO layout is flat (libero.benchmark), not upstream libero.libero.*
    from libero.benchmark import get_benchmark_dict as _get
    return _get()


def _bddl_path(task) -> pathlib.Path:
    from libero import get_libero_path
    return pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file


def bddl_language(task) -> str:
    """Extract the (:language ...) string from a task's bddl file."""
    path = _bddl_path(task)
    m = re.search(r"\(:language\s+(.+?)\)", path.read_text())
    if not m:
        raise ValueError(f"no :language field in {path}")
    return m.group(1).strip()


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """robosuite quaternion -> axis-angle (copied from openpi examples/libero/main.py)."""
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = math.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def make_env(task, seed: int):
    from libero.envs import OffScreenRenderEnv
    env = OffScreenRenderEnv(
        bddl_file_name=str(_bddl_path(task)),
        camera_heights=LIBERO_ENV_RESOLUTION,
        camera_widths=LIBERO_ENV_RESOLUTION,
    )
    env.seed(seed)
    return env


class PinglessClient:
    """openpi websocket client with keepalive pings DISABLED.

    The openpi server calls policy.infer() synchronously inside its async handler,
    so the first infer blocks its event loop for ~1-2 min during JAX JIT
    autotuning. With default ping_interval/ping_timeout (20s) the client drops the
    connection before the first action comes back.
    """

    def __init__(self, host: str, port: int) -> None:
        import websockets.sync.client as wsc
        from openpi_client import msgpack_numpy

        self._msgpack = msgpack_numpy
        self._packer = msgpack_numpy.Packer()
        self._ws = wsc.connect(
            f"ws://{host}:{port}", compression=None, max_size=None,
            ping_interval=None, ping_timeout=None,
        )
        # First frame from the server is its metadata dict.
        self.server_metadata = msgpack_numpy.unpackb(self._ws.recv())

    def infer(self, obs: dict) -> dict:
        self._ws.send(self._packer.pack(obs))
        resp = self._ws.recv()
        if isinstance(resp, str):
            raise RuntimeError(f"inference server error:\n{resp}")
        return self._msgpack.unpackb(resp)

    def close(self) -> None:
        self._ws.close()
