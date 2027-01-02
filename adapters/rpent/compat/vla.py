"""Bind Gym observations and actions to the VLA for the selected RPent benchmark."""
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from clients.robot import CartesianDelta


@dataclass(frozen=True)
class VLAAdapter:
    observation: dict
    predict: Callable[[dict], np.ndarray]
    decode: Callable
    action_dim: int
    supports_pick: bool = False

    def commands(self, env, prompt: str) -> Iterator[tuple[CartesianDelta, ...]]:
        """Predict a chunk and yield one command group per environment step."""
        inputs = env.policy_observation(self.observation)
        inputs["task_descriptions"] = prompt
        actions = np.asarray(self.predict(inputs))
        if actions.ndim != 2 or actions.shape[1] != self.action_dim:
            raise ValueError(f"expected a VLA action chunk with shape (steps, {self.action_dim}), got {actions.shape}")
        for action in actions:
            yield self.decode(env, action)


def _libero_decoder(bounds):
    input_min, input_max, output_min, output_max = (
        np.asarray(bounds[key]) for key in ("input_min", "input_max", "output_min", "output_max"))
    scale = (output_max - output_min) / (input_max - input_min)

    def decode(env, action):
        delta = output_min + (np.clip(action[:6], input_min, input_max) - input_min) * scale
        frame = env.last_obs["arms"]["primary"].get("world_from_frame")
        if frame is not None:
            axes = frame[:3, :3].T
            delta = np.r_[axes @ delta[:3], axes @ delta[3:]]
        opening = float((1.0 - np.clip(action[6], -1.0, 1.0)) / 2.0)
        return (CartesianDelta(delta[:3], delta[3:], arm="primary", gripper_opening=opening),)

    return decode

@contextmanager
def open_vla(request: dict, config_path: Path) -> Iterator[VLAAdapter]:
    """Connect Gym's Libero policy to the existing Pi0.5 worker."""
    from components.models.openpi.client import Pi05VLAClient
    from clients.pi05 import ActionRPC
    from rpent.utils.rpc import make_rpc_client, wait_for_ready

    benchmark = request["task"]["benchmark"]
    if benchmark != "libero-pro":
        raise ValueError(f"RPent has no Pi0.5 configuration for benchmark {benchmark!r}")
    profile = yaml.safe_load(config_path.read_text(encoding="utf-8"))["vla"][benchmark]
    url = request["connections"][profile["provider"]]
    with closing(make_rpc_client(url)) as rpc:
        wait_for_ready(rpc)
        model = Pi05VLAClient(ActionRPC(rpc), embodiment="libero")
        decode = _libero_decoder(request["method"]["vla_action_bounds"])
        yield VLAAdapter(profile["observation"], model.predict, decode, action_dim=7, supports_pick=True)
