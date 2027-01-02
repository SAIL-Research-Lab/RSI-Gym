"""Bind a single upstream CLI process to an authorized Gym robot job."""
from contextlib import ExitStack, closing, contextmanager
from dataclasses import replace
import json
from pathlib import Path
import sys

import reweave.cli.main as cli

from clients.sam3 import Sam3RPC

from ..native import prepare_request
from . import ROBOTS
from .env import LiberoRPC, RoboDojoRPC, layout
from .vla import open_policy


@contextmanager
def open_scene(request, meta, *, vla_client, sam3_client):
    task = request["task"]
    if task["benchmark"] == "libero-pro":
        from reweave.benchmarks.libero.env_client import LiberoEnvClient

        with closing(LiberoRPC(request, meta)) as rpc:
            yield LiberoEnvClient(rpc, expected_meta=meta)
        return

    from reweave.benchmarks.robodojo.env_client import RoboDojoEnvClient
    from reweave.benchmarks.robodojo.observation_service import ObservationService

    snapshots = ObservationService(request["output_dir"])
    snapshots.vla = vla_client
    snapshots.sam3 = sam3_client
    expected = {key: value for key, value in meta.items() if key != "wait_steps"}
    expected.update(env_cfg_type=task["env_configuration"], num_envs=1, device_id=0)
    with closing(RoboDojoRPC(request, snapshots)) as rpc:
        yield RoboDojoEnvClient(rpc, expected_meta=expected)


@contextmanager
def gym_runtime(request):
    """Keep upstream parsing, tool permissions, Kernel and episode receipts intact."""
    original = cli.get_robot_spec
    argv = sys.argv
    with ExitStack() as stack:
        def init_runtime(args, output_dir, dashboard_events, capabilities):
            meta = layout(request)
            robot = ROBOTS[request["task"]["benchmark"]].name
            if (args.robot_name != robot or (robot == "libero" and args.libero_type != "pro")
                    or any(getattr(args, key) != value for key, value in meta.items())):
                raise ValueError("ReWeave rollout does not match the Gym assignment")
            from reweave.robots.components.sam3_client import Sam3Client

            policy = stack.enter_context(open_policy(request, robot))
            sam3 = Sam3Client(Sam3RPC(request["connections"]["sam3"]))
            scene = {**request, "output_dir": str(output_dir)}
            env = stack.enter_context(open_scene(scene, meta, vla_client=policy, sam3_client=sam3))
            if robot == "libero":
                return [], {"env": env, "model": policy, "sam3_client": sam3,
                            "wait_steps": 0 if request.get("capture") else meta["wait_steps"],
                            "filesystem_tools_enabled": True}
            return [], {"env": env, "vla_client": policy, "sam3_client": None}

        # Upstream resolves a frozen RobotSpec through this module-level lookup.
        # Only the isolated single-episode interpreter ever sees the substitution.
        cli.get_robot_spec = lambda name: replace(original(name), init_runtime=init_runtime)
        try:
            yield
        finally:
            cli.get_robot_spec = original
            sys.argv = argv


def main(request_path, directory, seed, job_id=None):
    from reweave.evolution.search.rollout import worker

    request = prepare_request(json.loads(request_path.read_text(encoding="utf-8")))
    seeds = request["method"]["evolution"].get("dev_seeds", [request["seed"]])
    if seed not in seeds:
        raise ValueError("unregistered ReWeave development layout")
    request["seed"] = seed
    if job_id:
        request["robot_job"] = {"job_id": job_id}
    with gym_runtime(request):
        return worker(directory)


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), *sys.argv[4:]))
