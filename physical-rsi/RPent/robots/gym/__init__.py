"""RPent's robot extension for tasks and environments supplied by Physical RSI Gym."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from functools import cached_property
import hashlib
import json
from pathlib import Path

from clients.robot import CartesianDelta, JointTarget
from rpent.components.env.client import BaseEnvClient
from rpent.robots.prompt_bundle import PromptBundle
from rpent.robots.robot_spec import RobotSpec, RunConfig


_runtime = None


class GymEnvClient(BaseEnvClient):
    """Native environment client over a platform-owned control connection."""

    def __init__(self, client, *, expected_meta: dict, reset_on_connect: bool = True):
        super().__init__(client, expected_meta=expected_meta, reset_on_connect=reset_on_connect)
        self.max_episode_steps = expected_meta["max_episode_steps"]

    @cached_property
    def description(self) -> dict:
        return self._client.call("env.describe")

    def reset(self, *, replace_failed_job: bool = False) -> tuple[dict, dict]:
        """Reset the scene, allowing failed training job replacement during exploration."""
        self.last_obs, info = self._client.reset() if replace_failed_job else self._client.call("env.reset")
        return self.last_obs, info

    def raw_obs(self) -> dict:
        return self._client.call("env.raw_obs")

    def step(self, *commands: JointTarget | CartesianDelta) -> tuple:
        """Execute arm commands together and cache the returned observation."""
        result = self._client.step(*commands)
        self.last_obs = result[0]
        return result

    def policy_observation(self, options: dict) -> dict:
        """Map public sensors to the configured native VLA encoder's single-env inputs."""
        import numpy as np
        from scipy.spatial.transform import Rotation

        observation = self.raw_obs()
        views = {}
        for name, binding in options["cameras"].items():
            image = observation["cameras"][binding["name"]]["rgb"]
            if "size" in binding:
                from PIL import Image

                image = np.asarray(Image.fromarray(image).resize(tuple(binding["size"])))
            if binding.get("flip_horizontal"):
                image = image[:, ::-1]
            if binding.get("flip_vertical"):
                image = image[::-1]
            views[name] = np.ascontiguousarray(image)
        parts = []
        for binding in options["state"]:
            state = observation["arms"][binding["arm"]]
            field = binding["field"]
            frame = binding.get("frame", state["frame"])
            if frame != state["frame"]:
                if frame != "world":
                    raise ValueError(f"policy requested unavailable state frame: {frame}")
                transform = state["world_from_frame"]
                position = transform[:3, :3] @ state["position"] + transform[:3, 3]
                rotation = Rotation.from_matrix(transform[:3, :3]) * Rotation.from_quat(state["quaternion"])
                state = {**state, "position": position, "quaternion": rotation.as_quat(),
                         "rotation_vector": rotation.as_rotvec()}
            parts.append(np.asarray(state[field]).reshape(-1))
        return {**views, "states": np.concatenate(parts),
                "task_descriptions": self.description["task"]["instruction"]}


def get_robot_spec(*, prompts: PromptBundle) -> RobotSpec:
    """Expose the environment with the prompt bundle supplied by the method adapter."""
    return RobotSpec(name="gym", prompts=prompts,
        add_cli_args=_add_cli_args, parse_config=_parse_config, init_runtime=_init_runtime,
        prepare_prompt_vars=_prepare_prompt_vars, supports_exploration=True)


def _prepare_prompt_vars(args, config, runtime_kwargs):
    if "primitives_kwargs" not in runtime_kwargs:
        return {}
    env = runtime_kwargs["primitives_kwargs"]["env"]
    return {"task_summary": env.last_obs["instruction"]}


def _add_cli_args(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    parser.add_argument("--platform-request", type=Path, required=True)
    parser.add_argument("--explore-sessions", type=int, default=3)
    parser.add_argument("--explore-attempts-per-session", type=int, default=5)
    parser.add_argument("--auto-merge-memory", action=argparse.BooleanOptionalAction, default=True)


def _parse_config(args: argparse.Namespace) -> RunConfig:
    args.platform_request = json.loads(args.platform_request.read_text(encoding="utf-8"))
    request = args.platform_request
    task, seed = request["task"], request["seed"]
    identity = json.dumps({key: task[key] for key in ("benchmark", "suite", "task_name")}, sort_keys=True)
    tag = f"{hashlib.sha256(identity.encode()).hexdigest()[:16]}_s{seed}"
    variables = {"task": task, "seed": seed, "recipe_tag": tag,
        "mode": "explore" if args.explore else "evaluate", "memory_dir": request["memory"],
        "memory_inbox": str(Path(request["memory"]) / "_internal" / "inbox" / tag),
        "memory_suite": f"{task['benchmark']}__{task['suite']}",
        "memory_regime": task.get("variant", "default"), "memory_task_id": task["task_name"],
        "task_language": task["instruction"], "session_number": 1,
        "session_max": args.explore_sessions if args.explore else 1}
    if task["benchmark"] == "robodojo":
        variables.update(task=task["task_name"], seed=task["initialization"]["layout_seed"],
                         layout=seed, vla_backend="vpp2", reference_tag=tag.rsplit("_s", 1)[0] + "_s0",
                         env_cfg_type=task.get("env_configuration", "arx_x5"), task_summary=task["instruction"],
                         explore_attempts_per_session=args.explore_attempts_per_session)
    # JSON string literals are also YAML quoted scalars; task text may contain
    # colons, quotes or line breaks and must not invalidate memory frontmatter.
    variables.update({f"{key}_yaml": json.dumps(variables[key], ensure_ascii=False)
        for key in ("memory_suite", "memory_regime", "memory_task_id", "task_language")})
    variables["memory_id_yaml"] = json.dumps(
        f"task-family_{variables['memory_suite']}_{variables['memory_regime']}_t{variables['memory_task_id']}",
        ensure_ascii=False)
    return RunConfig(recipe_tag=tag, output_dir=Path(args.output_dir), prompt_vars=variables,
                     task_desc={**task, "seed": seed})


def _init_runtime(args, output_dir, dashboard_events, components):
    from adapters.asp.env import EnvRPC
    from adapters.rpent.compat.env import RoboDojoRPC
    from adapters.rpent.compat.vla import open_vla
    from clients.sam3 import Sam3RPC
    from components.models.sam3.client import Sam3Client
    from services.tooling.providers import build_services

    global _runtime
    request = args.platform_request
    task = request["task"]
    max_steps = request["method"]["max_episode_steps"]
    horizon = task.get("horizon")
    if horizon is not None:
        max_steps = min(max_steps, horizon)
    expected = {**{key: task[key] for key in ("benchmark", "suite", "task_name")},
                "seed": request["seed"], "max_episode_steps": max_steps}
    with ExitStack() as runtime:
        sam3 = build_services({"sam3": Sam3RPC}, {
            name: {"url": url} for name, url in request["connections"].items()})["sam3"]
        sam3.call("healthz")
        if task["benchmark"] == "robodojo":
            from components.models.vpp2.client import VPP2Client
            from robots.robodojo.env_client import RoboDojoEnvClient
            from rpent.utils.rpc import make_rpc_client, wait_for_ready

            rpc = make_rpc_client(request["connections"]["vpp2"])
            runtime.callback(rpc.close)
            wait_for_ready(rpc)
            environment = RoboDojoRPC(request)
            runtime.callback(environment.close)
            env = RoboDojoEnvClient(environment, expected_meta=expected)
            runtime.callback(env.close)
            _runtime = runtime.pop_all()
            return [], {"primitives_kwargs": {"env": env, "vla_client": VPP2Client(rpc),
                                              "sam3_client": Sam3Client(sam3), "vla_backend": "vpp2"}}
        vla = runtime.enter_context(open_vla(request, Path(__file__).with_name("config.yaml")))
        environment = EnvRPC(request)
        runtime.callback(environment.close)
        env = GymEnvClient(environment, expected_meta=expected, reset_on_connect=False)
        _runtime = runtime.pop_all()
    return [], {"env": env, "vla": vla, "sam3": Sam3Client(sam3), "video": request["video"]}


def close_runtime() -> None:
    """Release the connections after all native exploration sessions finish."""
    global _runtime
    if _runtime is not None:
        runtime, _runtime = _runtime, None
        runtime.close()


def get_toolkit(*, runtime_kwargs, dashboard_events, config, mode="evaluation",
                attempts_per_session=0, state_output_dir=None):
    """Build method tools with native memory permissions and session records."""
    from rpent.memory import MemoryManager
    memory = MemoryManager(root=Path(config.prompt_vars["memory_dir"]),
        memory_access="inbox_write" if mode == "exploration" else "read_only",
        inbox_cell_tag=config.recipe_tag if mode == "exploration" else None)
    if "primitives_kwargs" in runtime_kwargs:
        from robots.robodojo.toolkit import RoboDojoToolkit

        toolkit = RoboDojoToolkit(**runtime_kwargs, dashboard_events=dashboard_events, memory=memory,
            mode=mode, attempts_per_session=attempts_per_session,
            state_output_dir=state_output_dir or config.output_dir)
        toolkit.recipe_tag = config.recipe_tag
        # Exploration writes the audit and recipe at the run root, outside the session trace.
        toolkit.output_dir = config.output_dir
        return toolkit
    from .toolkit import GymToolkit

    return GymToolkit(runtime_kwargs=runtime_kwargs, dashboard_events=dashboard_events,
        memory=memory, mode=mode, attempts_per_session=attempts_per_session,
        state_output_dir=state_output_dir or config.output_dir, recipe_tag=config.recipe_tag,
        output_dir=config.output_dir)
