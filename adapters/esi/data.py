"""Run ESI's annotation and data preparation modules in their native environments."""
import argparse
from functools import partial
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys

from services.common.artifacts import write_json
from services.common.telemetry import headers


def policy_frame_transform(arm, binding):
    """Return the policy-frame transform when the pose needs to move to world."""
    if binding["frame"] == "world" and arm["frame"] != "world":
        return arm["world_from_frame"]
    return None


def policy_state(arms, binding):
    import numpy as np
    from scipy.spatial.transform import Rotation

    if "arms" in binding:
        fields = ("joint_positions", binding["gripper_state"])
        return np.concatenate([np.ravel(arms[name][field]) for name in binding["arms"]
                               for field in fields]).astype(np.float32)

    arm = arms[binding["arm"]]
    position, rotation = arm["position"], arm["rotation_vector"]
    if (frame := policy_frame_transform(arm, binding)) is not None:
        position = frame[:3, :3] @ position + frame[:3, 3]
        rotation = (Rotation.from_matrix(frame[:3, :3])
                    * Rotation.from_quat(arm["quaternion"])).as_rotvec()
    gripper = np.asarray(arm[binding["gripper_state"]]).reshape(-1)
    return np.concatenate((position, rotation, gripper)).astype(np.float32)


def policy_observation(observation, binding):
    from data_processing.openpi_loader.dataset import policy_image

    return {
        **{name: policy_image(observation["cameras"][camera["name"]]["rgb"], camera)
           for name, camera in binding["cameras"].items()},
        "states": policy_state(observation["arms"], binding),
    }


def training_config(source, deployment, arguments, output):
    sys.path.insert(0, str(source))
    try:
        from release_tools.config import merge, read, recursive_round_weights

        config = read(source / "configs/training/round1.json")["config"]
        rounds = arguments["rounds"]
        if len(rounds) > 1:
            config["sampling"].update(strategy="task_round_case_control_weighted",
                                      round_weights=recursive_round_weights(rounds))
        config = merge(merge(config, deployment.get("recipe", {})), arguments.get("recipe", {}))
    finally:
        sys.path.pop(0)
    rlinf = arguments.get("runtime") == "rlinf"
    devices = len(deployment["gpus"])
    micro = devices * deployment.get("per_device_batch_size", 1)
    config["parallelism"] = {"num_devices": devices, "fsdp_devices": deployment.get("fsdp_devices", devices)}
    config["training"].update(micro_batch_size=micro,
                              batch_size=micro * deployment.get("gradient_accumulation_steps", 2))
    config.update(index_root=arguments["index"], base_checkpoint=arguments["base_checkpoint"], output=str(output))
    if rlinf:
        config.update(embodiment=arguments["embodiment"], norm_stats=arguments["norm_stats"])
    else:
        config.update(norm_stats_dir=arguments["norm"],
                      openpi_source=str(Path(deployment["openpi"]["source"]).expanduser().resolve()))
    return config


def checkpoint_identity(source, checkpoint):
    sys.path.insert(0, str(source))
    try:
        from hybrid_rollout.robodojo.pi05_server.checkpoint import checkpoint_identity as identify

        identity = identify(checkpoint)
    finally:
        sys.path.pop(0)
    path = Path(identity["checkpoint"])
    return {**{key: identity[key] for key in ("checkpoint", "checkpoint_sha256", "config",
                                             "action_horizon", "action_dim")},
            "norm_stats": str(path / "assets/arx_x5_sim/norm_stats.json")}


def single_arm_offline_input(archive):
    from data_processing.subtasks.io import digest
    from data_processing.subtasks.prepare import prepare as read_history

    result = read_history(archive)
    # The existing offline labelling schema uses "left" for this single arm.
    result["payload"]["decisions"][0]["annotation_context"] = (
        "This rollout controls one arm. Use the existing left annotation slot for that arm.")
    result["input_hash"] = digest({key: value for key, value in result.items() if key != "input_hash"})
    return result


def read_gym_episode(archive, episode_id, steps, sources, *, output, observation_binding):
    import numpy as np

    sim = archive / "sim"
    summary = sources.json(sim / "summary.json")
    reset = sources.json(sim / "reset.json")
    observation = reset["observation"]
    refs, states, actions = [], [], []
    for step in range(steps + 1):
        path = sources.add(sim / observation)
        refs.append(dict(step=step, path=path.relative_to(archive).as_posix(),
                         sha256=sources.hashes[str(path)]))
        if step == steps:
            break
        with np.load(path, allow_pickle=False) as raw:
            arms = {}
            for key in raw.files:
                if key.startswith("arms/"):
                    _, name, field = key.split("/", 2)
                    arms.setdefault(name, {})[field] = raw[key]
            states.append(policy_state(arms, observation_binding))
        receipt = f"sim/steps/{step + 1:06d}.json"
        action = sources.json(archive / receipt)
        refs[-1]["action_path"] = receipt
        actions.append(action["policy_action"])
        observation = action["observation"]
    target = output / "episodes" / episode_id
    target.mkdir(parents=True, exist_ok=True)
    arrays, observations = target / "steps.npz", target / "observations.json"
    np.savez(arrays, state=np.asarray(states, dtype=np.float32),
             command=np.asarray(actions, dtype=np.float32))
    write_json(observations, refs)
    sources.add(arrays)
    sources.add(observations)
    return dict(summary=summary, control_dt=summary["control_dt"], task_instruction=reset["instruction"],
                sidecar=target, refs=refs)


def annotation_settings(root, llm, workers, transport=None):
    settings = dict(backend="api", api_mode=llm.get("annotation_api_mode", "responses"),
                    base_url=llm["base_url"], model=llm["model"], workers=workers)
    limit = llm.get("annotation_max_output_tokens",
                    getattr(transport, "ANNOTATION_TOKEN_LIMITS", {}).get(llm["model"]))
    # ESI includes the output limit in its run ID. Keep a started batch on
    # its original limit so it can reuse the annotations it already validated.
    saved = root / "annotation.json"
    if saved.is_file() and (root / "annotations" / "runs").is_dir():
        old = json.loads(saved.read_bytes())
        if all(old.get(k) == settings[k] for k in ("model", "api_mode", "base_url")):
            limit = old.get("max_output_tokens")
    if limit is not None:
        if type(limit) is not int or limit <= 0:
            raise ValueError("annotation_max_output_tokens must be a positive integer")
        settings["max_output_tokens"] = limit
    return settings


def prepare(request):
    from data_processing.subtasks.io import read

    root = Path(request["root"])
    method, llm = request["method"], request["llm"]
    workspace = Path(request["workspace"])
    os.environ["ESI_ANNOTATION_HEADERS"] = json.dumps(headers())
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONPATH": os.pathsep.join((str(workspace), os.environ.get("PYTHONPATH", "")))}

    def run(module, *args, python=sys.executable, extra_env=None):
        subprocess.run([python, "-u", "-m", module, *map(str, args)], cwd=workspace,
                       env={**env, **(extra_env or {})}, check=True)

    route = "subtasks" if request["round"] == 1 else "online_subtask_outcomes"
    observation = request["observation"]
    runtime = request["runtime"]
    annotations = f"data_processing.{route}"
    batch, index = root / "annotations", root / "index"
    annotation_config = root / "annotation.json"
    transport = import_module(llm["annotation_transport"]) if llm.get("annotation_transport") else None
    write_json(annotation_config, annotation_settings(root, llm, method.get("annotation_workers", 1), transport))
    if not (batch / "manifest.json").is_file():
        from data_processing.subtasks.pipeline import prepare_batch

        archives = [archive for archive in request["archives"] if
                    read(Path(archive) / "sim/summary.json")["step_id"]]
        reader = (single_arm_offline_input if route == "subtasks" and "arm" in observation
                  else import_module(annotations + ".prepare").prepare)
        prepare_batch(archives, batch, prepare_fn=reader,
                      prepare_version=import_module(annotations).VERSION)
    # Native annotation progress is printed during the run. Use its callable to
    # obtain the final run directory without parsing that mixed stdout.
    pipeline = import_module(annotations + ".pipeline")
    client = pipeline.APIClient
    try:
        if transport:
            pipeline.APIClient = partial(client, transport=transport.Transport())
        result = pipeline.run_batch(batch, pipeline.load_config(annotation_config))
    finally:
        pipeline.APIClient = client
    if result["failures"]:
        raise RuntimeError(f"ESI annotation failed; see {result['run_root']}")
    if not (index / "manifest.json").is_file():
        from data_processing.training_index.build import build

        policy = request["policy"]
        config = read(workspace / "configs/data.json")
        min_valid = config.get("model_min_valid", {}).get(policy["config"], config["min_valid"])
        build(result["run_root"], [], index, request["policy_version"], f"round{request['round']}",
              horizon=policy["action_horizon"], min_valid=min_valid, cameras=observation["cameras"],
              episode_reader=partial(read_gym_episode, output=index.resolve(), observation_binding=observation))
    indexes = [*request["previous_indexes"], str(index)]
    merged = root / "merged"
    if len(indexes) > 1:
        if not (merged / "manifest.json").is_file():
            run("data_processing.training_index", "merge", "--indexes", *indexes, "--output", merged)
    else:
        merged = index
    norm = root / "norm"
    if runtime == "rlinf":
        norm = Path(request["policy"]["norm_stats"]).parent
    elif not (norm / "manifest.json").is_file():
        openpi = Path(method["openpi_source"])
        run("data_processing.normalization", "--index", merged, "--base-checkpoint",
            request["base_checkpoint"], "--output", norm, python=method["openpi_python"],
            extra_env={"JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": "",
                       "PYTHONPATH": os.pathsep.join(map(str, (workspace, openpi / "src",
                                                          openpi / "packages/openpi-client/src")))})
    write_json(root / "dataset.json", {"index": str(merged), "norm": str(norm), "round_index": str(index)})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    arguments = parser.parse_args(argv)
    request = json.loads(arguments.request.read_text(encoding="utf-8"))
    sys.path.insert(0, request["workspace"])
    prepare(request)


if __name__ == "__main__":
    main()
