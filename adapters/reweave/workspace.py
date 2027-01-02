"""Publish and inherit a measured Harness in a private Gym workspace."""
import json
from pathlib import Path
from uuid import uuid4

from services.common.artifacts import open_regular, write_json

from .compat import control_arguments


HARNESS = "gym_reweave.json"
SOURCE = "gym_reweave_source.json"


def task_name(task):
    return f"{task['suite']}/{task['task_name']}"


def read_record(path):
    with open_regular(path) as stream:
        return json.load(stream)


def load_snapshot(workspace, task, model):
    path = Path(workspace) / HARNESS
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing regular ReWeave Harness snapshot")
    snapshot = read_record(path)
    if snapshot["model"] != model or (task is not None and snapshot["task"] != task):
        raise ValueError("ReWeave snapshot does not match the assigned task and model")
    if snapshot["runtime"]["memory_files"]:
        raise ValueError("ReWeave transfer requires an empty initial memory")
    return snapshot


def bind_transfer(workspace, assignment, model, *, back):
    """Operate only on Gym's private copy. Never modify the source experiment."""
    snapshot = load_snapshot(workspace, None, model)
    original = snapshot["task"]
    if original == assignment:
        return None
    if original["benchmark"] != assignment["benchmark"]:
        raise ValueError("ReWeave transfer requires the same benchmark")
    bundle = snapshot["bundle"]
    if not back:
        # Save just the original execution contract for the return evaluation.
        # The target captures its own manifest and starts a fresh graph search.
        contract = {key: snapshot[key] for key in ("task", "model", "arguments", "runtime", "limits")}
        contract.update(bundle_runtime=bundle["runtime"], source_bundle_id=bundle["record_id"],
                        target=assignment)
        write_json(workspace / SOURCE, contract)
    else:
        contract = read_record(workspace / SOURCE)
        if (contract["target"] != original or contract["task"] != assignment or contract["model"] != model):
            raise ValueError("ReWeave back evaluation requires the original source task and model")
        # Restore only the source execution contract. Keep the target's selected C/W/L.
        rebound = {**bundle, "record_id": uuid4().hex, "runtime": contract["bundle_runtime"]}
        record = {key: contract[key] for key in ("task", "model", "arguments", "runtime", "limits")}
        write_json(workspace / HARNESS, {**record, "bundle": rebound})
    return {"from_task": task_name(original), "to_task": task_name(assignment),
            "from_bundle_id": bundle["record_id"], "mode": "back_evaluation" if back else "single_source"}


def initial_snapshot(request, assignment):
    """Use the inherited Harness with the target runtime captured for this assignment."""
    workspace = Path(request["workspace"])
    source = load_snapshot(workspace, None, request["model"])
    if source["task"] != assignment:
        contract = read_record(workspace / SOURCE)
        if contract["target"] != assignment or contract["source_bundle_id"] != source["bundle"]["record_id"]:
            raise ValueError("ReWeave workspace differs from the prepared transfer")
    return source


def activate(request, bundle, runner):
    """Publish only executable state. Search history and author sessions stay outside the workspace."""
    from reweave.utils.persistence import atomic_json

    if runner.runtime_manifest.memory_files:
        raise ValueError("ReWeave snapshots currently require an empty initial memory")
    atomic_json(Path(request["workspace"]) / HARNESS, {
        "task": control_arguments(request["task"]), "model": request["model"],
        "bundle": bundle.model_dump(mode="json"), "arguments": list(runner.arguments),
        "runtime": runner.runtime_manifest.model_dump(mode="json"),
        "limits": runner.episode_limits.model_dump(mode="json")})


def read_snapshot(request):
    from reweave.evolution.bundle import AgentBundle

    record = load_snapshot(request["workspace"], control_arguments(request["task"]), request["model"])
    return record, AgentBundle.model_validate(record["bundle"])
