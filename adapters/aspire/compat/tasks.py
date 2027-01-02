"""Keep native ASPIRE indices local; robot-service requests use task names."""
import json
import os
from pathlib import Path

from services.common.artifacts import write_json


def prepare_tasks(tasks, workspace):
    """Reuse workspace assignments so inherited/evaluated programs keep native IDs."""
    workspace = Path(workspace)
    if len({(task["benchmark"], task["suite"], task["task_name"]) for task in tasks}) != len(tasks):
        raise ValueError("duplicate ASPIRE task assignment")
    index = workspace / ".physical-rsi-tasks.json"
    previous = json.loads(index.read_text(encoding="utf-8")) if index.exists() else []
    if not previous:
        # Existing workspaces produced before this mapping may already hold native IDs.
        saved = sorted((workspace / "outputs").glob("tasks-*.json"),
                       key=lambda path: path.stat().st_mtime, reverse=True)
        wanted = {(task["benchmark"], task["suite"], task["task_name"]) for task in tasks}
        for path in saved:
            records = json.loads(path.read_text(encoding="utf-8"))
            identities = {(task["benchmark"], task["suite"], task["task_name"]) for task in records}
            if wanted <= identities:
                previous = records
                break
    by_name, by_id = {}, {}
    for task in previous:
        identity = (task["benchmark"], task["suite"], task["task_name"])
        number = (task["benchmark"], task["suite"], task["task_id"])
        if (type(task["task_id"]) is not int or task["task_id"] < 0
                or identity in by_name or number in by_id):
            raise ValueError("invalid or ambiguous saved ASPIRE task mapping")
        by_name[identity], by_id[number] = task["task_id"], task["task_name"]
    assigned = []
    for task in sorted(tasks, key=lambda item: (item["benchmark"], item["suite"], item["task_name"])):
        identity = (task["benchmark"], task["suite"], task["task_name"])
        prefix = identity[:2]
        number = by_name.get(identity, task.get("task_id"))
        if number is None:
            number = max((key[2] for key in by_id if key[:2] == prefix), default=-1) + 1
        if type(number) is not int or number < 0:
            raise ValueError("native task_id must be a non-negative integer")
        if task.get("task_id", number) != number:
            raise ValueError("native task index changed since the saved ASPIRE assignment")
        slot = (*prefix, number)
        if slot in by_id and by_id[slot] != task["task_name"]:
            raise ValueError("conflicting native ASPIRE task index")
        by_name[identity], by_id[slot] = number, task["task_name"]
        assigned.append({**task, "task_id": number})
    records = [{"benchmark": key[0], "suite": key[1], "task_name": key[2], "task_id": number}
               for key, number in sorted(by_name.items())]
    write_json(index, records)
    lookup = {(task["benchmark"], task["suite"], task["task_name"]): task for task in assigned}
    return [lookup[(task["benchmark"], task["suite"], task["task_name"])] for task in tasks]


def service_task(arguments):
    """Translate a native CLI request using the launcher's saved assignment."""
    result = dict(arguments)
    number = result.pop("task_id")
    task_file = os.environ.get("PHYSICAL_RSI_TASK_MAP")
    if not task_file:
        raise ValueError("native task indices require the launcher's task assignment")
    path = Path(task_file)
    records = json.loads(path.read_text(encoding="utf-8"))
    matches = [task for task in records if (result.get("benchmark") is None
                                          or task["benchmark"] == result["benchmark"])
               and task["suite"] == result["suite"] and task["task_id"] == number]
    if len(matches) != 1:
        raise ValueError("native task is not uniquely present in this experiment's assignment")
    result.update(benchmark=matches[0]["benchmark"], task_name=matches[0]["task_name"])
    return result
