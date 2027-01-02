"""Public task lookup and exact-name selection; no simulator imports."""
from urllib.parse import urlencode

from .http import HttpClient


def task_identity(task):
    """Return the task fields used by robot job requests."""
    return {key: task[key] for key in ("benchmark", "suite", "task_name")}


class TaskClient(HttpClient):
    def resolve(self, spec):
        selected = []
        for identity in spec["names"]:
            suite, name = identity.rsplit("/", 1)
            task = self.request("/v1/task?" + urlencode({"benchmark": spec["benchmark"],
                                                       "suite": suite, "task_name": name}))
            expected = {"benchmark": spec["benchmark"], "suite": suite, "task_name": name}
            if not isinstance(task, dict) or any(task.get(key) != value for key, value in expected.items()):
                raise ValueError(f"task service returned a different task: {spec['benchmark']}/{identity}")
            selected.append(task)
        return selected
