"""Data types shared by native method adapters and runners."""
from typing import Any, TypedDict


class ExperimentManifest(TypedDict):
    """Shared experiment fields; native launch parameters belong to each runner."""
    method: str
    experiment_id: str
    workspace_id: str
    experiment_dir: str
    context: dict[str, str]


class MethodReport(TypedDict):
    """Public results supplied by a method's native result reader."""
    metrics: dict[str, Any]
    artifacts: list[dict[str, str]]
    native: dict[str, Any]
