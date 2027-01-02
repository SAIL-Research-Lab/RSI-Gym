"""Training execution boundary, independent of the research Agent's container."""
from abc import ABC, abstractmethod
from pathlib import Path


class TrainingBackend(ABC):
    @abstractmethod
    def execute(self, arguments: dict, output_dir: Path, *, cancel_event=None, on_usage=None) -> dict:
        """Train one submitted candidate and return its checkpoint reference and metric artifacts.

        A future training service owns job scheduling and GPU assignment.
        VLA / world-model implementations own their data, model and training semantics.
        Implementations must honor cancellation and report actual usage through on_usage.
        This contract does not launch jobs or expose a usable training service by itself.
        """
