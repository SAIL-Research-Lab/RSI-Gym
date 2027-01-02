"""Model feedback: converged programs as success-filtered demonstration collectors.

The harness is the data source, the model the learner: successful open-loop
rollouts of a converged program become expert data for perturbed scenes that ship
no demonstrations. Interface only in P1; the collector lands with the post-training
work. Nothing flows back into the harness.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass
class Trajectory:
    """One successful episode: observations, actions, and the run it came from."""

    suite: str
    task_id: int
    episode: int
    seed: int
    obs: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)


class Collector(Protocol):
    """A source of success-filtered trajectories from a converged program."""

    def collect(self, *, suite: str, task_id: int, episodes: list[int]) -> list[Trajectory]:
        ...


def collect(
    *,
    suite: str,
    task_id: int,
    episodes: list[int],
    out_path: str | Path,
) -> list[Trajectory]:
    """Collect successful episodes of a converged program and write them to ``out_path``.

    Only rollouts whose diagnostics report task success are kept (the loop's own
    hard gate), so the output is success-filtered by construction."""
    raise NotImplementedError(
        "P2: load the converged code package, run it open-loop on the requested "
        "episodes, keep successes (diagnostics.success), serialize to HDF5/LeRobot."
    )
