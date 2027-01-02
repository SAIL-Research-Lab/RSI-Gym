"""Episode data and control semantics, independent of simulator imports."""
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ActionSpec:
    control_mode: str
    control_period_s: float
    arms: tuple[str, ...]
    parameters: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ObservationSpec:

    arms: dict = field(default_factory=dict)
    cameras: dict = field(default_factory=dict)
    robot: dict = field(default_factory=dict)

    @property
    def image_fields(self):
        return tuple(camera["rgb"] for camera in self.cameras.values() if "rgb" in camera)

    @property
    def media_fields(self):
        return tuple(camera[kind] for camera in self.cameras.values()
                     for kind in ("rgb", "depth") if kind in camera)


class StepLimitReached(RuntimeError):
    """The policy attempted to exceed its episode control-step budget."""


@dataclass(frozen=True)
class EpisodeSpec:
    task: object
    seed: int
    max_steps: int
    init_mode: str = "saved"
    camera_width: int = 800
    camera_height: int = 512
    control_mode: str = "joint_position"
    max_episode_time_s: float = -1
    benchmark_options: dict = field(default_factory=dict)

    def __post_init__(self):
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        for name in ("max_steps", "camera_width", "camera_height"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        horizon = getattr(self.task, "horizon", None)
        if horizon is not None:
            object.__setattr__(self, "max_steps", min(self.max_steps, horizon))


@dataclass(frozen=True)
class PolicyResult:
    ok: bool
    value: object = None
    error: object = None


@dataclass
class EpisodeState:
    step_count: int = 0
    terminated: bool = False
    truncated: bool = False
    limit_reached: str | None = None  # Platform limit that truncated this episode.
    deadline: float | None = None
    success_at: float | None = None
    online_time_s: float | None = None


@dataclass
class EpisodeResult:
    run_dir: Path
    execution_ok: bool = False
    task_success: bool | None = None
    protocol_success: bool | None = None
    protocol_evidence: object = None
    feedback: dict = field(default_factory=dict)
    termination_reason: str = "harness_error"
    error: object = None
    cleanup_errors: list[str] = field(default_factory=list)


@dataclass
class Episode:
    """Trusted context supplied to the executor's policy callback."""
    spec: EpisodeSpec
    wrapper: object
    recording: object
    state: EpisodeState = field(default_factory=EpisodeState)
    env: object = None
    info: dict = field(default_factory=dict)
