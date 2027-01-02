"""Shared contracts and wiring used by benchmark-owned tool bindings."""
from dataclasses import dataclass


@dataclass(frozen=True)
class CapControl:
    trajectory_limits: tuple[float, float, int]
    single_arm_trajectory: bool = False
    synchronized_all_arms: bool = False
    check_last_hold: bool = True
    scalar_joint_error: bool = False
    report_step_reward: bool = False
    gripper_mode: str = "ticks"
    gripper_steps: int = 30
    gripper_tolerance: float = 0.05


def motion_options(providers, *, camera):
    """Share external planner wiring while benchmarks retain their camera choice."""
    curobo = providers["curobo"]
    return {"ik_providers": {"pyroki": providers["pyroki"], "curobo": curobo},
            "trajectory_planning_providers": {"curobo": curobo},
            "integrated_pose_planning_providers": {"curobo-integrated": curobo},
            "default_camera": camera}
