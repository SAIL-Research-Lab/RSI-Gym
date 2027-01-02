"""LIBERO-Pro tool contributions and motion settings."""
from services.tooling.control import CapControl, motion_options


CONTROL = CapControl((0.02, 0.01, 119),
    single_arm_trajectory=True, scalar_joint_error=True,
    gripper_mode="position", gripper_steps=60)


def _options(adapter, providers):
    return motion_options(providers, camera="agentview")


def cap(*, episode):
    """Provide LIBERO control behavior and external planner bindings."""
    return {"control": CONTROL, "services": ("sam3", "graspnet", "pyroki", "curobo"),
            "configure": _options}
