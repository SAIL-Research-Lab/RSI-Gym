"""Robosuite tool contributions and motion settings."""
from services.tooling.control import CapControl, motion_options


CONTROL = CapControl((0.02, 0.01, 119), synchronized_all_arms=True)


def _options(adapter, providers):
    return motion_options(providers, camera="agentview")


def cap(*, episode):
    """Provide robosuite control behavior and external planner bindings."""
    return {"control": CONTROL, "services": ("sam3", "graspnet", "pyroki", "curobo"),
            "configure": _options}
