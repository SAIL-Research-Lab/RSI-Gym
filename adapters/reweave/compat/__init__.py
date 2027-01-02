"""ReWeave job settings available to the launcher without native or numerical dependencies."""
from typing import NamedTuple

from adapters.asp.env import control_arguments as asp_arguments


class NativeRobot(NamedTuple):
    name: str
    environment: str
    arguments: tuple[str, ...]


ROBOTS = {
    "libero-pro": NativeRobot("libero", "Gym LIBERO-Pro", ("--libero-type", "pro")),
    "robodojo": NativeRobot("robodojo", "Gym RoboDojo", ()),
}


def control_arguments(task):
    arguments = asp_arguments(task)
    if task["benchmark"] == "libero-pro":
        # The native toolkit issues its own settling actions and records them.
        arguments.update(executor="asp", init_mode="saved", control_mode="ee_delta",
                         benchmark_options={"settle_steps": 0, "include_scene_state": True,
                                            "include_native_eef_pose": True})
    return arguments


def job_arguments(task):
    arguments = {**control_arguments(task), "executor": "asp"}
    if task["benchmark"] == "libero-pro":
        # The native high-resolution camera tools request 1024 x 1024 images.
        arguments["benchmark_options"]["render_size"] = 1024
    return arguments
