"""RoboDojo tool contributions and native Isaac controller bindings."""
from functools import partial
import os

import numpy as np
from scipy.spatial.transform import Rotation

from services.tooling.control import CapControl

from .environment import _matrix_to_pose7, _pose7_to_matrix


CONTROL = CapControl((0.10, 0.05, 5), report_step_reward=True,
    gripper_mode="synchronized", gripper_steps=30)


def _options(adapter, providers):
    from cap_harness.contracts import MotionStrategy
    from services.robot_server.executors.cap.tools import NativeIKProvider
    from .grasping import X5GraspProvider
    from .planning import NativeCuroboProvider

    solver = os.environ.get("CAP_HARNESS_NATIVE_IK_NAME", "curobo")
    planner = NativeCuroboProvider(adapter.episode.wrapper)
    return {"ik_providers": {solver: NativeIKProvider(
                adapter.episode.wrapper.solve_ik, adapter.episode.wrapper.world_from_base)},
            "grasp_providers": {"contact-graspnet": X5GraspProvider(providers["graspnet"])},
            "trajectory_planning_providers": {"curobo": planner},
            "integrated_pose_planning_providers": {"curobo-integrated": planner},
            "default_camera": os.environ.get("CAP_HARNESS_DEFAULT_CAMERA", adapter.camera_names[0]),
            "default_motion_strategy": MotionStrategy(ik_solver=solver,
                trajectory_planner="interpolation", pose_planner="composed")}


def cap(*, episode):
    """Bind native IK and existing RoboDojo trajectory and gripper rules."""
    return {"control": CONTROL, "services": ("sam3", "graspnet"), "configure": _options}


def _cartesian_ik(episode, arm, translation, rotation, observation):
    """Apply the delta in the reported primary-base frame and solve IK in world coordinates."""
    binding = episode.env.observation_spec().arms[arm]
    target = _pose7_to_matrix(np.concatenate((observation[binding["eef_position"]],
                                              observation[binding["eef_quaternion"]])))
    target[:3, 3] += translation
    target[:3, :3] = Rotation.from_rotvec(rotation).as_matrix() @ target[:3, :3]
    wrapper = episode.wrapper
    target_world = _matrix_to_pose7(wrapper.world_from_base() @ target)
    seed = observation[binding["joint_positions"]]
    return wrapper.solve_ik(arm, target_world, seed)


def asp(*, episode):
    spec = episode.env.action_spec()
    if spec.control_mode != "joint_position":
        return {}
    return {"cartesian_ik": partial(_cartesian_ik, episode)}
