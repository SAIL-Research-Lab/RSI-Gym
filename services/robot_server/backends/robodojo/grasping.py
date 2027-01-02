"""Translate Contact-GraspNet's +Z approach convention to X5's +X TCP."""
from dataclasses import replace

import numpy as np

from cap_harness.geometry import matrix_to_pose


# Contact-GraspNet predicts the gripper base, 0.1034 m behind the contact
# centre along +Z. X5 targets the contact centre, with +X as its approach.
_GRASP_FROM_X5 = np.array([[0., 0., -1., 0.], [0., 1., 0., 0.],
                           [1., 0., 0., .1034], [0., 0., 0., 1.]])


class X5GraspProvider:
    requires_opencv_camera = True

    def __init__(self, provider):
        self.provider = provider

    def generate_grasps(self, *args, **kwargs):
        result = self.provider.generate_grasps(*args, **kwargs)
        if not result.ok:
            return result
        return replace(result, grasps=tuple(
            replace(candidate,
                pose=matrix_to_pose(candidate.pose.as_matrix() @ _GRASP_FROM_X5,
                                    frame=candidate.frame),
                metadata={**candidate.metadata, "end_effector_convention": "x5"})
            for candidate in result.grasps))
