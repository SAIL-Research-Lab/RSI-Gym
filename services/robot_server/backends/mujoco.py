"""MuJoCo sensor normalization shared by LIBERO and robosuite."""
from abc import abstractmethod

import numpy as np

from .base import BenchmarkWrapper
from ..type import ObservationSpec


def transform(sim, kind, name):
    result = np.eye(4)
    result[:3, :3] = np.asarray(getattr(sim.data, f"get_{kind}_xmat")(name)).reshape(3, 3)
    result[:3, 3] = getattr(sim.data, f"get_{kind}_xpos")(name)
    return result


def pose7(matrix):
    from transforms3d.quaternions import mat2quat

    # Keep the native adapter's correction for numerical rotation drift.
    u, _, vh = np.linalg.svd(matrix[:3, :3])
    if np.linalg.det(u @ vh) < 0:
        u[:, -1] *= -1
    return np.concatenate((matrix[:3, 3], mat2quat(u @ vh)))


class MuJoCoBenchmarkWrapper(BenchmarkWrapper):
    """Read robot sensors in subclasses, normalize cameras and assemble public fields here."""

    @abstractmethod
    def _robot_state(self, base_from_world):
        """Return numeric per-arm joint_positions, optional velocities, eef_pose and gripper_position."""

    def _reset_result(self, **info):
        sim = self.native_env.sim
        base_from_world = np.linalg.inv(transform(sim, "body", "robot0_base"))
        states = self._robot_state(base_from_world)
        arms = {}
        for index, arm in enumerate(self.arms):
            prefix = f"robot{index}"
            binding = {"joint_names": self.joint_names[arm], "pose_frame": self.base_frame,
                       "joint_positions": f"{prefix}_joint_pos", "base_transform": f"{prefix}_base_transform"}
            if "joint_velocities" in states[arm]:
                binding["joint_velocities"] = f"{prefix}_joint_vel"
            if "eef_pose" in states[arm]:
                binding.update(eef_position=f"{prefix}_eef_pos", eef_quaternion=f"{prefix}_eef_quat")
            if "native_end_effector_pose" in states[arm]:
                binding["native_end_effector_pose"] = f"{prefix}_native_eef_pose"
            if "gripper_position" in states[arm]:
                binding["gripper_position"] = f"{prefix}_gripper"
            else:
                binding["fixed_tool"] = True
            if "gripper_joint_positions" in states[arm]:
                binding["gripper_joint_positions"] = f"{prefix}_gripper_joint_pos"
            arms[arm] = binding
        cameras = {name: {"rgb": f"{name}_image", "depth": f"{name}_depth",
                         "intrinsics": f"{name}_intrinsics", "pose": f"{name}_pose",
                         "pose_frame": self.base_frame}
                   for name in self.camera_names}
        self._observation_spec = ObservationSpec(arms, cameras, {
            "embodiment": self.embodiment, "model": self.robot_model,
            "end_effector_links": self.end_effector_links, "world_from_base": "world_from_base"})
        return super()._reset_result(**info)

    def observe(self):
        sim = self.native_env.sim
        base_from_world = np.linalg.inv(transform(sim, "body", "robot0_base"))
        states, observation = self._robot_state(base_from_world), {"world_from_base": np.linalg.inv(base_from_world)}
        for index, (arm, binding) in enumerate(self.observation_spec().arms.items()):
            state = states[arm]
            observation[binding["joint_positions"]] = state["joint_positions"]
            if "joint_velocities" in binding:
                observation[binding["joint_velocities"]] = state["joint_velocities"]
            if "eef_position" in binding:
                observation[binding["eef_position"]] = state["eef_pose"][:3]
                observation[binding["eef_quaternion"]] = state["eef_pose"][3:]
            if "native_end_effector_pose" in binding:
                observation[binding["native_end_effector_pose"]] = state["native_end_effector_pose"]
            if "gripper_position" in binding:
                observation[binding["gripper_position"]] = np.array([state["gripper_position"]])
            if "gripper_joint_positions" in binding:
                observation[binding["gripper_joint_positions"]] = state["gripper_joint_positions"]
            observation[binding["base_transform"]] = base_from_world @ transform(sim, "body", f"robot{index}_base")
        for name, binding in self.observation_spec().cameras.items():
            camera = self._camera(name, base_from_world)
            for quantity in ("rgb", "depth", "intrinsics", "pose"):
                observation[binding[quantity]] = camera[quantity]
        return observation

    def _camera(self, name, base_from_world):
        raw = self.raw_observation
        return self._camera_data(name, base_from_world, raw[f"{name}_image"], raw[f"{name}_depth"])

    def render_camera(self, name, *, height, width):
        if name not in self.camera_names:
            raise ValueError(f"unknown camera: {name}")
        sim = self.native_env.sim
        rgb, depth = sim.render(width=width, height=height, camera_name=name, depth=True)
        base_from_world = np.linalg.inv(transform(sim, "body", "robot0_base"))
        return self._camera_data(name, base_from_world, rgb, depth)

    def _camera_data(self, name, base_from_world, rgb, depth):
        sim = self.native_env.sim
        rgb = np.ascontiguousarray(rgb[::-1])
        depth = np.asarray(depth, dtype=np.float64).reshape(rgb.shape[:2])[::-1]
        extent = float(sim.model.stat.extent)
        near, far = float(sim.model.vis.map.znear) * extent, float(sim.model.vis.map.zfar) * extent
        depth_m = np.ascontiguousarray(near / (1.0 - depth * (1.0 - near / far)))
        height, width = rgb.shape[:2]
        fovy = sim.model.cam_fovy[sim.model.camera_name2id(name)]
        focal = 0.5 * height / np.tan(np.deg2rad(fovy) / 2)
        image_axes = np.diag((1.0, -1.0, -1.0, 1.0))
        return {"rgb": rgb, "depth": depth_m,
                "intrinsics": np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]]),
                "pose": pose7(base_from_world @ transform(sim, "camera", name) @ image_axes)}
