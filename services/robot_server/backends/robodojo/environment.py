"""RoboDojo numeric environment over the native task implementation.

Isaac starts before native task imports. HarnessEnv retains the installed
EvalEnv control bodies; source parity checks track them without modifying RoboDojo.
State uses metres, radians, seconds and XYZ+WXYZ poses in the named base frame.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from functools import cache
import importlib
import os
from pathlib import Path
import sys
from typing import Any, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .backend import _Task

CAMERA_NAMES = ("cam_head", "cam_left_wrist", "cam_right_wrist")
_SIMULATION_APP = None


class IKNoSolutionError(ValueError):
    """Native IK found no solution for a valid target pose."""


def _nearest_joint_solution(joints, seed, low, high):
    """Choose the closest equivalent X5 revolute angles inside the simulator limits."""
    period = 2 * np.pi
    first = np.ceil((low - joints) / period)
    last = np.floor((high - joints) / period)
    if np.any(first > last):
        raise IKNoSolutionError("no equivalent IK solution inside the joint limits")
    turns = np.clip(np.rint((seed - joints) / period), first, last)
    return joints + period * turns


def _pose7_to_matrix(pose):
    from transforms3d.quaternions import quat2mat

    values = np.asarray(pose, dtype=np.float64)
    if values.shape != (7,) or not np.all(np.isfinite(values)):
        raise ValueError("pose must be a finite [x,y,z,qw,qx,qy,qz] array")
    norm = np.linalg.norm(values[3:])
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("pose quaternion must be nonzero")
    transform = np.eye(4)
    transform[:3, :3] = quat2mat(values[3:] / norm)
    transform[:3, 3] = values[:3]
    return transform


def _matrix_to_pose7(matrix):
    from transforms3d.quaternions import mat2quat

    matrix = np.asarray(matrix, dtype=np.float64)
    if (matrix.shape != (4, 4) or not np.all(np.isfinite(matrix))
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8, rtol=0)):
        raise ValueError("pose transform must be a finite homogeneous 4x4 matrix")
    rotation = matrix[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5, rtol=0)):
        raise ValueError("pose rotation must be orthonormal with determinant +1")
    return np.concatenate((matrix[:3, 3], mat2quat(matrix[:3, :3])))


def _as_numpy(value: Any) -> np.ndarray:
    """把 IsaacLab 的 torch tensor 或 numpy 值统一复制为 numpy."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    array = np.asarray(value, dtype=np.float64).copy()
    if not np.all(np.isfinite(array)):
        raise ValueError("native robot state must contain finite values")
    return array


def _patch_curobo_planner_config() -> None:
    """Configure cuRobo once per simulator process before building planners."""
    planner = importlib.import_module("env.planner_manager.curobo_planner").CuroboPlanner
    original = planner._build_robot_and_scene_cfg
    if getattr(original, "_physical_rsi_locks", False):
        return

    # Warp retains each kernel's syntax tree. Reuse kernels with identical pose constants.
    pose = importlib.import_module("curobo._src.cost.cost_tool_pose")
    pose.create_goalset_pose_distance_kernel_with_constants = cache(
        pose.create_goalset_pose_distance_kernel_with_constants)

    def build_config(self, yml_data, table_height):
        robot_cfg, scene_model = original(self, yml_data, table_height)
        kinematics = robot_cfg["robot_cfg"]["kinematics"]
        cspace = kinematics.get("cspace", {})
        names = list(cspace.get("joint_names") or [])
        defaults = list(cspace.get("default_joint_position") or [])
        active = set(self.active_joints_name)
        if not kinematics.get("lock_joints") and len(names) == len(defaults):
            locks = {name: value for name, value in zip(names, defaults) if name not in active}
            if locks:
                kinematics["lock_joints"] = locks
        return robot_cfg, scene_model

    build_config._physical_rsi_locks = True
    planner._build_robot_and_scene_cfg = build_config


class _Environment:
    """单 env、双臂、joint_position 控制的 RoboDojo adapter."""

    gripper_holds_intermediate = True
    BASE_FRAME = "left_x5_base"
    SECONDARY_BASE_FRAME = "right_x5_base"

    def __init__(
        self,
        *,
        root: Path,
        env_cfg_type: str = "arx_x5",
        layout_seed: int = 0,
        device: str = "cuda:0",
        device_id: int = 0,
    ) -> None:
        if isinstance(layout_seed, bool) or not isinstance(layout_seed, int) or layout_seed < 0:
            raise ValueError("layout_seed must be a non-negative integer")
        self.root = root
        self.env_cfg_type = env_cfg_type
        self.layout_seed = layout_seed
        self.device = device
        self.device_id = int(device_id)
        self.controller = "JOINT_POSITION"
        self.control_frequency = 25.0
        self.control_period_s = 1.0 / self.control_frequency
        self._env: Any | None = None
        self._metadata: _Task | None = None
        self._task_context: dict | None = None
        self._raw_observation: Mapping[str, Any] | None = None
        self._target_robots: list[Any] = []
        self._articulations: dict[str, Any] = {}
        self._gripper_limits: dict[str, np.ndarray] = {}
        self._native_base_poses: dict[str, np.ndarray] = {}
        self._action_bounds: tuple[np.ndarray, np.ndarray] | None = None
        self._gripper_targets: dict[str, float] = {}
        self._elapsed_steps = 0
        self._seed: int | None = None
        self._layout_id: int | None = None
        self._last_reward: float | None = None

    @property
    def embodiment(self) -> str:
        return "robodojo"

    @property
    def current_time_s(self) -> float:
        return self._elapsed_steps * self.control_period_s

    @property
    def native_env(self) -> Any:
        return self._require_env()

    @property
    def metadata(self) -> _Task:
        if self._metadata is None:
            raise RuntimeError("reset() must be called before task metadata is available")
        return self._metadata

    @property
    def arms(self) -> tuple[str, ...]:
        return self.metadata.arms

    @property
    def seed(self) -> int:
        if self._seed is None:
            raise RuntimeError("reset() must be called before seed is available")
        return self._seed

    @property
    def selected_layout_id(self) -> int:
        if self._layout_id is None:
            raise RuntimeError("reset() must be called before layout id is available")
        return self._layout_id

    @property
    def camera_names(self) -> tuple[str, ...]:
        raw = self._raw_observation
        if raw is None:
            raise RuntimeError("reset() must be called before camera names are available")
        return tuple(name for name in CAMERA_NAMES if name in raw["vision"])

    @property
    def action_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if self._action_bounds is None:
            raise RuntimeError("reset() must be called before action bounds are available")
        return self._action_bounds[0].copy(), self._action_bounds[1].copy()

    def _require_env(self) -> Any:
        if self._env is None:
            raise RuntimeError("reset() must be called before using the RoboDojo adapter")
        return self._env

    def _launch_app(self) -> Any:
        """启动进程级 SimulationApp；必须在导入 task/env 模块之前完成."""
        global _SIMULATION_APP
        if _SIMULATION_APP is not None:
            return _SIMULATION_APP
        if str(self.root) not in sys.path:
            sys.path.insert(0, str(self.root))
        os.environ.setdefault("ROBODOJO_ROOT", str(self.root))

        # Resolve the installed Warp before Isaac adds its bundled version to sys.path.
        import warp as _warp  # noqa: F401

        from isaaclab.app import AppLauncher

        parser = argparse.ArgumentParser()
        AppLauncher.add_app_launcher_args(parser)
        args = parser.parse_args([])
        args.headless = True
        args.enable_cameras = True
        args.device = self.device
        # 与官方 eval_policy.sh 对齐，显式启用相机和 Replicator 扩展。
        args.kit_args = (
            (getattr(args, "kit_args", None) or "")
            + " --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"
        ).strip()

        # RoboDojo 要求相机与物理帧零延迟；其官方 main.py 也在启动前调用此函数。
        render_sync = importlib.import_module("env.camera_manager.capture.render_sync")
        render_sync.add_zero_delay_kit_args(args)
        _SIMULATION_APP = AppLauncher(args).app
        return _SIMULATION_APP

    def _create_environment(self, metadata: _Task) -> Any:
        """创建原生任务运行实例."""
        app = self._launch_app()
        _patch_curobo_planner_config()
        from omegaconf import OmegaConf

        load_file = importlib.import_module("utils.load_file")
        pipeline = importlib.import_module("utils.pipeline_utils")
        task_registry = importlib.import_module("task.RoboDojo.task_registry")
        obs_module = importlib.import_module("env.observation_manager.obs_manager")
        seed_module = importlib.import_module("env.seed_manager.seed_manager")
        capture_module = importlib.import_module("env.camera_manager.capture.tiled_capture_manager")

        _, task_class = task_registry.load_task_class(metadata.task_name)
        eval_cfg = load_file.load_yaml(
            str(self.root / "env_cfg" / f"{self.env_cfg_type}.yml")
        )
        eval_cfg.update(
            {
                "task_name": metadata.task_name,
                "num_envs": 1,
                "device_id": self.device_id,
                "eval_batch": False,
                "policy_name": "cap_harness",
                "additional_info": "",
                "seed": self.layout_seed,
                "physx_monitor_enabled": False,
            }
        )
        # Public sensors include metric depth and calibration; native defaults only provide RGB.
        observation = deepcopy(eval_cfg.get("observation", {}))
        vision = observation.setdefault("vision", {})
        vision.update(
            {"approximate_depth": False, "depth": True,
             "intrinsic_matrix": True, "extrinsic_matrix": True}
        )
        eval_cfg["observation"] = observation

        def env_yaml(kind: str, name: str) -> Any:
            return load_file.load_yaml(str(self.root / "env_cfg" / kind / f"{name}.yml"))

        env_cfg = OmegaConf.create(
            {
                "sim": env_yaml("sim", eval_cfg["config"]["sim"]),
                "scene": env_yaml("scene", eval_cfg["config"]["scene"]),
                "camera": env_yaml("camera", eval_cfg["config"]["camera"]),
                "robot": env_yaml("robot", eval_cfg["config"]["robot"]),
                "task_env": load_file.load_yaml(str(metadata.config_path)),
                "eval_cfg": eval_cfg,
                # HarnessEnv 不访问 deploy_cfg；保留空映射避免任务误判结构。
                "deploy_cfg": {},
            }
        )
        OmegaConf.update(env_cfg, "sim.scene.num_envs", 1, force_add=True)
        OmegaConf.update(env_cfg, "eval_cfg.num_envs", 1, force_add=True)
        env_cfg = pipeline.process_randomization(env_cfg)
        env_cfg, _ = pipeline.process_config(env_cfg, task_name=metadata.task_name)
        OmegaConf.update(
            env_cfg, "camera.default_frequency",
            eval_cfg["observation"].get("collect_freq", 25), force_add=True,
        )
        env_cfg.sim.seed = [0]

        # 为 annotator.common 与各相机独立配置同时启用深度，避免相机覆盖 common
        # 后丢失 distance_to_image_plane。
        annotators = env_cfg.camera.get("annotator", {})
        for capture_cfg in annotators.values():
            if isinstance(capture_cfg, Mapping) and capture_cfg.get("enabled", False):
                capture_cfg["distance_to_image_plane_capture"] = {
                    "type": "distance_to_image_plane", "device": "cpu"
                }

        ObsManager = obs_module.ObsManager
        SeedManager = seed_module.SeedManager
        UnStableError = importlib.import_module("utils.cluttered_generator").UnStableError

        class SlotCaptureManager(capture_module.TiledCaptureManager):
            def reset(self):
                # Native soft resets append duplicate render products and annotators.
                # Camera poses reset separately, and a new stage gets a new manager.
                if self.cameras is not self.camera_manager.cameras:
                    raise RuntimeError("RoboDojo camera handles changed during reset")
                if not self.tiled_cameras:
                    super().reset()

        class HarnessEnv(task_class):
            """复刻 EvalEnv 的仿真语义，不含 policy/视频/结果文件副作用."""

            def __init__(self, config, app):
                super().__init__(config, app)
                self.capture_manager = SlotCaptureManager(
                    self.num_envs, self.capture_config, self.camera_manager, self.device
                )
                self.eval_cfg = config.eval_cfg
                self.config_name = self.eval_cfg["config_name"]
                self.task_name = self.eval_cfg["task_name"]
                self.eval_seed = int(self.eval_cfg.get("seed", 0))
                self.physx_monitor_enabled = False
                self.robot_action_dim_info = pipeline.get_robot_action_dim_info(self.eval_cfg)
                self.unstable_nums = 0
                self.obs_manager = ObsManager(
                    obs_config=deepcopy(self.eval_cfg.get("observation", {})),
                    num_envs=self.num_envs,
                    dt=self.dt,
                    task_name=self.task_name,
                    description_cfg=self.eval_cfg.get("description", {}),
                    seeds_per_env=self.env_seed_list,
                )
                self.success = [True]
                self.end_flag = [False]
                self.take_action_cnt = [0]
                self.episode_nums = 1
                self.last_reward = 0.0
                self.unstable_envs: set[int] = set()
                self.scene_manager.layout_manager.replay = True
                self.seed_manager = SeedManager(self.eval_cfg)
                self.seed_manager.init_eval()

            def _post_setup_scene(self, sim):
                super()._post_setup_scene(sim)
                self.obs_manager.initialize(self)

            def reset(self, seed=None, options=None):
                layout_id = int(next(iter(seed)))
                self.env_seeds = [layout_id]
                self.success = [True]
                self.end_flag = [False]
                self.take_action_cnt = [0]
                self.episode_nums = 1
                self.last_reward = 0.0
                self.unstable_envs = set()
                self.scene_manager.layout_manager.set_saved_layout(
                    0, self.seed_manager.get_seed_scene_info(layout_id)
                )
                super().reset(seed=[layout_id], options=options)
                self.obs_manager.reset()
                self.setup_scene()
                self.robot_manager.set_origin_endpose()
                self.robot_manager.set_robot_init_state()
                self.reward_manager.init_state()
                # EvalEnv 在 episode 前注册 reward 检查，并预载 support 臂轨迹。
                self.run_reward()
                if hasattr(self, "get_score"):
                    self.get_score()
                if getattr(self, "interact", False) and hasattr(self, "query_support_arm_traj"):
                    self.query_support_arm_traj(env_idx=0)

            def mark_env_unstable(self, env_idx):
                self.unstable_envs.add(env_idx)

            def setup_scene(self):
                self.scene_manager.apply_saved_poses(env_idx_list=list(range(self.num_envs)))
                self._align_layout_success()
                success, unstable_envs = self.scene_manager.layout_manager.check_layout_stability(self)
                unstable_envs = [idx for idx in set(unstable_envs) if idx < self.num_envs]
                self.unstable_nums += len(unstable_envs)
                self.episode_nums -= len(unstable_envs)
                if not success or self.episode_nums <= 0:
                    raise UnStableError("All scene Unstable Error!")
                for _ in range(10):
                    self.render()
                for idx in range(200):
                    self.sim_step()
                    if idx % 5 == 0:
                        self.obs_manager.render_for_capture()
                        self.obs_manager.get_obs()
                if self.physx_monitor_enabled:
                    self._check_physx_broken_envs()

            def get_obs(self):
                return self.get_obs_batch(env_idx_list=[0])[0]

            def get_obs_batch(self, env_idx_list=None, last_frame=False):
                # Same native sensor capture; platform recording owns all media output.
                indices = list(range(self.num_envs)) if env_idx_list is None else env_idx_list
                self.obs_manager.render_for_capture()
                data = self.obs_manager.get_obs(env_idx_list=indices)
                return [{**deepcopy(data[index]), "env_idx": index} for index in indices]

            # Source-aligned with RoboDojo f57e1633 src/eval_client/eval_env.py.
            # The numerical control bodies below are copied verbatim. Keep parity
            # checks in tests/services/test_robodojo_control_parity.py when updating.

            def get_action_type(self, action):
                action_type = []
                for robot in self.robot_manager.robot_list:
                    if robot.type != "target":
                        continue
                    key_name = self.robot_manager.process_name(robot.arm_name)
                    if key_name in action.keys() and "joint" not in action_type:
                        action_type.append("joint")
                    key_name = f"{robot.arm_name.split('_')[0]}_ee_pose"
                    if key_name in action.keys() and "ee" not in action_type:
                        action_type.append("ee")
                if len(action_type) == 0:
                    raise ValueError(f"Cannot infer action type from action dict keys: {action.keys()}")
                if len(action_type) > 1:
                    raise ValueError(f"Multiple action types found in action dict keys: {action.keys()}")
                return action_type[0]

            def take_action(self, action):
                self.validate_action_dict(action)
                self.take_action_batch([action], env_idx_list=[0])

            def take_action_batch(self, actions_list, env_idx_list=None):
                if self.physx_monitor_enabled:
                    self._check_physx_broken_envs()
                control_info_list = []
                if env_idx_list is None:
                    env_idx_list = list(range(self.num_envs))
                for idx, env_idx in enumerate(env_idx_list):
                    action = actions_list[idx]
                    self.validate_action_dict(action)
                    action_type = self.get_action_type(action)
                    if self.take_action_cnt[env_idx] == self.step_lim or self.end_flag[env_idx]:
                        continue

                    self.take_action_cnt[env_idx] += 1
                    print(
                        f"env{env_idx} step: \033[92m{self.take_action_cnt[env_idx]} / {self.step_lim}\033[0m",
                        end="\r",
                    )
                    control_info = dict()
                    if action_type == "joint":
                        for robot in self.robot_manager.robot_list:
                            if robot.type != "target":
                                continue
                            key_name = self.robot_manager.process_name(robot.arm_name)
                            control_info[key_name] = {
                                "position": action[key_name],
                            }

                            key_name = self.robot_manager.process_name(robot.gripper_name)
                            if robot.ee_type == "gripper":
                                val = deepcopy(action[key_name][0])
                                val = np.clip(val, 0, 1)
                                if robot.gripper_move["sign"] == 1:
                                    val = val * (robot.gripper_scale[1] - robot.gripper_scale[0]) + robot.gripper_scale[0]
                                else:
                                    val = (1 - val) * (
                                        robot.gripper_scale[1] - robot.gripper_scale[0]
                                    ) + robot.gripper_scale[0]
                                vals = [
                                    val,
                                    val * robot.gripper_move["mimic"][1] + robot.gripper_move["mimic"][2],
                                ]
                                control_info[key_name] = {"position": vals}
                            elif robot.ee_type == "hand":
                                control_info[key_name] = {
                                    "position": action[key_name],
                                }
                            else:
                                pass
                    elif action_type == "ee":
                        for robot in self.robot_manager.robot_list:
                            if robot.type != "target":
                                continue
                            name = robot.arm_name.split("_")[0]
                            key_name = f"{name}_ee_pose"
                            obs_name = self.robot_manager.process_name(robot.arm_name)
                            target_pose = action[key_name]
                            ik_result = self.robot_manager.solve_ik(
                                target_pose=target_pose,
                                env_idx=env_idx,
                                robot=robot,
                            )
                            if ik_result["status"] == "Success":
                                control_info[obs_name] = {
                                    "position": ik_result["joint_value"],
                                }

                            key_name = self.robot_manager.process_name(robot.gripper_name)
                            if robot.ee_type == "gripper":
                                val = deepcopy(action[key_name][0])
                                val = np.clip(val, 0, 1)
                                if robot.gripper_move["sign"] == 1:
                                    val = val * (robot.gripper_scale[1] - robot.gripper_scale[0]) + robot.gripper_scale[0]
                                else:
                                    val = (1 - val) * (
                                        robot.gripper_scale[1] - robot.gripper_scale[0]
                                    ) + robot.gripper_scale[0]
                                vals = [
                                    val,
                                    val * robot.gripper_move["mimic"][1] + robot.gripper_move["mimic"][2],
                                ]
                                control_info[key_name] = {"position": vals}
                            elif robot.ee_type == "hand":
                                control_info[key_name] = {
                                    "position": action[key_name],
                                }
                            else:
                                pass
                    control_seq = self.process_control_info(control_info, env_idx)
                    control_info_list.append(control_seq)

                if len(control_info_list) > 0:
                    self.robot_manager.control_manager.push(env_idx_list, control_info_list)
                    while not self.have_empty(env_idx_list):
                        self.step(env_idx_list=env_idx_list)
                        if self.physx_monitor_enabled:
                            self._check_physx_broken_envs()
                            self._check_endpose_finite(env_idx_list)

                self.reward_manager.step(env_idx_list=env_idx_list)
                if getattr(self, "interact", False):
                    if hasattr(self, "query_support_arm_traj"):
                        for env_idx in env_idx_list:
                            self.query_support_arm_traj(env_idx=env_idx)
                    if hasattr(self, "check_support_arm_stable"):
                        for env_idx in env_idx_list:
                            self.check_support_arm_stable(env_idx=env_idx)
                self.is_episode_end()

            def process_control_info(self, control_info, env_idx):
                """Expand one-step `control_info` into a per-step control sequence.

                This method returns a list with `interpolation_nums` control dicts
                (deep copies of the input), then overwrites arm/gripper positions
                frame by frame:

                - First 80% (floor) steps: linear interpolation from current state
                    to target state.
                - Last 20% steps: hold the target state.

                Notes:
                - Arm joints are interpolated in joint space.
                - For grippers, interpolation is done on the primary scalar opening,
                    then mapped to mimic joints.
                - Gripper values are clamped to `robot.gripper_scale` to avoid
                    out-of-range commands.

                Args:
                        control_info: One-step target control dict for a single env.
                        env_idx: Environment index used to read current robot states.

                Returns:
                        List[dict]: A control sequence of length `interpolation_nums`.
                """
                interpolation_nums = int(self.obs_manager.collect_interval)
                if interpolation_nums <= 0:
                    return [deepcopy(control_info)]

                control_info_list = [deepcopy(control_info) for _ in range(interpolation_nums)]
                for robot in self.robot_manager.robot_list:
                    if robot.type != "target":
                        if hasattr(self, "support_arm_action") and len(self.support_arm_action[env_idx]) > 0:
                            for i in range(interpolation_nums):
                                if len(self.support_arm_action[env_idx]) == 0:
                                    break
                                control_info_list[i].update(self.support_arm_action[env_idx][0])
                                self.support_arm_action[env_idx].pop(0)

                    key_name = self.robot_manager.process_name(robot.arm_name)
                    if key_name in control_info.keys():
                        position = control_info[key_name]["position"]
                        current_position = self.robot_manager.get_joint(robot, env_idx_list=[env_idx])[env_idx]
                        if current_position is not None:
                            interp_count = int(np.floor(interpolation_nums * 0.8))

                            current_arr = np.array(current_position)
                            target_arr = np.array(position)

                            for i in range(interp_count):
                                alpha = (i + 1) / (interp_count + 1)
                                interp_pos = (1 - alpha) * current_arr + alpha * target_arr
                                control_info_list[i][key_name]["position"] = interp_pos.tolist()

                            for i in range(interp_count, interpolation_nums):
                                control_info_list[i][key_name]["position"] = target_arr.tolist()

                    key_name = self.robot_manager.process_name(robot.gripper_name)
                    if key_name in control_info.keys() and robot.ee_type == "gripper":
                        position = control_info[key_name]["position"][0]
                        current_position = self.robot_manager.get_end_effector_real_val(robot, env_idx_list=[env_idx])[
                            env_idx
                        ][0]
                        if current_position is not None:
                            interp_count = int(np.floor(interpolation_nums * 0.8))

                            scale = robot.gripper_scale
                            for i in range(interp_count):
                                alpha = (i + 1) / (interp_count + 1)
                                interp_pos = (1 - alpha) * current_position + alpha * position
                                interp_pos = np.clip(interp_pos, scale[0], scale[1])
                                vals = [
                                    interp_pos,
                                    interp_pos * robot.gripper_move["mimic"][1] + robot.gripper_move["mimic"][2],
                                ]
                                control_info_list[i][key_name]["position"] = vals

                            position = np.clip(position, scale[0], scale[1])
                            vals = [
                                position,
                                position * robot.gripper_move["mimic"][1] + robot.gripper_move["mimic"][2],
                            ]
                            for i in range(interp_count, interpolation_nums):
                                control_info_list[i][key_name]["position"] = vals

                return control_info_list

            def validate_action_dict(self, action_dict: dict) -> None:
                """Validate that a policy action dict uses the expected per-arm keys
                and per-key dimensions for this robot.

                Args:
                    action_dict: action mapping returned by the policy. Single-arm
                        robots use unprefixed keys (e.g. ``arm_joint_state``,
                        ``ee_pose``); bi-manual robots use ``left_``/``right_`` prefixes.

                Raises:
                    ValueError: unexpected keys, forbidden prefixes, or wrong dimensions.
                    TypeError: a value is not array-like.
                """
                arm_dims = deepcopy(self.robot_action_dim_info["arm_dim"])
                ee_dims = deepcopy(self.robot_action_dim_info["ee_dim"])

                if len(arm_dims) != len(ee_dims):
                    raise ValueError(
                        f"robot_action_dim_info mismatch: len(arm_dim)={len(arm_dims)} != len(ee_dim)={len(ee_dims)}"
                    )

                arm_count = len(arm_dims)

                if arm_count == 1:
                    expected = {
                        "arm_joint_state": arm_dims[0],
                        "ee_joint_state": ee_dims[0],
                        "ee_pose": 7,
                        "tcp_pose": 7,
                        "delta_ee_pose": 7,
                    }
                    forbidden_prefixes = ("left_", "right_")

                elif arm_count == 2:
                    expected = {
                        "left_arm_joint_state": arm_dims[0],
                        "left_ee_joint_state": ee_dims[0],
                        "left_ee_pose": 7,
                        "left_tcp_pose": 7,
                        "left_delta_ee_pose": 7,
                        "right_arm_joint_state": arm_dims[1],
                        "right_ee_joint_state": ee_dims[1],
                        "right_ee_pose": 7,
                        "right_tcp_pose": 7,
                        "right_delta_ee_pose": 7,
                    }
                    forbidden_prefixes = ()
                else:
                    raise ValueError(f"Unsupported arm count: {arm_count}")

                if forbidden_prefixes:
                    bad_prefixed_keys = [k for k in action_dict.keys() if k.startswith(forbidden_prefixes)]
                    if bad_prefixed_keys:
                        raise ValueError(f"Single-arm robot should not contain prefixed keys, but got: {bad_prefixed_keys}")
                unexpected_keys = [k for k in action_dict if k not in expected]
                if unexpected_keys:
                    raise ValueError(f"Unexpected state keys: {unexpected_keys}")

                for key, expected_dim in expected.items():
                    if key not in action_dict.keys():
                        continue
                    value = action_dict[key]

                    if not isinstance(value, (np.ndarray, list, tuple)):
                        raise TypeError(f"action_dict['{key}'] must be array-like, got {type(value)}")

                    arr = np.asarray(value)

                    if arr.ndim != 1:
                        raise ValueError(f"action_dict['{key}'] must be 1D, got shape {arr.shape}")

                    if arr.shape[0] != expected_dim:
                        raise ValueError(
                            f"action_dict['{key}'] dim mismatch: expected {expected_dim}, got shape {arr.shape}"
                        )

            def step(self, env_idx_list, decimation=1):
                meta_control_list = self.robot_manager.control_manager.pop(env_idx_list)
                for _ in range(decimation):
                    super().step(meta_control_list=meta_control_list)
                    self.sim_step(render=False)

            def _align_layout_success(self):
                for env_idx in range(self.num_envs):
                    if self.end_flag[env_idx]:
                        continue
                    if not self.scene_manager.layout_manager.layout_valid[env_idx]:
                        self.success[env_idx] = False
                        self.end_flag[env_idx] = True
                        self.episode_nums -= 1

            def have_empty(self, env_idx_list=None):
                if env_idx_list is None:
                    env_idx_list = list(range(self.num_envs))
                return len(self.get_control_empty(env_idx_list=env_idx_list)) != 0

            def get_control_empty(self, env_idx_list=None):
                if env_idx_list is None:
                    env_idx_list = list(range(self.num_envs))
                return self.robot_manager.control_manager.get_empty(env_idx_list=env_idx_list)

            def get_running_env_idx_list(self):
                return [idx for idx in range(self.num_envs) if not self.end_flag[idx]]

            def is_episode_end(self):
                pre_end_flag = deepcopy(self.end_flag)
                final_check = False
                for env_idx in range(self.num_envs):
                    if self.take_action_cnt[env_idx] >= self.step_lim or (
                        not self.success[env_idx] and not self.end_flag[env_idx]
                    ):
                        final_check = True
                        break
                reward_list = self.reward_manager.get_reward(final_check=final_check)
                self.last_reward = float(reward_list[0])  # Public Gym reward; no second evaluation.
                for env_idx in range(self.num_envs):
                    if self.end_flag[env_idx]:
                        continue
                    if reward_list[env_idx] > 1 - 1e-3:
                        self.end_flag[env_idx] = True
                        self.success[env_idx] = True
                        continue
                    if self.take_action_cnt[env_idx] >= self.step_lim or not self.success[env_idx]:
                        self.end_flag[env_idx] = True
                        self.success[env_idx] = False

                end_flag_changed_list = [
                    env_idx for env_idx in range(self.num_envs) if self.end_flag[env_idx] != pre_end_flag[env_idx]
                ]
                if len(end_flag_changed_list) > 0:
                    self.get_obs_batch(env_idx_list=end_flag_changed_list, last_frame=True)
                return all(self.end_flag)

        return HarnessEnv(env_cfg, app)

    def create_environment(self, task_ref) -> Any:
        self._metadata = task_ref
        self._env = self._create_environment(self._metadata)
        # Native IK graph replay can fail after public-scene trajectory planning.
        for planner in self._env.robot_manager.ik_solver.values():
            ik_core = planner.ik_solver.core
            ik_core.metrics_rollout._use_cuda_graph = False
            for optimizer in ik_core.optimizers:
                if optimizer.config.solver_type in {"mppi", "lbfgs"}:
                    optimizer._core.use_cuda_graph = False
        return self._env

    def reset(self, *, seed: int, options=None) -> dict:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        metadata = self.metadata
        self._seed = seed
        layout_count = len(self._env.seed_manager.seed_info)
        if layout_count == 0:
            raise RuntimeError(
                f"no saved layouts for {metadata.task_name}; expected Assets/Eval_Layout/"
                f"RoboDojo/{self._env.config_name}/{self.layout_seed}/{metadata.task_name}_N.json"
            )
        # RoboDojo 的 episode seed 是 0 基 layout 索引；layout_seed 选择另一套布局目录。
        self._layout_id = seed
        self._env.reset(seed=[self._layout_id], options=options)
        self._target_robots = [
            robot for robot in self._env.robot_manager.robot_list if robot.type == "target"
        ]
        if len(self._target_robots) != len(self.arms):
            raise RuntimeError(
                f"expected {len(self.arms)} target arms, got {len(self._target_robots)}"
            )
        # 关节速度来自 IsaacLab Articulation.data 公共 API；缓存引用以避免每步查 Scene。
        self._articulations = {
            arm: self._env.robot_manager.scene[
                f"robot{self._env.robot_manager.robot_list.index(robot)}"
            ]
            for arm, robot in zip(self.arms, self._target_robots, strict=True)
        }
        self._gripper_limits = {
            arm: _as_numpy(self._articulations[arm].data.joint_pos_limits[
                0, robot.gripper_joint_indices[0]])
            for arm, robot in zip(self.arms, self._target_robots, strict=True)
        }
        # X5 bases are fixed for the layout. Keep the measured native poses from reset.
        self._native_base_poses = {
            arm: _as_numpy(self._env.robot_manager.get_link_pose(
                robot, robot.base_link, env_idx_list=[0], is_relative=True)[0])
            for arm, robot in zip(self.arms, self._target_robots, strict=True)
        }
        self._action_bounds = self._read_action_bounds()
        self._elapsed_steps = 0
        self._last_reward = None
        self._raw_observation = self._env.get_obs()
        instruction = self._raw_observation.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            raise RuntimeError("RoboDojo reset did not provide the native episode instruction")
        metadata = replace(metadata, language=instruction)
        self._metadata = metadata
        self._task_context = dict(
            suite=metadata.suite_name,
            task_name=metadata.task_name,
            language=instruction,
            family=metadata.family,
            metadata={
                "task_ref": metadata.task_ref,
                "layout_seed": self.layout_seed,
                "layout_id": self._layout_id,
                "is_random_variant": metadata.is_random_variant,
            },
        )
        observation = self.get_observation()
        self._gripper_targets = dict(observation["robot_state"]["gripper_positions"])
        return observation

    def _read_action_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lower: list[float] = []
        upper: list[float] = []
        for arm, robot in zip(self.arms, self._target_robots, strict=True):
            articulation = self._articulations[arm]
            # IsaacLab 2.x ArticulationData.soft_joint_pos_limits: (env, joint, 2)。
            limits = _as_numpy(
                articulation.data.soft_joint_pos_limits[0, robot.arm_joint_indices]
            )
            lower.extend(limits[:, 0].tolist())
            upper.extend(limits[:, 1].tolist())
            lower.append(0.0)
            upper.append(1.0)
        return np.asarray(lower), np.asarray(upper)

    def world_from_base(self) -> np.ndarray:
        return _pose7_to_matrix(self._target_robots[0].entity_origin_pose)

    def _primary_from_world(self) -> np.ndarray:
        return np.linalg.inv(self.world_from_base())

    def _primary_from_secondary(self) -> np.ndarray:
        return self._primary_from_world() @ _pose7_to_matrix(
            self._target_robots[1].entity_origin_pose
        )

    @staticmethod
    def _link_from_tcp(robot) -> np.ndarray:
        """Keep native X5 axes, moving the origin into the finger contact region."""
        # X5's native 0.145 m grasp reference lies inside both distal finger pads
        # (URDF link6-local X: 0.14257..0.15757 m); their Z range contains zero.
        offset = float(robot.gripper_bias)
        if not np.isfinite(offset) or offset <= 0:
            raise ValueError("X5 gripper_bias must be a positive finite distance in metres")
        transform = np.eye(4)
        transform[0, 3] = offset
        return transform

    def robot_description(self) -> dict:
        low, high = self.action_bounds
        arm_models = {}
        offset = 0
        for arm, robot in zip(self.arms, self._target_robots, strict=True):
            end = offset + len(robot.arm_joints_name)
            spawn = self._articulations[arm].cfg.spawn
            arm_models[arm] = {
                "arm_name": robot.arm_name,
                "base_link": robot.base_link,
                "urdf": str(robot.urdf_path),
                "collision_config": str(robot.curobo_yml_path),
                "usd": str(spawn.usd_path),
                "scale": getattr(spawn, "scale", None),
                "joint_limits": np.column_stack((low[offset:end], high[offset:end])).tolist(),
                "gripper_limits": self._gripper_limits[arm].tolist(),
                "gripper_scale": [float(value) for value in robot.gripper_scale],
                "gripper_sign": int(robot.gripper_move["sign"]),
            }
            offset = end + 1  # The flattened action has one gripper slot after each arm.
        return dict(
            embodiment=self.embodiment,
            model="dual_x5",
            arm_models=arm_models,
            native_world_origin=_as_numpy(self._require_env().robot_manager.scene.env_origins[0]).tolist(),
            end_effector_links={arm: robot.ee_link_name
                                for arm, robot in zip(self.arms, self._target_robots, strict=True)},
            controller_metadata={
                "robot_model": "dual_x5",
                "arm_dof": {arm: len(robot.arm_joints_name)
                            for arm, robot in zip(self.arms, self._target_robots, strict=True)},
                "end_effector_reference": "grasp_center",
                "end_effector_axes": {"finger_forward": "+X", "gripper_opening": "+/-Y"},
                "position_units": "m",
                "quaternion_order": "wxyz",
                "ik_backends": [os.environ.get("CAP_HARNESS_NATIVE_IK_NAME", "curobo")],
                "trajectory_planners": ["interpolation", "curobo"],
                "pose_planners": ["composed", "curobo-integrated"],
                "planning_scene_source": "public_rgbd_and_stationary_arm",
                "simultaneous_arm_planning": False,
            },
        )

    def _camera_observation(self, name: str) -> dict:
        if self._raw_observation is None:
            raise RuntimeError("reset() must be called before reading cameras")
        raw = self._raw_observation["vision"][name]
        rgb = np.ascontiguousarray(np.asarray(raw["color"], dtype=np.uint8)[..., :3])
        depth_m = np.asarray(raw["depth"], dtype=np.float64).reshape(rgb.shape[:2])
        depth_m = np.where(np.isfinite(depth_m), depth_m, 0.0)
        world_from_camera = np.asarray(raw["extrinsic_matrix"], dtype=np.float64)
        primary_from_camera = self._primary_from_world() @ world_from_camera
        return dict(
            rgb=rgb,
            depth_m=np.ascontiguousarray(depth_m),
            intrinsics=np.asarray(raw["intrinsic_matrix"], dtype=np.float64),
            world_from_camera=world_from_camera,
            frame=f"camera/{name}",
            camera_pose=_matrix_to_pose7(primary_from_camera),
            timestamp_s=self.current_time_s,
        )

    @staticmethod
    def _normalized_gripper(robot: Any, raw: np.ndarray, limits: np.ndarray) -> float:
        value = float(raw[0])
        low, high = limits
        if not np.isfinite(limits).all() or high <= low:
            raise RuntimeError(f"invalid gripper joint limits for {robot.robot_name}: {limits}")
        if robot.gripper_move["sign"] == 1:
            normalized = (value - low) / (high - low)
        else:
            normalized = (high - value) / (high - low)
        return float(np.clip(normalized, 0.0, 1.0))

    @staticmethod
    def _native_gripper_target(robot: Any, position: float, limits: np.ndarray) -> float:
        # Keep native closing preload; intermediate widths use physical joint limits.
        if position == 0:
            return 0.0
        low, high = limits
        native_low, native_high = robot.gripper_scale
        if not np.isfinite(robot.gripper_scale).all() or native_high <= native_low:
            raise RuntimeError(f"invalid gripper command scale for {robot.robot_name}: {robot.gripper_scale}")
        opening = position if robot.gripper_move["sign"] == 1 else 1 - position
        value = low + opening * (high - low)
        target = ((value - native_low) if robot.gripper_move["sign"] == 1 else (native_high - value))
        target /= native_high - native_low
        return float(np.clip(target, 0.0, 1.0))

    def get_robot_state(self) -> dict:
        env = self._require_env()
        native_state = self._raw_observation["state"]
        joints: dict[str, np.ndarray] = {}
        velocities: dict[str, np.ndarray] = {}
        poses: dict[str, np.ndarray] = {}
        grippers: dict[str, float] = {}
        gripper_joints: dict[str, np.ndarray] = {}
        native_poses: dict[str, np.ndarray] = {}
        native_grippers: dict[str, np.ndarray] = {}
        primary_from_world = self._primary_from_world()
        for arm, robot in zip(self.arms, self._target_robots, strict=True):
            articulation = self._articulations[arm]
            joints[arm] = _as_numpy(
                env.robot_manager.get_joint(robot, env_idx_list=[0])[0]
            )
            velocities[arm] = _as_numpy(
                articulation.data.joint_vel[0, robot.arm_joint_indices]
            )
            world_from_ee = _pose7_to_matrix(
                env.robot_manager.get_real_endpose(
                    robot, env_idx_list=[0], is_relative=False
                )[0]
            )
            poses[arm] = _matrix_to_pose7(
                primary_from_world @ world_from_ee @ self._link_from_tcp(robot))
            raw_gripper = _as_numpy(
                env.robot_manager.get_end_effector_real_val(robot, env_idx_list=[0])[0]
            )
            grippers[arm] = self._normalized_gripper(robot, raw_gripper, self._gripper_limits[arm])
            gripper_joints[arm] = raw_gripper
            side = robot.arm_name.split("_", 1)[0]
            native_poses[arm] = _as_numpy(native_state[f"{side}_ee_pose"])
            native_grippers[arm] = _as_numpy(native_state[env.robot_manager.process_name(robot.gripper_name)])
        return dict(
            joint_positions=joints,
            joint_velocities=velocities,
            end_effector_poses=poses,
            gripper_positions=grippers,
            gripper_joint_positions=gripper_joints,
            native_base_poses=self._native_base_poses,
            native_end_effector_poses=native_poses,
            native_gripper_commands=native_grippers,
            base_frame=self.BASE_FRAME,
            joint_names={arm: tuple(robot.arm_joints_name)
                         for arm, robot in zip(self.arms, self._target_robots, strict=True)},
            timestamp_s=self.current_time_s,
            embodiment=self.embodiment,
        )

    def get_task_context(self) -> dict:
        if self._task_context is None:
            raise RuntimeError("reset() must be called before reading task context")
        return self._task_context

    def get_observation(self) -> dict:
        return dict(
            cameras={name: self._camera_observation(name) for name in self.camera_names},
            robot_state=self.get_robot_state(),
            base_transforms={"primary": np.eye(4), "secondary": self._primary_from_secondary()},
            task_context=self.get_task_context(),
            timestamp_s=self.current_time_s,
        )

    def native_observation(self):
        """Native camera and proprioception packet from the last reset or action."""
        return self._raw_observation

    def step(self, action: np.ndarray | dict) -> tuple:
        """Advance one step with flat Gym targets or a native controller action."""
        if isinstance(action, dict):
            if "trajectory" in action:
                if len(action) != 1 or not isinstance(action["trajectory"], dict):
                    raise ValueError("expected one trajectory window")
                window = dict(action["trajectory"])
                motion = self.arm_motion(window.pop("arm"))
                env = self._require_env()
                before = env.take_action_cnt[0]
                details = motion.execute_window(**window)
                return self._finish_step(before, details)
            native = self._resolve_native_action(action)
            transition = self._step_native(native)
            transition[-1]["native_action"] = native
            return transition
        env = self._require_env()
        native, offset = {}, 0
        for arm, robot in zip(self.arms, self._target_robots, strict=True):
            count = len(robot.arm_joints_name)
            native[env.robot_manager.process_name(robot.arm_name)] = action[offset:offset + count].tolist()
            gripper = float(action[offset + count])
            target = self._native_gripper_target(robot, gripper, self._gripper_limits[arm])
            native[env.robot_manager.process_name(robot.gripper_name)] = [target]
            self._gripper_targets[arm] = gripper
            offset += count + 1
        return self._step_native(native)

    def _resolve_native_action(self, action: dict) -> dict:
        """Check native targets and retain omitted joint and gripper setpoints."""
        manager = self._require_env().robot_manager
        grippers = {manager.process_name(robot.gripper_name): robot for robot in self._target_robots}
        joints = {manager.process_name(robot.arm_name): robot for robot in self._target_robots}
        poses = {robot.arm_name.split("_", 1)[0] + "_ee_pose" for robot in self._target_robots}
        supplied = action.keys()
        native = {name: _as_numpy(value).tolist() for name, value in action.items()}
        if supplied == poses | grippers.keys():
            return native
        if not action or not supplied <= joints.keys() | grippers.keys():
            raise ValueError("expected a native joint update or complete dual-arm end-effector targets")

        low, high = self.action_bounds
        offset = 0
        for name, robot in joints.items():
            end = offset + len(robot.arm_joints_name)
            if name in supplied:
                target = np.asarray(native[name])
                if target.shape != (end - offset,) or np.any(target < low[offset:end]) or np.any(target > high[offset:end]):
                    raise ValueError(f"{name} must match the native arm joint limits")
            offset = end + 1

        previous = manager.control_manager.prev_control[0]
        for name in joints.keys() - supplied:
            native[name] = _as_numpy(previous[name]["position"]).tolist()
        for name, robot in grippers.items():
            if name not in supplied:
                native[name] = [self._normalized_gripper(
                    robot, previous[name]["position"], np.asarray(robot.gripper_scale))]
        return native

    def _step_native(self, action: dict) -> tuple:
        """Advance one native RoboDojo action through the regular episode path."""
        env = self._require_env()
        steps_before = env.take_action_cnt[0]
        env.take_action(action)
        return self._finish_step(steps_before, {})

    def _finish_step(self, steps_before, details):
        env = self._require_env()
        self._last_reward = float(env.last_reward)
        if env.unstable_envs:
            raise RuntimeError("RoboDojo layout became unstable during evaluation")
        self._elapsed_steps += env.take_action_cnt[0] - steps_before
        self._raw_observation = env.get_obs()
        ended = bool(env.end_flag[0])
        timed_out = bool(ended and not env.success[0] and env.take_action_cnt[0] >= env.step_lim)
        return self.get_observation(), self._last_reward, ended and not timed_out, timed_out, {
            "layout_id": self._layout_id, "layout_seed": self.layout_seed, "task_score": self.task_score(), **details}

    def forward_kinematics(self, arm, joint_targets):
        """Return link poses in the frame of native_end_effector_pose."""
        robot = self._target_robots[self.arms.index(arm)]
        solver = self.native_env.robot_manager.ik_solver[robot.robot_name]
        root = _pose7_to_matrix(self._native_base_poses[arm])
        poses = []
        for target in joint_targets:
            state = solver._build_joint_state(np.asarray(target))
            tool = solver.motion_planner.compute_kinematics(state).tool_poses.to_dict()[solver.ee_link]
            position = _as_numpy(tool.position).reshape(3) - solver.frame_bias
            quaternion = _as_numpy(tool.quaternion).reshape(4)
            poses.append(_matrix_to_pose7(root @ _pose7_to_matrix(np.r_[position, quaternion])))
        return np.asarray(poses)

    def arm_motion(self, arm):
        """Bind native motion commands to the current layout and articulation."""
        from .motion import ArmMotion

        if arm not in self.arms:
            raise ValueError(f"unknown arm: {arm!r}")
        robot = self._target_robots[self.arms.index(arm)]
        limits = self._articulations[arm].data.soft_joint_pos_limits[0, robot.arm_joint_indices]
        return ArmMotion(self._require_env(), robot, _as_numpy(limits))

    def plan_position_path(self, arm, xyz):
        motion = self.arm_motion(arm)
        position = _as_numpy(xyz)
        if position.shape != (3,):
            raise ValueError("expected a world xyz position")
        side = motion.robot.arm_name.split("_", 1)[0]
        measured = _as_numpy(self._raw_observation["state"][f"{side}_ee_pose"])
        return motion.plan_poses([np.r_[position, measured[3:]]], position_only=True)

    def plan_arm_path(self, arm, target_pose):
        """Plan a single arm to a native end-link pose in world xyz/wxyz."""
        if arm not in self.arms:
            raise ValueError(f"unknown arm: {arm!r}")
        target = _as_numpy(target_pose)
        if target.shape != (7,) or (norm := np.linalg.norm(target[3:])) < 1e-8:
            raise ValueError("target_pose must contain world xyz and a nonzero wxyz quaternion")
        target[3:] /= norm
        manager = self._require_env().robot_manager
        robot = self._target_robots[self.arms.index(arm)]
        target[:3] -= _as_numpy(manager.scene.env_origins[0])
        result = manager.planner[robot.robot_name].plan_path(
            curr_joint_pos=manager.get_joint(robot, env_idx_list=[0])[0],
            target_ee_pose=target.tolist(),
            real_robot_pose=robot.entity_origin_pose,
        )
        if result.get("status") != "Success":
            return {"status": result.get("status", "Fail")}
        path = _as_numpy(result["position"])
        if path.ndim != 2 or not len(path) or path.shape[1] != len(robot.arm_joint_indices):
            raise ValueError("native planner returned an invalid joint trajectory")
        return {"status": "Success", "position": path.tolist()}

    def solve_ik(self, arm, target_world_pose, seed_joints):
        if arm not in self.arms:
            raise ValueError(f"unknown arm: {arm}")
        robot = self._target_robots[self.arms.index(arm)]
        # Public targets describe the grasp centre; native cuRobo solves link6.
        target = _matrix_to_pose7(
            _pose7_to_matrix(target_world_pose) @ np.linalg.inv(self._link_from_tcp(robot)))
        seed = np.asarray(seed_joints, dtype=np.float64)
        if seed.shape != (len(robot.arm_joints_name),) or not np.all(np.isfinite(seed)):
            raise ValueError("IK seed must be a finite joint vector in radians")
        planner = self.native_env.robot_manager.ik_solver[robot.robot_name]
        result = planner.solve_ik_to_joint(seed, target.tolist(),
                                         real_robot_pose=deepcopy(robot.entity_origin_pose))
        status = result.get("status")
        if status != "Success":
            error = IKNoSolutionError if status == "Fail" else RuntimeError
            raise error(f"native IK failed for {arm}: {status}")
        joints = np.asarray(result["joint_value"], dtype=np.float64)
        if joints.shape != seed.shape or not np.all(np.isfinite(joints)):
            raise RuntimeError("native IK returned an invalid joint vector")
        low, high = self.action_bounds
        start = self.arms.index(arm) * (seed.size + 1)
        limits = slice(start, start + seed.size)
        return _nearest_joint_solution(joints, seed, low[limits], high[limits])

    def check_success(self) -> bool:
        env = self._require_env()
        # success 在 reset 后为 sticky True，只有 episode 结束后才可作为结果读取。
        return bool(env.end_flag[0] and env.success[0])

    def compute_reward(self) -> float | None:
        return self._last_reward

    def task_score(self) -> float:
        """Read the current native score on the benchmark's 0–100 scale."""
        return float(self._require_env().reward_manager.get_score()[0])

    def _close_environment(self) -> None:
        if self._env is not None:
            self._env.close()
        self._env = None
        self._raw_observation = None
        self._articulations = {}
        self._gripper_limits = {}
        self._native_base_poses = {}
        self._target_robots = []

    def close(self) -> None:
        # Episode 保存记录后调用；仅关闭任务环境，保留进程级 SimulationApp。
        self._close_environment()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
