"""RoboDojo task lookup and benchmark wrapper over the numeric environment."""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
import os
from pathlib import Path
from typing import Any

import yaml

from ..base import BenchmarkWrapper, meter_environment, metered_reset
from ...type import ObservationSpec
from .environment import CAMERA_NAMES, _Environment


def _layout_overrides(task_name):
    # These two tasks have only 30 saved layouts in arx_x5/0.
    if task_name in {"arrange_largest_number", "sort_nesting_dolls_by_size"}:
        return {str(seed): [1, seed - 30] for seed in range(30, 35)}
    return {}


def _saved_layout(task_name, seed):
    return _layout_overrides(task_name).get(str(seed), (0, seed))


@dataclass(frozen=True)
class _Task:
    suite_name: str
    task_name: str
    dimension: str
    is_random_variant: bool
    step_lim: int
    native_eval_nums: int
    data_source: str
    scene_config: str
    robot_config: str
    config_path: Path
    language: str

    @property
    def task_ref(self):
        return f"{self.suite_name}/{self.task_name}"

    @property
    def family(self):
        return self.dimension

    @property
    def horizon(self):
        return self.step_lim

    @property
    def arms(self):
        return ("primary", "secondary")

    def to_manifest_record(self):
        return {key: value for key, value in asdict(self).items() if key != "config_path"} | {
            "task_ref": self.task_ref, "family": self.family, "arms": list(self.arms)}


def _robodojo_root() -> Path:
    """Use the native checkout explicitly configured for the robot service."""
    configured = os.environ.get("ROBODOJO_ROOT")
    if not configured:
        raise ValueError(
            "Set robot.variables.ROBODOJO_ROOT to the RoboDojo checkout. "
            "Its native env/global_configs.py resolves Assets relative to that checkout."
        )
    return Path(configured).expanduser().resolve()


def _load_dimension_tasks(tasks_root: Path) -> dict[str, tuple[str, ...]]:
    """AST 提取 RoboDojo scripts/internal/task_inventory.py 的 DIMENSION_TASKS.

    不 import 该脚本（避免拉动 RoboDojo 内部依赖），只读取字面量字典。
    """
    inventory_path = tasks_root.parents[1] / "scripts" / "internal" / "task_inventory.py"
    if not inventory_path.is_file():
        raise ValueError(
            f"RoboDojo inventory script not found: {inventory_path}"
        )
    tree = ast.parse(inventory_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "DIMENSION_TASKS" and node.value is not None:
                return ast.literal_eval(node.value)
    raise ValueError(
        f"DIMENSION_TASKS not found in {inventory_path}"
    )


def _extract_step_lim(task_py: Path) -> int:
    """从 tasks/<name>.py 中 AST 提取 ``self.step_lim = <int>``."""
    tree = ast.parse(task_py.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Attribute)
                    and target.attr == "step_lim"
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "self"
                    and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, int)
                ):
                    return int(node.value.value)
    raise ValueError(f"step_lim not found in {task_py}")


def _load_task_overrides(config_dir: Path) -> dict[str, dict[str, Any]]:
    """读 _task.yml，返回 common 默认值 + 每个任务的覆盖项."""
    task_yml = config_dir / "_task.yml"
    if not task_yml.is_file():
        raise ValueError(f"_task.yml not found in {config_dir}")
    data = yaml.safe_load(task_yml.read_text(encoding="utf-8")) or {}
    return {
        "common": data.get("common", {}) or {},
        "tasks": data.get("tasks", {}) or {},
    }


class RoboDojoWrapper(BenchmarkWrapper):
    def runtime_env(self):
        """Export the RoboDojo checkout so query/adapter subprocesses can import env/task."""
        env = super().runtime_env()
        if self.gpu is not None and self.execution_backend == "local":
            env.pop("CUDA_VISIBLE_DEVICES", None)
        if env.get("ROBODOJO_ROOT"):
            root = Path(env["ROBODOJO_ROOT"]).expanduser().resolve()
            env["ROBODOJO_ROOT"] = str(root)
            env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(root), env.get("PYTHONPATH"))))
        return env

    def _new_environment(self, layout_seed=0):
        device = self.gpu if self.gpu is not None and self.execution_backend == "local" else 0
        return _Environment(root=_robodojo_root(), layout_seed=layout_seed, device=f"cuda:{device}", device_id=device)

    def warm(self):
        self._new_environment()._launch_app()

    def environment_key(self, task, spec):
        return None

    def create_environment(self, task, spec):
        if spec.control_mode != "joint_position" or spec.init_mode != "saved":
            raise ValueError("RoboDojo requires saved initialization and joint-position control")
        self.task, self.spec = task, spec
        layout_set, _ = _saved_layout(task.task_name, spec.seed)
        self.native_env = meter_environment(self._new_environment(layout_seed=layout_set))
        self.control_period_s = self.native_env.control_period_s
        self.arms = tuple(task.arms)
        self.action_parameters = {"controller": "JOINT_POSITION", "joint_units": "rad", "gripper": "0=closed, 1=open",
            "encoding": "absolute_joint_position", "gripper_holds_intermediate": True,
            "controllable_gripper_arms": self.arms, "native_action_types": ["joint", "ee", "trajectory"]}
        self.native_env.create_environment(task)
        return self.native_env

    def encode_joints(self, joint_targets, gripper_targets, *, current_joints):
        action = []
        for arm in self.arms:
            action.extend(joint_targets[arm])
            action.append(gripper_targets[arm])
        return action

    def step(self, action):
        """Apply a native controller action or the standard Gym vector."""
        if not isinstance(action, dict):
            return super().step(action)
        self.raw_observation, reward, terminated, truncated, info = self.native_env.step(action)
        self.terminated, self.truncated = bool(terminated), bool(truncated)
        return self.observe(), float(reward), self.terminated, self.truncated, dict(info)

    def plan_arm_path(self, arm, target_pose):
        return self.native_env.plan_arm_path(arm, target_pose)

    def solve_ik_pose(self, arm, pose):
        return self.native_env.arm_motion(arm).solve_ik(pose)

    def plan_position_path(self, arm, xyz):
        return self.native_env.plan_position_path(arm, xyz)

    def plan_pose_path(self, arm, poses, linear_axis=None):
        return self.native_env.arm_motion(arm).plan_poses(poses, linear_axis=linear_axis)

    def plan_joint_path(self, arm, joints):
        return self.native_env.arm_motion(arm).plan_joints(joints)

    def reset(self, *, seed, options=None):
        import numpy as np
        from gymnasium import spaces

        mode = (options or {}).get("init_mode", self.spec.init_mode)
        if mode != "saved":
            raise ValueError("RoboDojo supports saved initialization only")
        self.seed = seed
        with metered_reset():
            _, layout_id = _saved_layout(self.task.task_name, seed)
            self.raw_observation = self.native_env.reset(seed=layout_id, options=options)
        low, high = self.native_env.action_bounds
        self.action_space = spaces.Box(low, high, dtype=np.float64)
        state = self.raw_observation["robot_state"]
        self._observation_spec = ObservationSpec(
            arms={arm: {"joint_names": tuple(state["joint_names"][arm]), "pose_frame": state["base_frame"],
                        "joint_positions": f"robot{index}_joint_pos", "joint_velocities": f"robot{index}_joint_vel",
                        "eef_position": f"robot{index}_eef_pos", "eef_quaternion": f"robot{index}_eef_quat",
                        "gripper_position": f"robot{index}_gripper", "base_transform": f"robot{index}_base_transform",
                        "gripper_joint_positions": f"robot{index}_finger_pos",
                        "native_base_pose": f"robot{index}_native_base_pose",
                        "native_end_effector_pose": f"robot{index}_native_eef_pose",
                        "native_gripper_command": f"robot{index}_native_gripper_command"}
                  for index, arm in enumerate(self.arms)},
            cameras={name: {"rgb": f"{name}_image", "depth": f"{name}_depth",
                            "intrinsics": f"{name}_intrinsics", "pose": f"{name}_pose",
                            "world_from_camera": f"{name}_world_from_camera",
                            "pose_frame": state["base_frame"], "camera_axes": "usd"}
                     for name in self.raw_observation["cameras"]},
            robot=self.native_env.robot_description())
        return self._reset_result(task=self.feedback(self.task, environment=self.native_env)["task"],
                                  task_score=self.native_env.task_score())

    def observe(self):
        observation = self.raw_observation
        sensors = {}
        for name, binding in self.observation_spec().cameras.items():
            camera = observation["cameras"][name]
            sensors[binding["rgb"]] = camera["rgb"]
            sensors[binding["depth"]] = camera["depth_m"]
            sensors[binding["intrinsics"]] = camera["intrinsics"]
            sensors[binding["pose"]] = camera["camera_pose"]
            sensors[binding["world_from_camera"]] = camera["world_from_camera"]
        state = observation["robot_state"]
        for arm, binding in self.observation_spec().arms.items():
            sensors[binding["joint_positions"]] = state["joint_positions"][arm]
            sensors[binding["joint_velocities"]] = state["joint_velocities"][arm]
            pose = state["end_effector_poses"][arm]
            sensors[binding["eef_position"]] = pose[:3]
            sensors[binding["eef_quaternion"]] = pose[3:]
            sensors[binding["gripper_position"]] = [state["gripper_positions"][arm]]
            sensors[binding["base_transform"]] = observation["base_transforms"][arm]
            sensors[binding["gripper_joint_positions"]] = state["gripper_joint_positions"][arm]
            sensors[binding["native_base_pose"]] = state["native_base_poses"][arm]
            sensors[binding["native_end_effector_pose"]] = state["native_end_effector_poses"][arm]
            sensors[binding["native_gripper_command"]] = state["native_gripper_commands"][arm]
        return sensors

    @property
    def environment_instructions(self) -> str:
        return Path(__file__).with_name("instructions.md").read_text(encoding="utf-8")

    def get_task(self, suite, task_name):
        # Query only the requested task; no task enumeration or numeric identity.
        if (not isinstance(task_name, str) or not task_name.isidentifier()
                or task_name.startswith("_")):
            raise ValueError("task_name must be a native task module name")
        tasks_root = _robodojo_root() / "task/RoboDojo"
        dimensions = _load_dimension_tasks(tasks_root)
        dimension = next((key for key, names in dimensions.items()
                          if task_name.removesuffix("_random") in names), None)
        random_variant = task_name.endswith("_random")
        expected = "generalization_random" if random_variant else (dimension or "").replace("-", "_")
        if dimension is None or suite != expected or (random_variant and dimension != "generalization"):
            raise ValueError(f"unknown RoboDojo task: {suite}/{task_name}")
        config = tasks_root / "config" / f"{task_name}.yml"
        task_py = tasks_root / "tasks" / f"{task_name}.py"
        if not config.is_file() or not task_py.is_file():
            raise ValueError(f"task config/module missing: {suite}/{task_name}")
        overrides = _load_task_overrides(config.parent)
        settings = {**overrides["common"], **(overrides["tasks"].get(task_name) or {})}
        return _Task(suite, task_name, dimension, random_variant, _extract_step_lim(task_py),
            int(settings.get("eval_nums", 50)), str(settings.get("data_source", "datagen")),
            str(settings.get("scene_config", "default")), str(settings.get("robot_config", "dual_x5")),
            config, f"Execute the RoboDojo task: {task_name}.")

    def world_from_base(self):
        return self.native_env.world_from_base()

    def solve_ik(self, arm, target_world_pose, seed_joints):
        return self.native_env.solve_ik(arm, target_world_pose, seed_joints)

    def feedback(self, task, *, environment=None):
        feedback = super().feedback(task, environment=environment)
        record = feedback["task"]
        layout_seed = self.native_env.layout_seed if environment is not None else 0
        record["initialization"].update(modes=["saved"], default="saved",
                                        strategy="layout_replay", saved_state_index="layout_id" if layout_seed else "seed",
                                        seeded_uses_saved_state=True, layout_seed=layout_seed,
                                        layout_overrides=_layout_overrides(task.task_name))
        record.update({
                "instruction_source": "runtime_layout", "instruction_is_placeholder": True,
                "variant": "random" if task.is_random_variant else "standard",
                "step_lim": task.step_lim, "native_eval_nums": task.native_eval_nums,
                "data_source": task.data_source, "scene_config": task.scene_config,
                "robot_config": task.robot_config, "arms": list(task.arms), "horizon": task.horizon,
                "robots": ["left_x5", "right_x5"], "camera_names": list(CAMERA_NAMES),
                "env_configuration": "arx_x5"})
        state = feedback["environment"]
        if environment is not None:
            context = self.native_env.get_task_context()
            record.update(instruction=context["language"], instruction_source="runtime_layout",
                          instruction_is_placeholder=False)
            record["initialization"]["layout_id"] = self.native_env.selected_layout_id
            state.update(layout_seed=self.native_env.layout_seed, layout_id=self.native_env.selected_layout_id)
        return feedback
