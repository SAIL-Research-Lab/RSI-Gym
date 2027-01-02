"""Bind a persistent EmbodiedEvo code environment to Gym robot control."""
import numpy as np

from simulators.execution import CodeTask
from simulators.robodojo_api import RoboDojoLowLevelApi


class GymCodeTask(CodeTask):
    def __init__(self, control, *, training_job=None):
        super().__init__()
        # NumPy lazily imports formatting and reduction helpers. Load them before
        # the snippet's import hook restricts imports to public NumPy and math.
        sample = np.zeros(1)
        for op in (str, repr, np.ndarray.min, np.ndarray.max, np.ndarray.mean,
                   np.ndarray.sum, np.ndarray.std, np.ndarray.all, np.ndarray.any):
            op(sample)
        self._control = control
        self.training_job = training_job
        description = control.call("env.describe")
        self._task_prompt = description["task"]["instruction"]
        self._native = bool(description["action"].get("parameters", {}).get("native_action_types"))
        self.fps = round(1 / description["action"]["control_period_s"])
        self.native_step_limit = self.max_steps = control.call("env.get_env_meta")["max_episode_steps"]
        self.initialize(RoboDojoLowLevelApi(self))

    @property
    def control(self):
        return self.training_job.control if self.training_job is not None else self._control

    def _public(self, observation):
        obs = observation.copy()
        obs["vision"] = obs.pop("cameras")
        if self._native:
            # Keep the Gym fields for existing skills alongside RoboDojo's native names.
            state = {}
            for side, arm in (("left", "primary"), ("right", "secondary")):
                measured = obs["arms"][arm]
                state[f"{side}_arm_joint_state"] = measured["joint_positions"]
                state[f"{side}_ee_joint_state"] = measured["native_gripper_command"]
                state[f"{side}_ee_pose"] = measured["native_end_effector_pose"]
            obs.update(instruction=self.task_prompt(), state=state, additional_info={"frequency": self.fps},
                       action={k: v for k, v in state.items() if k.endswith("joint_state")})
            obs["vision"] = {
                name: dict(camera, color=camera["rgb"], shape=camera["rgb"].shape,
                           intrinsic_matrix=camera["intrinsics"], extrinsic_matrix=camera["world_from_camera"])
                for name, camera in obs["vision"].items()
            }
        return obs

    def reset(self, *, seed=None, options=None):
        if self.training_job is not None and self._restoring_scene:
            observation, _ = self.training_job.reset()
        else:
            observation, _ = self.control.call("env.reset")
        self.max_steps = self.control_steps + self.native_step_limit
        return self.start_episode(seed, self._public(observation),
                                  reset_info={"task_prompt": self.task_prompt()})

    def _commands(self, action):
        if not isinstance(action, dict):
            return action
        if "type" in action or not self._native:
            return [action]
        # Gym also accepts partial updates. EmbodiedEvo requires a complete native action.
        state = self._observation["state"]
        target = "ee_pose" if any(k.endswith("ee_pose") for k in action) else "arm_joint_state"
        required = {k for k in state if k.endswith((target, "ee_joint_state"))}
        if action.keys() != required:
            raise ValueError(f"Expected native action keys {sorted(required)}")
        for key, value in action.items():
            if np.shape(value) != np.shape(state[key]):
                raise ValueError(f"Expected {key} with shape {np.shape(state[key])}")
        return action

    def control_step(self, action):
        if not self.done:
            observation, _, terminated, truncated, info = self.control.call("env.step", self._commands(action))
            self.control_steps += observation["step_count"] - self._observation["step_count"]
            self.success = bool(info["task_success"])
            self.terminated, self.truncated = bool(terminated or self.success), bool(truncated)
            self.observe(self._public(observation))
        return self.transition(float(self.success))
