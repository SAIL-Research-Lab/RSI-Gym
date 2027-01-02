"""Benchmark wrapper contract and simulator-independent shared facilities."""
from abc import ABC, abstractmethod
import atexit
from contextlib import contextmanager
from contextvars import ContextVar
import functools
import os
from pathlib import Path
import sys

from services.common.budget import emit_usage
from services.common.telemetry import Span
from ..type import ActionSpec

_resetting = ContextVar("robot_resetting", default=False)


class BenchmarkWrapper(ABC):
    def __init__(self, *, benchmark, python_executable=None, variables=None,
                 gpu=None, execution_backend=None):
        self.benchmark = benchmark
        self.python_executable = python_executable or sys.executable
        if os.path.dirname(self.python_executable):
            self.python_executable = str(Path(self.python_executable).expanduser().resolve())
        self.variables = dict(variables or {})
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in self.variables.items()):
            raise ValueError("robot.variables must contain string keys and values")
        inherited_gpu = os.environ.get("PHYSICAL_RSI_GPU")
        self.gpu = gpu if gpu is not None else (
            int(inherited_gpu) if inherited_gpu is not None else None)
        self.execution_backend = execution_backend or os.environ.get("PHYSICAL_RSI_GPU_BACKEND", "local")
        self.native_env = None
        self.reset_started_at: float | None = None
        self.raw_observation = None
        self.terminated = self.truncated = False
        self._environment_key = None
        self._close_at_exit = False

    @property
    def registry(self):
        return self._registry

    @property
    def environment_instructions(self) -> str:
        """Benchmark guidance included in public task descriptions; empty by default."""
        return ""

    @abstractmethod
    def get_task(self, suite, task_name):
        """Resolve one native task by suite and task name."""

    @abstractmethod
    def create_environment(self, task, spec):
        """Construct and return the original environment; do not reset it here."""

    def warm(self):
        """Initialize the simulator runtime before the first task arrives."""

    def environment_key(self, task, spec):
        """Settings fixed at construction; an equal key reuses the open environment, None disables reuse."""
        return (task.suite_name, task.task_name, spec.control_mode,
                spec.camera_width, spec.camera_height, spec.max_steps)

    def prepare_environment(self, task, spec):
        """Reuse the open environment for an equal key, otherwise replace it; return whether it was reused."""
        key = self.environment_key(task, spec)
        if key is not None and self.native_env is not None and key == self._environment_key:
            self.task, self.spec = task, spec
            return True
        self.close()
        self.create_environment(task, spec)
        self._environment_key = key
        if not self._close_at_exit:
            # Registered after the first construction, so it runs before simulator shutdown hooks.
            atexit.register(self.close)
            self._close_at_exit = True
        return False

    def release_environment(self, *, reusable):
        """Keep a cleanly finished environment for the next episode; close anything else."""
        if not reusable or self._environment_key is None:
            self.close()

    def reset(self, *, seed, options=None):
        """Reset a native sensor-dict environment configured by create_environment."""
        self.seed = seed
        with metered_reset():
            self.raw_observation = self.native_env.reset()
        return self._reset_result()

    @abstractmethod
    def observe(self):
        """Return numeric sensors described by observation_spec(), without stepping."""

    def observation_spec(self):
        """Return the bindings established during reset, stable for the episode."""
        return self._observation_spec

    def render_camera(self, name, *, height, width):
        """Return normalized camera sensors and calibration at the requested size."""
        raise NotImplementedError(f"camera rendering is not provided by {self.benchmark}")

    def encode_joints(self, joint_targets, gripper_targets, *, current_joints):
        """Encode complete joint and gripper targets into one controller action."""
        raise NotImplementedError(f"joint control is not provided by {self.benchmark}")

    def step(self, action):
        """Use a native Gym five-tuple; other native protocols are adapted by their wrapper."""
        self.raw_observation, reward, terminated, truncated, info = self.native_env.step(
            controller_action(action, self.action_space))
        self.terminated, self.truncated = bool(terminated), bool(truncated)
        return self.observe(), float(reward), self.terminated, self.truncated, dict(info)

    def _reset_result(self, **info):
        """Declare default numeric sensor spaces and assemble the reset response."""
        import numpy as np

        self.terminated = self.truncated = False
        observation = self.observe()
        spec = self.observation_spec()
        bounds = {key: (0, 255) for key in spec.image_fields}
        bounds.update({camera["depth"]: (0, np.inf) for camera in spec.cameras.values() if "depth" in camera})
        for arm in spec.arms.values():
            if "gripper_position" in arm:
                bounds[arm["gripper_position"]] = (0, 1)
        self.observation_space = sensor_space(observation, bounds=bounds)
        if "task" not in info:
            info["task"] = self.feedback(self.task)["task"]
        return observation, info

    def action_spec(self):
        """Assemble control semantics declared during environment construction."""
        return ActionSpec(self.spec.control_mode, self.control_period_s,
                          self.arms, self.action_parameters)

    def feedback(self, task, *, environment=None):
        """Default result format; subclasses add task metadata or protocol evidence."""
        state = None
        if environment is not None:
            success = self.check_success()
            state = {"seed": int(self.seed), "task_success": None if success is None else bool(success),
                     "terminated": bool(self.terminated), "truncated": bool(self.truncated)}
        return {"task": {"benchmark": self.benchmark, "suite": task.suite_name,
                        **({"task_id": task.task_id} if hasattr(task, "task_id") else {}),
                        "task_name": task.task_name,
                        "instruction": task.language, "family": task.family,
                        "environment_instructions": self.environment_instructions,
                        "task_ref": task.task_ref, "initialization": {}}, "environment": state}

    def check_success(self):
        """Use the native public predicate unless the benchmark needs another one."""
        return self.native_env.check_success()

    def close(self):
        self._environment_key = None
        if self.native_env is not None:
            self.native_env.close()
            self.native_env = None

    def images(self, observation):
        """Read already-normalized RGB fields declared by the observation spec."""
        import numpy as np

        return {name: np.ascontiguousarray(observation[camera["rgb"]])
                for name, camera in self.observation_spec().cameras.items() if "rgb" in camera}

    def runtime_env(self):
        env = {**os.environ, **self.variables}
        if self.gpu is not None:
            container = self.execution_backend == "harbor"
            env.update(PHYSICAL_RSI_GPU=str(self.gpu),
                       PHYSICAL_RSI_GPU_BACKEND=self.execution_backend,
                       CUDA_DEVICE_ORDER="PCI_BUS_ID",
                       CUDA_VISIBLE_DEVICES="0" if container else str(self.gpu),
                       MUJOCO_EGL_DEVICE_ID="0" if container else str(self.gpu))
            if container:
                env["NVIDIA_VISIBLE_DEVICES"] = str(self.gpu)
                capabilities = set(env.get("NVIDIA_DRIVER_CAPABILITIES", "").split(",")) - {""}
                env["NVIDIA_DRIVER_CAPABILITIES"] = ",".join(sorted(capabilities | {"compute", "utility", "graphics"}))
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (
            str(Path(__file__).resolve().parents[3]), env.get("PYTHONPATH"))))
        return env


def sensor_space(sensors, *, bounds):
    """Build numeric spaces from sensor shapes/dtypes and wrapper-supplied bounds."""
    import numpy as np
    from gymnasium import spaces

    result = {}
    for key, value in sensors.items():
        array = np.asarray(value)
        low, high = bounds.get(key, (-np.inf, np.inf))
        result[key] = spaces.Box(low, high, shape=array.shape, dtype=array.dtype)
    return spaces.Dict(result)


def controller_action(action, action_space):
    import numpy as np

    action = np.asarray(action, dtype=action_space.dtype)
    if (action.shape != action_space.shape or not np.all(np.isfinite(action))
            or np.any(action < action_space.low) or np.any(action > action_space.high)):
        raise ValueError("action must match the environment action space")
    return action


def _metered():
    """Read the current execution's metering mode; a reused environment may serve both modes."""
    return os.environ.get("PHYSICAL_RSI_METERED") != "0"


def meter_environment(env):
    """Charge native ticks, including calls made during reset."""
    if getattr(env, "_physical_rsi_metered", False):
        return env
    step = env.step

    @functools.wraps(step)
    def measured_step(*args, **kwargs):
        if not _metered():
            return step(*args, **kwargs)
        emit_usage(physical_steps=1, reset_steps=int(_resetting.get()))
        with Span("environment.step", os.environ.get("PHYSICAL_RSI_TRACE_FILE")):
            return step(*args, **kwargs)

    env.step = measured_step
    env._physical_rsi_metered = True
    return env


@contextmanager
def metered_reset():
    if _metered():
        emit_usage(resets=1)
    token = _resetting.set(True)
    try:
        with Span("environment.reset", os.environ.get("PHYSICAL_RSI_TRACE_FILE")):
            yield
    finally:
        _resetting.reset(token)


def meter_adapter(adapter, factory_name):
    """Instrument native control ticks, including otherwise invisible reset settling."""
    if not _metered():
        return
    factory, reset = getattr(adapter, factory_name), adapter.reset
    if getattr(factory, "_physical_rsi_metered", False):
        return
    @functools.wraps(factory)
    def make(self, *args, **kwargs):
        with Span("environment.create", os.environ.get("PHYSICAL_RSI_TRACE_FILE")):
            env = factory(self, *args, **kwargs)
        return meter_environment(env)

    @functools.wraps(reset)
    def measured_reset(self, *args, **kwargs):
        with metered_reset():
            return reset(self, *args, **kwargs)

    make._physical_rsi_metered = True
    setattr(adapter, factory_name, make)
    adapter.reset = measured_reset
