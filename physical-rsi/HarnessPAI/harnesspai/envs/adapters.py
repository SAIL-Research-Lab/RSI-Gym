"""Benchmark + VLA adapters so the capability eval is not welded to LIBERO / pi0.5.

The rollout loop in :mod:`eval_rollout` is generic: it drives a
:class:`BenchmarkAdapter` (env lifecycle, episodes, obs normalization, success
signal) and a :class:`VLAPolicy` (connect / infer / close). To add a benchmark or
a VLA, write a subclass and register it — nothing in the loop changes.

Contract between the two sides is the normalized :class:`StepObs`:
  * the benchmark produces it from its raw obs (which image keys / proprio layout
    are benchmark-specific);
  * the policy consumes it and packs its own wire format (resize / field names are
    VLA-specific).

Defaults registered here: benchmark ``libero_10`` (and the other libero suites),
policy ``pi05`` (openpi websocket). Both use the helpers in
:mod:`harnesspai.envs.libero.runtime`.
"""

from __future__ import annotations

import abc
import logging
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger("capability.adapters")

from harnesspai.envs.libero import runtime as libero_rt
from harnesspai.infra import services


# --------------------------------------------------------------------------- #
# normalized observation passed benchmark -> policy
# --------------------------------------------------------------------------- #
@dataclass
class StepObs:
    """Benchmark-agnostic view of one env step.

    images: named full-resolution RGB frames the policy may consume, already in
            the orientation the policy expects (e.g. {"base": ..., "wrist": ...}).
    state:  proprioceptive vector (benchmark decides its layout).
    render_frame: the frame to write into the replay video (usually the base cam).
    """
    images: dict[str, np.ndarray]
    state: np.ndarray
    render_frame: np.ndarray
    extra: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# abstract interfaces
# --------------------------------------------------------------------------- #
class VLAPolicy(abc.ABC):
    """A servable VLA the rollout can query for an action chunk."""

    #: how many actions of each returned chunk the rollout consumes before re-infer
    default_replan: int = 5

    @abc.abstractmethod
    def connect(self) -> None: ...

    @abc.abstractmethod
    def infer(self, obs: StepObs, prompt: str) -> np.ndarray:
        """Return an action chunk, shape (T, action_dim) with T >= replan."""

    def close(self) -> None:  # optional
        pass


class BenchmarkAdapter(abc.ABC):
    """Env lifecycle + episodes + obs normalization for one benchmark suite."""

    #: rollout budget (policy steps) and warmup dummy steps — override per suite
    max_steps: int = 300
    num_wait: int = 10

    def __init__(self, suite: str):
        self.suite = suite

    @abc.abstractmethod
    def num_tasks(self) -> int: ...

    @abc.abstractmethod
    def task_language(self, task_id: int) -> str: ...

    @abc.abstractmethod
    def num_episodes(self, task_id: int) -> int: ...

    @abc.abstractmethod
    def make_env(self, task_id: int, seed: int): ...

    @abc.abstractmethod
    def reset_episode(self, env, task_id: int, episode: int):
        """Reset env to episode's initial scene; return the raw obs."""

    @abc.abstractmethod
    def dummy_action(self) -> list: ...

    @abc.abstractmethod
    def normalize_obs(self, raw_obs) -> StepObs: ...

    @abc.abstractmethod
    def step(self, env, action) -> tuple:
        """Apply action; return (raw_obs, done_bool)."""

    def is_success(self, env, raw_obs, done: bool) -> bool:
        """Whole-task success. Default: the env's ``done`` flag."""
        return bool(done)

    def close(self, env) -> None:
        try:
            env.close()
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# registries
# --------------------------------------------------------------------------- #
_BENCHMARKS: dict[str, type[BenchmarkAdapter]] = {}
_POLICIES: dict[str, type[VLAPolicy]] = {}


def register_benchmark(*names: str):
    def deco(cls):
        for n in names:
            _BENCHMARKS[n] = cls
        return cls
    return deco


def register_policy(*names: str):
    def deco(cls):
        for n in names:
            _POLICIES[n] = cls
        return cls
    return deco


def get_benchmark(suite: str) -> BenchmarkAdapter:
    if suite not in _BENCHMARKS:
        raise KeyError(f"unknown benchmark {suite!r}; registered: {sorted(_BENCHMARKS)}")
    return _BENCHMARKS[suite](suite)


def get_policy(name: str, **kwargs) -> VLAPolicy:
    if name not in _POLICIES:
        raise KeyError(f"unknown policy {name!r}; registered: {sorted(_POLICIES)}")
    return _POLICIES[name](**kwargs)


def available_benchmarks() -> list[str]:
    return sorted(_BENCHMARKS)


def available_policies() -> list[str]:
    return sorted(_POLICIES)


# --------------------------------------------------------------------------- #
# default benchmark: LIBERO (all suites; libero_10 is the target for step 1)
# --------------------------------------------------------------------------- #
@register_benchmark("libero_10", "libero_90", "libero_spatial", "libero_object",
                    "libero_goal", "libero_long",
                    # LIBERO-PRO perturbation suites — same adapter, perturbed bddl/init.
                    # swap: objects' initial positions swapped, instruction unchanged.
                    # task: bddl :language/:goal redirected to a different object — the
                    # filename-derived task.language is STALE, so task_language() reads
                    # the bddl :language for *_task (see below).
                    "libero_10_swap", "libero_10_task",
                    "libero_object_swap", "libero_object_task",
                    "libero_goal_swap", "libero_goal_task",
                    "libero_spatial_swap", "libero_spatial_task")
class LiberoAdapter(BenchmarkAdapter):
    """LIBERO suites via the libero benchmark dict. Loads the ``.init`` state file
    (100 states) rather than ``.pruned_init`` (50) so ep 50–70 are addressable."""

    num_wait = 10

    def __init__(self, suite: str):
        super().__init__(suite)
        self._suite_obj = None
        self._init_cache: dict[int, np.ndarray] = {}
        # per-suite step budget (libero_rt.MAX_STEPS)
        self.max_steps = libero_rt.MAX_STEPS.get(suite, 300)

    def _suite(self):
        if self._suite_obj is None:
            self._suite_obj = libero_rt.get_benchmark_dict()[self.suite]()
        return self._suite_obj

    def num_tasks(self) -> int:
        return self._suite().n_tasks

    def task_language(self, task_id: int) -> str:
        task = self._suite().get_task(task_id)
        # *_task perturbations redirect the bddl :language/:goal to a different object
        # (e.g. "moka pot" -> "pan") while the filename — and thus task.language, which
        # is filename-derived via grab_language_from_filename — keeps the original
        # wording. Read the real instruction from the bddl. For base/swap the bddl
        # :language matches task.language, so this branch is skipped (zero blast radius
        # on the existing base/swap flow).
        if self.suite.endswith("_task"):
            return libero_rt.bddl_language(task)
        return str(task.language)

    def _init_states(self, task_id: int) -> np.ndarray:
        if task_id not in self._init_cache:
            import os
            import torch
            from libero import get_libero_path
            task = self._suite().get_task(task_id)
            init_file = task.init_states_file
            if init_file.endswith(".pruned_init"):
                init_file = init_file[: -len(".pruned_init")] + ".init"
            elif not init_file.endswith(".init"):
                init_file = init_file + ".init"
            root = os.path.join(get_libero_path("init_states"), task.problem_folder)
            path = os.path.join(root, init_file)
            # Fall back to the shipped 50-state .pruned_init when no 100-state .init
            # exists yet (e.g. a perturbation suite before generate_init_states runs).
            # ep 0–49 stay usable; ep 50+ raises ValueError in reset_episode until .init
            # is generated — perturb.run pre-checks num_episodes and fails fast.
            if not os.path.isfile(path):
                pruned = os.path.join(root, task.init_states_file)
                if os.path.isfile(pruned):
                    log.warning("%s: no .init, using %s (ep 50+ unavailable — "
                                "run `python -m harnesspai.envs.libero.init_states --suite %s` first)",
                                self.suite, task.init_states_file, self.suite)
                    path = pruned
                else:
                    raise FileNotFoundError(
                        f"missing init file (needed for ep 50+): {path}")
            self._init_cache[task_id] = torch.load(path, weights_only=False)
        return self._init_cache[task_id]

    def num_episodes(self, task_id: int) -> int:
        return len(self._init_states(task_id))

    def make_env(self, task_id: int, seed: int):
        return libero_rt.make_env(self._suite().get_task(task_id), seed)

    def reset_episode(self, env, task_id: int, episode: int):
        states = self._init_states(task_id)
        if episode < 0 or episode >= len(states):
            raise ValueError(f"episode {episode} out of range (.init has "
                             f"{len(states)} states)")
        env.reset()
        return env.set_init_state(states[episode])

    def dummy_action(self) -> list:
        return libero_rt.LIBERO_DUMMY_ACTION

    def normalize_obs(self, raw_obs) -> StepObs:
        base = np.ascontiguousarray(raw_obs["agentview_image"][::-1, ::-1])
        wrist = np.ascontiguousarray(raw_obs["robot0_eye_in_hand_image"][::-1, ::-1])
        state = np.concatenate((
            raw_obs["robot0_eef_pos"],
            libero_rt.quat2axisangle(raw_obs["robot0_eef_quat"]),
            raw_obs["robot0_gripper_qpos"],
        ))
        return StepObs(images={"base": base, "wrist": wrist},
                       state=state, render_frame=base)

    def step(self, env, action) -> tuple:
        act = action.tolist() if hasattr(action, "tolist") else list(action)
        obs, _, done, _ = env.step(act)
        return obs, done


# --------------------------------------------------------------------------- #
# default policy: pi0.5 over the openpi websocket
# --------------------------------------------------------------------------- #
@register_policy("pi05", "openpi")
class Pi05WebsocketPolicy(VLAPolicy):
    """openpi websocket VLA. Expects {base, wrist} images + a proprio state; packs
    the pi0.5 element (224×224 uint8 images, ``observation/*`` fields, ``prompt``)."""

    default_replan = 5

    def __init__(self, host: str | None = None, port: int | None = None, resize: int = 224):
        # None -> the pi05 service in configs/services.yaml
        self.host = host or services.host()
        self.port = port or services.get("pi05").port(0)
        self.resize = resize
        self._client = None

    def connect(self) -> None:
        self._client = libero_rt.PinglessClient(self.host, self.port)
        log.info("connected to policy server ws://%s:%d", self.host, self.port)

    def infer(self, obs: StepObs, prompt: str) -> np.ndarray:
        from openpi_client import image_tools
        base = image_tools.convert_to_uint8(
            image_tools.resize_with_pad(obs.images["base"], self.resize, self.resize))
        wrist = image_tools.convert_to_uint8(
            image_tools.resize_with_pad(obs.images["wrist"], self.resize, self.resize))
        element = {
            "observation/image": base,
            "observation/wrist_image": wrist,
            "observation/state": obs.state,
            "prompt": prompt,
        }
        return self._client.infer(element)["actions"]

    def close(self) -> None:
        pass
