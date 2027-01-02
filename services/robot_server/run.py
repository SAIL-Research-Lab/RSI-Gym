"""One policy-independent episode and its single control-step admission point."""
from contextlib import ExitStack
import logging
from pathlib import Path
import time

import gymnasium as gym
import numpy as np

from services.tooling import build_tools

from .episode_clock import episode_phase
from .type import Episode, EpisodeResult, StepLimitReached

logger = logging.getLogger(__name__)


class EpisodeEnvironment(gym.Env):
    """All policy actions, including trajectories and chunks, pass through step."""

    def __init__(self, episode):
        self.episode = episode
        self.started = False
        self._gripper_targets = {}

    @property
    def action_space(self):
        return self.episode.wrapper.action_space

    @property
    def observation_space(self):
        return self.episode.wrapper.observation_space

    def reset(self, *, seed=None, options=None):
        if self.started:
            raise RuntimeError("an episode can only be reset once")
        super().reset(seed=seed)
        self.started = True
        observation, info = self.episode.wrapper.reset(seed=seed, options=options)
        self.episode.info = info
        return observation, info

    def observe(self):
        return self.episode.wrapper.observe()

    def action_spec(self):
        return self.episode.wrapper.action_spec()

    def observation_spec(self):
        return self.episode.wrapper.observation_spec()

    def step_joints(self, joint_targets, gripper_targets, *, observation=None):
        """Hold commanded gripper targets even when contact prevents full closure."""
        observation = self.observe() if observation is None else observation
        spec = self.action_spec()
        arms = self.observation_spec().arms
        current_joints = {arm: np.asarray(observation[arms[arm]["joint_positions"]]) for arm in spec.arms}
        grippers = {arm: float(np.asarray(observation[arms[arm]["gripper_position"]]).item())
                    for arm in spec.parameters["controllable_gripper_arms"]}
        targets = {**grippers, **self._gripper_targets, **gripper_targets}
        action = self.episode.wrapper.encode_joints(
            {**current_joints, **joint_targets}, targets,
            current_joints=current_joints)
        transition = self.step(action)
        self._gripper_targets = targets
        return transition

    def step(self, action):
        episode, state = self.episode, self.episode.state
        if state.step_count >= episode.spec.max_steps:
            raise StepLimitReached(f"episode reached max_steps={episode.spec.max_steps}")
        if state.terminated or state.truncated:
            raise ValueError("the episode has ended; reset before executing more actions")
        with episode.recording.measure("adapter_step"):
            observation, reward, terminated, truncated, info = episode.wrapper.step(action)
            observed_at = time.monotonic()
        # Direct native actions can supersede the previous joint commands.
        self._gripper_targets.clear()
        state.step_count += 1
        state.terminated, state.truncated = bool(terminated), bool(truncated)
        step_limit = state.step_count >= episode.spec.max_steps and not state.terminated
        track_success = state.success_at is None and (state.deadline is not None or state.terminated)
        success = (step_limit or track_success) and episode.wrapper.check_success()
        if success and track_success:
            state.success_at = observed_at
        if step_limit and not success:
            state.limit_reached, state.truncated = "step_limit", True
        transition = observation, reward, state.terminated, state.truncated, info
        episode.recording.on_step(episode, action, transition)
        return transition


def run_episode(spec, wrapper, execute_policy, *, recording, executor=None):
    """Initialize the scene, bind tools and gather benchmark feedback after policy execution.

    Recording closes its resources before the environment is released, then saves
    results. A cleanly finished environment stays open for the wrapper's next episode.
    An episode error is returned after successful cleanup. Interrupts and
    unconfirmed cleanup propagate to the worker.
    """
    episode = Episode(spec, wrapper, recording)
    state = episode.state
    result = EpisodeResult(Path(recording.root))
    execution, failure = None, None

    def record_error(exc):
        nonlocal failure
        if failure is None or (isinstance(failure, Exception) and not isinstance(exc, Exception)):
            failure = exc
        if result.error is None:
            result.error = {"type": type(exc).__name__, "message": str(exc)}
        result.execution_ok = False

    def read_feedback():
        result.feedback = wrapper.feedback(spec.task, environment=episode.env)
        feedback = result.feedback["environment"]
        feedback.update(terminated=episode.state.terminated, truncated=episode.state.truncated)
        if episode.state.deadline is not None and episode.state.success_at is not None:
            feedback["task_success"] = True
        result.task_success = feedback["task_success"]
        result.protocol_success = feedback.get("protocol_success")
        result.protocol_evidence = feedback.get("protocol_evidence")

    try:
        with ExitStack() as stack:
            with episode_phase("reset", episode):
                recording.prepare(episode)
                result.feedback = wrapper.feedback(spec.task)
                with recording.measure("setup"):
                    wrapper.prepare_environment(spec.task, spec)
                    episode.env = EpisodeEnvironment(episode)
                with recording.measure("reset"):
                    options = {"init_mode": spec.init_mode}
                    try:
                        observation, info = episode.env.reset(seed=spec.seed, options=options)
                    except Exception:
                        logger.warning("Initial reset failed for seed %s. Recreating the environment and retrying once.",
                                       spec.seed, exc_info=True)
                        wrapper.release_environment(reusable=False)
                        wrapper.prepare_environment(spec.task, spec)
                        episode.env = EpisodeEnvironment(episode)
                        observation, info = episode.env.reset(seed=spec.seed, options=options)
                recording.on_reset(episode, observation, info)
                args = (episode,)
                if executor is not None:
                    tools = stack.enter_context(build_tools(executor, benchmark=wrapper.benchmark, episode=episode))
                    args += (tools,)
                if spec.max_episode_time_s != -1 and wrapper.check_success():
                    state.success_at = time.monotonic()
            with episode_phase("policy", episode) as started:
                if spec.max_episode_time_s != -1:
                    state.deadline = started + spec.max_episode_time_s
                try:
                    execution = execute_policy(*args)
                finally:
                    ended = time.monotonic()
                    state.online_time_s = max(0.0, (state.success_at or ended) - started)
        result.execution_ok = execution.ok
        result.error = execution.error
    except StepLimitReached as exc:
        result.termination_reason = "step_limit"
        result.error = {"type": type(exc).__name__, "message": str(exc)}
    except BaseException as exc:
        result.termination_reason = "user_interrupt" if isinstance(exc, KeyboardInterrupt) else "harness_error"
        record_error(exc)
    finally:
        if episode.env is not None:
            try:
                read_feedback()
            except BaseException as exc:
                result.task_success = None
                result.cleanup_errors.append(f"benchmark feedback: {type(exc).__name__}: {exc}")
                logger.exception("Benchmark feedback failed")
                record_error(exc)
        if execution is not None and failure is None:
            if result.task_success:
                result.termination_reason = "task_succeeded"
            elif state.limit_reached:
                result.termination_reason = state.limit_reached
            elif state.terminated:
                result.termination_reason = "environment_terminated"
            elif state.truncated:
                result.termination_reason = "environment_truncated"
            else:
                result.termination_reason = "policy_completed" if execution.ok else "policy_error"
        cleanup_errors_before = len(result.cleanup_errors)
        try:
            recording_close_error = recording.close_resources(result)
        except BaseException as exc:
            recording_close_error = exc
            result.cleanup_errors.append(f"recording close: {type(exc).__name__}: {exc}")
            logger.exception("Recording resource cleanup failed")
        if recording_close_error is not None:
            record_error(recording_close_error)
        try:
            # Harness failures and interrupts may leave native state inconsistent; never reuse it.
            wrapper.release_environment(reusable=failure is None and not result.cleanup_errors
                and result.termination_reason not in {"harness_error", "user_interrupt"})
        except BaseException as exc:
            result.cleanup_errors.append(f"environment close: {type(exc).__name__}: {exc}")
            logger.exception("Environment cleanup failed")
            record_error(exc)
        recorded = len(result.cleanup_errors)
        try:
            recording.finish(result, execution, episode)
        except BaseException as exc:
            result.cleanup_errors.append(f"recording finalization: {type(exc).__name__}: {exc}")
            logger.exception("Recording finalization failed")
            record_error(exc)
        if len(result.cleanup_errors) > recorded:
            # The environment was kept before finalization failed; do not reuse it.
            try:
                wrapper.close()
            except BaseException as exc:
                result.cleanup_errors.append(f"environment close: {type(exc).__name__}: {exc}")
                logger.exception("Environment cleanup failed")
                record_error(exc)
    cleanup_failed = recording_close_error is not None or len(result.cleanup_errors) > cleanup_errors_before
    if cleanup_failed and failure is None:
        raise RuntimeError(result.cleanup_errors[-1])
    if failure is not None and (cleanup_failed or not isinstance(failure, Exception)):
        raise failure.with_traceback(failure.__traceback__)
    return result
