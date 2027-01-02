"""Execute and record ESI rollouts on an AsP control connection."""
from pathlib import Path

import numpy as np

from clients.robot import CartesianDelta, JointTarget, encode_arrays
from services.common.artifacts import write_json


class RolloutSession:
    """Record a rollout using the connected environment's arm and sensor layout."""

    def __init__(self, control, output, seed, *, record_observations, episode_id=None):
        self.control = control
        self.output = Path(output)
        self.seed = seed
        self.record_observations = record_observations
        self.episode_id = episode_id
        self.description = control.call("env.describe")
        self._started = False

    def reset(self):
        """Save the environment description and initial observation."""
        if self._started:
            raise RuntimeError("a rollout session records one episode")
        self.output.mkdir(parents=True)
        observation, info = self.control.call("env.reset")
        self._started = True
        if self.record_observations:
            (self.output / "steps").mkdir()
            (self.output / "observations").mkdir()
            record = {
                "description": self.description, "seed": self.seed, "step_count": observation["step_count"],
                "observation": self._save_observation(observation), "info": info,
            }
            if self.episode_id is not None:
                record.update(episode_id=self.episode_id, instruction=self.description["task"]["instruction"])
            write_json(self.output / "reset.json", encode_arrays(record))
        return observation, info

    def step(self, *commands: JointTarget | CartesianDelta, policy_action=None):
        """Execute all commands in one step and archive the resulting observation."""
        if not self._started:
            raise RuntimeError("reset the rollout before stepping")
        transition = self.control.step(*commands)
        if not self.record_observations:
            return transition
        observation, reward, terminated, truncated, info = transition
        step_count = observation["step_count"]
        record = {
            "step_count": step_count,
            "commands": [{"type": command.type, **vars(command)} for command in commands],
            "observation": self._save_observation(observation),
            "reward": reward, "terminated": terminated, "truncated": truncated, "info": info,
        }
        if policy_action is not None:
            record["policy_action"] = policy_action
        write_json(self.output / "steps" / f"{step_count:06d}.json", encode_arrays(record))
        return transition

    def collect(self, command_batches):
        """Run public command batches up to the end of the rollout."""
        observation, info = self.reset()
        batches = iter(command_batches)
        while not (observation["task_success"] or observation["terminated"] or observation["truncated"]):
            commands = next(batches, None)
            if commands is None:
                break
            observation, _, _, _, info = self.step(*commands)
        return {
            "steps_executed": observation["step_count"],
            "task_success": observation["task_success"],
            "terminated": observation["terminated"],
            "truncated": observation["truncated"],
            "task_score": info.get("task_score"),
        }

    def _save_observation(self, observation):
        arrays = {}
        for group in ("arms", "cameras"):
            for name, fields in observation[group].items():
                for field, value in fields.items():
                    arrays[f"{group}/{name}/{field}"] = value
        path = self.output / "observations" / f"{observation['step_count']:06d}.npz"
        np.savez_compressed(path, **arrays)
        return path.relative_to(self.output).as_posix()
