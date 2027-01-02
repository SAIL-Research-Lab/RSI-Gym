"""Connect native RPent clients to platform-owned episodes."""
from urllib.parse import quote

from adapters.asp.env import EnvRPC, dual_arm_observation
from clients.http import RequestError


class RoboDojoRPC(EnvRPC):
    """Adapt the existing AsP episode transport to RPent's native client."""

    arms = {"left": "primary", "right": "secondary"}

    def __init__(self, request):
        super().__init__(request)
        self.instruction = None
        self.step_limit = None
        self.robot = None
        self.score = None

    def call(self, method, args=(), kwargs=None, *, timeout_s=None):
        operation = method.removeprefix("env.")
        options = kwargs or {}
        if operation == "reset":
            obs, info = self.reset()
            self.instruction = self.control.call("env.get_task_language")
            self.step_limit = self.control.call("env.get_env_meta")["max_episode_steps"]
            self.robot = self.control.call("env.describe")["observation"]["robot"]
            self.score = info.get("task_score")
            return self.observation(obs)
        if operation == "close":
            # The Gym attempt owns the job and closes it after native finalization.
            return None
        if operation == "get_obs":
            return self.observe()
        if operation in {"get_status", "is_success"}:
            control = self.control
            try:
                status = self.status(control.call("env.raw_obs"))
            except RequestError as exc:
                detail = exc.detail
                if (exc.status != 409 or not isinstance(detail, dict)
                        or detail.get("status") != "failed" or detail.get("error_type") != "EpisodeTimeout"):
                    raise
                if operation == "is_success":
                    return False
                status = self.timeout_status(control.job["job_id"])
                if status is None:
                    raise
            return status["success"] if operation == "is_success" else status
        if operation == "get_motion_state":
            return self.motion_state(self.control.call("env.raw_obs"))
        if operation == "plan_arm_path":
            arm, target = args if args else (options["arm"], options["target_pose"])
            return self.control.call("env.plan_arm_path", self.arms[arm], target)
        if operation == "get_score":
            return self.score
        if operation == "step":
            return self.step_native(*args, **options)
        if operation == "step_joint_update":
            return self.step_joint_update(*args, **options)
        return super().call(method, args, options, timeout_s=timeout_s)

    def status(self, value):
        return {"step": value["step_count"], "step_limit": self.step_limit, "success": value["task_success"],
                "episode_time_remaining_s": value["episode_time_remaining_s"]}

    def timeout_status(self, job_id):
        files_url = f"/v1/jobs/{job_id}/files"
        for entry in self.client.request(files_url)["files"]:
            path = entry["path"]
            if path.rsplit("/", 1)[-1] != "outcome.json":
                continue
            outcome = self.client.request(f"{files_url}/{quote(path, safe='/')}")
            if outcome["termination_reason"] in {"time_limit", "reset_timeout"}:
                return {"step": outcome["steps_executed"], "step_limit": outcome["max_episode_steps"],
                        "success": False, "episode_time_remaining_s": 0,
                        "termination_reason": outcome["termination_reason"]}
        return None

    def observe(self):
        return self.observation(self.control.call("env.raw_obs"))

    def observation(self, raw):
        return dual_arm_observation(raw, self.arms, self.instruction)

    def motion_state(self, observation):
        import numpy as np

        state = {}
        for side, arm in self.arms.items():
            measured = observation["arms"][arm]
            pose = np.array(measured["native_end_effector_pose"], dtype=float, copy=True)
            pose[:3] += self.robot["native_world_origin"]
            model = self.robot["arm_models"][arm]
            low, high = model["gripper_scale"]
            position = float(measured["gripper_joint_positions"][0])
            opening = (position - low) / (high - low)
            state[f"{side}_eef_pose"] = pose.tolist()
            state[f"{side}_gripper"] = opening if model["gripper_sign"] == 1 else 1 - opening
        return state

    def step_native(self, flat_action, *, expected_step, capture=False):
        before_raw = self.control.call("env.raw_obs")
        step_before = before_raw["step_count"]
        if type(expected_step) is not int or expected_step != step_before:
            from robots.robodojo.env_client import ExecutionSyncError

            raise ExecutionSyncError(f"expected step {expected_step}, received {step_before}")

        before = self.observation(before_raw) if capture else None
        raw, reward, terminated, truncated, details = self.control.call("env.step", flat_action)
        self.score = details.get("task_score")
        status = self.status(raw)
        observation = self.observation(raw)
        info = {"status": status, "step_before": step_before, "step_after": status["step"],
                "executed_actions": status["step"] - step_before,
                "terminated": terminated, "truncated": truncated}
        result = observation, reward, terminated, info
        if capture:
            action = details["native_action"]
            action_type = "ee" if any(key.endswith("_ee_pose") for key in action) else "joint"
            return {"result": result, "before_observation": before, "action": action, "action_type": action_type}
        return result

    def step_joint_update(self, arm, arm_qpos=None, gripper=None, *, expected_step, capture=False):
        if arm not in ("left", "right") or (arm_qpos is None and gripper is None):
            raise ValueError("pick one arm and supply a joint or gripper target")
        action = {}
        if arm_qpos is not None:
            action[f"{arm}_arm_joint_state"] = arm_qpos
        if gripper is not None:
            action[f"{arm}_ee_joint_state"] = [gripper]
        response = self.step_native(action, expected_step=expected_step, capture=capture)
        result = response["result"] if capture else response
        observation, _, _, info = result
        feedback = {**info, "episode_status": info["status"], "observation": observation}
        return {**response, "result": feedback, "step_result": result} if capture else feedback
