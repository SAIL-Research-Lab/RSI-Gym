"""Shared control ownership and sensor conversion for native AsP clients."""
from adapters.asp.run import TrainingRobotJob
from clients.robot import CartesianDelta, JointTarget, RobotClient
from clients.tasks import task_identity


def control_arguments(task):
    """Use the same environment options for exploration and candidate evaluation."""
    return {**task_identity(task), "camera_width": 256, "camera_height": 256}


class EnvRPC:
    def __init__(self, request, *, arguments=None):
        job = request.get("robot_job")
        self.client = RobotClient(request["connections"]["env"])
        self.training_job = None
        if job is None:
            if arguments is None:
                arguments = control_arguments(request["task"])
            self.training_job = TrainingRobotJob(self.client, {
                **arguments, "seed": request["seed"], "no_videos": not request["video"]})
        else:
            self._control = self.client.bind_control(job)

    @property
    def control(self):
        return self.training_job.control if self.training_job is not None else self._control

    def reset(self):
        if self.training_job is not None:
            return self.training_job.reset()
        return self.control.call("env.reset")

    def call(self, method, args=(), kwargs=None, *, timeout_s=None):
        return self.control.call(method, *args, **(kwargs or {}))

    def step(self, *commands: JointTarget | CartesianDelta):
        """Execute one step through the bound AsP connection."""
        return self.control.step(*commands)

    def close(self):
        if self.training_job is not None:
            self.training_job.close()


def dual_arm_observation(raw, arms, instruction):
    fields = {"ee_pose": "native_end_effector_pose", "ee_joint_state": "native_gripper_command",
              "arm_joint_state": "joint_positions"}
    return {"instruction": instruction, "state": {
        f"{side}_{name}": raw["arms"][arm][field]
        for side, arm in arms.items() for name, field in fields.items()
    }, "vision": {
        name: {"color": camera["rgb"], "depth": camera["depth"], "shape": camera["rgb"].shape,
               "intrinsic_matrix": camera["intrinsics"], "extrinsic_matrix": camera["world_from_camera"]}
        for name, camera in raw["cameras"].items()
    }}
