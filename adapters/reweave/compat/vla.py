"""Connect the method's Pi0.5 client to its configured inference service."""
from contextlib import closing, contextmanager

import numpy as np

# ReWeave puts both grippers last. RoboDojo Pi0.5 groups each arm with its gripper.
TO_POLICY = [*range(6), 12, *range(6, 12), 13]
TO_REWEAVE = np.argsort(TO_POLICY)


def libero_observation(cameras, pose, fingers, instruction):
    # RLinf uses the original XYZW sign for its axis-angle state.
    w = np.clip(pose[6], -1., 1.)
    den = np.sqrt(1 - w*w)
    rot = pose[3:6] * (2 * np.arccos(w) / den) if den else np.zeros(3)
    return {"main_images": np.ascontiguousarray(cameras["agentview"]["rgb"][:, ::-1]),
            "wrist_images": np.ascontiguousarray(cameras["robot0_eye_in_hand"]["rgb"][:, ::-1]),
            "states": np.concatenate((pose[:3], rot, fingers)).astype(np.float32),
            "task_descriptions": instruction}


class PredictionRPC:
    """The native decoder accepts exactly these fields, even if Gym adds more."""
    def __init__(self, rpc, robot):
        self.rpc = rpc
        self.robot = robot

    def call(self, method, args=(), **kwargs):
        if method != "vla.predict":
            return self.rpc.call(method, args=args, **kwargs)
        if self.robot == "robodojo":
            obs, options = args
            args = ({**obs, "states": obs["states"][:, TO_POLICY]}, options)
        result = self.rpc.call(method, args=args, **kwargs)
        prediction = {key: result[key] for key in (
            "actions", "forward_id", "prediction_horizon_steps", "execution_horizon_steps", "inference_elapsed_s")}
        if self.robot == "robodojo":
            prediction["actions"] = prediction["actions"][..., TO_REWEAVE]
        return prediction


@contextmanager
def open_policy(request, robot):
    from reweave.robots.components.pi05_vla_client import Pi05VLAClient
    from reweave.utils.rpc.client_utils import make_rpc_client, wait_for_ready

    with closing(make_rpc_client(request["connections"]["vla"])) as rpc:
        wait_for_ready(rpc, timeout_s=30)
        yield Pi05VLAClient(PredictionRPC(rpc, robot), embodiment=robot)
