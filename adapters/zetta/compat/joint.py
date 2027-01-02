"""Adapt Gym joint and geometry facts to Zetta's native recovery planner."""
from types import SimpleNamespace

import numpy as np


# Zetta's extent helpers use these native shape codes and a bounding radius for other shapes.
_GEOM_TYPES = {"sphere": 2, "capsule": 3, "ellipsoid": 4, "cylinder": 5, "box": 6}


def privileged_semantic_joint_plan(scene, *, arm, entity, joint, direction):
    """Plan a contact for one joint using the current scene snapshot."""
    from rollout_runtime.backends.libero_privileged import (
        _joint_identifier,
        collect_privileged_semantic_joint_plan,
    )

    joints = scene["joints"]
    names = [row["name"] for row in joints]
    index, name = _joint_identifier(
        SimpleNamespace(njnt=len(names), joint_id2name=names.__getitem__), entity, joint)
    state = joints[index]
    targets = set(state["geometry_ids"])
    fingers = set(scene["gripper_geometry_ids"][arm])
    geometry = [row for row in scene["geometry"] if row["id"] in targets or row["id"] in fingers]
    geom_names = [row["name"] for row in geometry]
    geom_ids = {name: index for index, name in enumerate(geom_names)}

    # The native planner reads one moving body and the gripper. Joint anchor
    # and axis are already in world coordinates, so the body rotation is identity.
    model = SimpleNamespace(
        njnt=1, joint_id2name=[name].__getitem__,
        jnt_qposadr=[0], jnt_dofadr=[0], jnt_bodyid=[1],
        jnt_range=[state["limits"]], jnt_type=[2 if state["type"] == "slide" else 3],
        jnt_pos=[[0.0, 0.0, 0.0]], jnt_axis=[state["axis_world"]],
        body_parentid=[0, 0],
        geom_bodyid=[1 if row["id"] in targets else 0 for row in geometry],
        geom_id2name=geom_names.__getitem__, geom_name2id=geom_ids.__getitem__,
        geom_type=[_GEOM_TYPES.get(row["shape"], 7) for row in geometry],
        geom_size=[row["size"] for row in geometry],
        geom_rbound=[row["radius"] for row in geometry],
    )
    data = SimpleNamespace(
        qpos=[state["position"]], qvel=[state["velocity"]],
        xpos=[[0.0, 0.0, 0.0], state["anchor_world"]], xmat=[np.eye(3), np.eye(3)],
        geom_xpos=[row["position_world"] for row in geometry],
        geom_xmat=[row["rotation_world"] for row in geometry],
    )
    gripper = SimpleNamespace(contact_geoms=[row["name"] for row in geometry if row["id"] in fingers])
    snapshot = SimpleNamespace(
        sim=SimpleNamespace(model=model, data=data),
        eef_xpos=scene["eef_positions_world"][arm],
        robots=[SimpleNamespace(gripper=gripper)],
    )
    return collect_privileged_semantic_joint_plan(snapshot, entity=entity, joint=name, direction=direction)
