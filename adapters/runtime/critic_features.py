"""Select a goal relation and format shared Zetta and ReWeave critic fields."""
import re


def _feature_token(name):
    return re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_") or "unnamed"


def critic_fields(info, task_success, arm="primary"):
    scene = info["scene_state"]
    contacts = scene["contact_summary"]
    predicates = scene["goal_predicates"]
    progress = scene["goal_progress"]
    entities = {row["name"]: row for row in (*info["scene_objects"], *scene["sites"])}
    state = {
        "privileged.available": True,
        "privileged.task.semantic_available": bool(predicates and entities),
        "privileged.task.success": task_success,
        "privileged.task.goal.predicate_count": len(predicates),
        "privileged.task.goal.evaluable_count": progress["evaluable_count"],
        "privileged.task.goal.satisfied_count": progress["satisfied_count"],
        "privileged.task.goal.progress_available": progress["fraction"] is not None,
        "privileged.contact.robot.count": contacts["robot_count"],
        "privileged.contact.gripper.count": contacts["gripper_count"],
        "privileged.contact.force_available": contacts["max_normal_force_n"] is not None,
        "privileged.contact.max_normal_force_n": contacts["max_normal_force_n"] or 0.0,
        "privileged.joint.count": len(scene["joints"]),
    }
    if progress["fraction"] is not None:
        state["privileged.task.goal.progress"] = progress["fraction"]
    for index, row in enumerate(predicates):
        prefix = f"privileged.task.goal.predicate.{index}"
        state[f"{prefix}.name"] = row["name"]
        if row["satisfied"] is not None:
            state[f"{prefix}.satisfied"] = row["satisfied"]
    for joint in scene["joints"]:
        name, position = joint["name"], joint["position"]
        lower, upper = joint["limits"]
        prefix = f"privileged.joint.{_feature_token(name)}"
        state.update({f"{prefix}.{key}": value for key, value in {
            "name": name, "position": position, "range.lower": lower, "range.upper": upper,
            "distance_to_lower": joint["distance_to_lower"], "distance_to_upper": joint["distance_to_upper"],
        }.items()})
        if "fraction_from_lower_limit" in joint:
            state[f"{prefix}.normalized"] = joint["fraction_from_lower_limit"]

    def write_entity(prefix, name):
        row = entities[name]
        entity = scene["entities"][name]
        for axis, value in zip("xyz", row["position"], strict=True):
            state[f"{prefix}.position.{axis}"] = float(value)
        if "body" in row:
            for axis, value in zip("wxyz", row["quaternion_wxyz"], strict=True):
                state[f"{prefix}.orientation.{axis}"] = float(value)
        state.update({f"{prefix}.{key}": value for key, value in {
            "name": name, "distance_to_eef_m": entity["distance_to_eef_m"][arm],
            "robot_contact": entity["robot_contact"],
            "gripper_contact": entity["gripper_contact"],
            "grasped": entity.get("grasped", False),
        }.items()})

    for name in entities:
        write_entity(f"privileged.entity.{_feature_token(name)}", name)

    relations = scene["goal_relations"]
    if not relations:
        return state

    relation = next((r for r in relations if predicates[r["predicate_index"]]["satisfied"] is False), relations[0])
    row = predicates[relation["predicate_index"]]
    name, target = relation["subject"], relation["target"]
    distances = scene["entities"][name]["distances_m"]
    prefix = "privileged.task.manipulated_object"
    write_entity(prefix, name)
    write_entity("privileged.task.target", target)
    state["privileged.task.primary_relation"] = row["name"]
    state["privileged.task.target_identity_confidence"] = 1.0
    state[f"{prefix}.distance_to_target_m"] = distances[target]
    for axis, value in zip("xyz", relation["offset_m"], strict=True):
        state[f"{prefix}.target_offset.{axis}"] = float(value)
    if row["satisfied"] is not None:
        state["privileged.task.primary_relation_satisfied"] = row["satisfied"]
        if row["name"].casefold() in {"in", "inside", "on", "ontop", "on_top"}:
            state[f"{prefix}.in_target"] = row["satisfied"]

    peers = sorted((distance, peer) for peer, distance in distances.items()
                   if peer != name and (peer == target or scene["entities"][peer].get("movable")))
    if peers:
        distance, nearest = peers[0]
        state.update({
            "privileged.task.nearest_entity.name": nearest,
            "privileged.task.nearest_entity.distance_m": distance,
            "privileged.task.target.is_nearest_entity": nearest == target,
            "privileged.task.target.distance_rank": 1 + next(
                index for index, (_, peer) in enumerate(peers) if peer == target),
        })
    return state
