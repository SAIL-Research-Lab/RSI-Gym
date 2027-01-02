"""Scene facts from a single LIBERO-Pro simulation state."""
from collections import defaultdict

import numpy as np


def _contacts(sim, geom_names, robot_geoms, gripper_geoms):
    import mujoco

    model, data = sim.model, sim.data
    contact_force = getattr(mujoco, "mj_contactForce", None)
    contacts = []
    for index in range(data.ncon):
        contact = data.contact[index]
        first, second = int(contact.geom1), int(contact.geom2)
        body_a, body_b = (int(model.geom_bodyid[geom]) for geom in (first, second))
        first_robot, second_robot = first in robot_geoms, second in robot_geoms
        wrench = None
        if contact_force is not None:
            wrench = np.zeros(6)
            contact_force(model._model, data._data, index, wrench)
        contacts.append({
            "contact_index": index,
            "geom1_id": first, "geom2_id": second,
            "geom1": geom_names[first], "geom2": geom_names[second],
            "body_a": model.body_id2name(body_a) or f"body:{body_a}",
            "body_b": model.body_id2name(body_b) or f"body:{body_b}",
            "geom1_robot": first_robot, "geom2_robot": second_robot,
            "involves_robot": first_robot or second_robot,
            "involves_gripper": first in gripper_geoms or second in gripper_geoms,
            "robot_self_contact": first_robot and second_robot,
            "distance_m": float(contact.dist),
            "position_world": contact.pos.tolist(),
            "normal_world": contact.frame[:3].tolist(),
            "wrench_contact_frame": wrench.tolist() if wrench is not None else None,
            "normal_force_n": abs(float(wrench[0])) if wrench is not None else None,
        })
    return contacts


def add_scene_facts(scene, objects):
    """Compute physical quantities once per requested scene, before RPC serialization."""
    known = [p["satisfied"] for p in scene["goal_predicates"] if p["satisfied"] is not None]
    scene["goal_progress"] = {"evaluable_count": len(known), "satisfied_count": sum(known),
                              "fraction": sum(known) / len(known) if known else None}
    for joint in scene["joints"]:
        lower, upper = joint["limits"]
        position = joint["position"]
        joint["unit"] = "m" if joint["type"] == "slide" else "rad"
        joint["distance_to_lower"] = abs(position - lower)
        joint["distance_to_upper"] = abs(position - upper)
        if abs(upper - lower) > 1e-12:
            joint["fraction_from_lower_limit"] = (position - lower) / (upper - lower)

    contacts = scene["contacts"]
    forces = [c["normal_force_n"] for c in contacts if c["normal_force_n"] is not None]
    scene["contact_summary"] = {"robot_count": sum(c["involves_robot"] for c in contacts),
                                "gripper_count": sum(c["involves_gripper"] for c in contacts),
                                "max_normal_force_n": max(forces, default=None)}
    positions = {row["name"]: np.asarray(row["position"]) for row in (*objects, *scene["sites"])}
    for name, position in positions.items():
        entity = scene["entities"].setdefault(name, {})
        geometry = set(entity.get("geometry_ids", ()))
        touching = [c for c in contacts if c["geom1_id"] in geometry or c["geom2_id"] in geometry]
        entity["robot_contact"] = any(c["involves_robot"] for c in touching)
        entity["gripper_contact"] = any(c["involves_gripper"] for c in touching)
        entity["distance_to_eef_m"] = {
            arm: float(np.linalg.norm(position - eef)) for arm, eef in scene["eef_positions_world"].items()
        }

    # Measure each goal pair. The caller decides which predicate to focus on.
    scene["goal_relations"] = []
    for index, predicate in enumerate(scene["goal_predicates"]):
        names = [name for name in predicate["arguments"] if name in positions]
        if len(names) < 2:
            continue
        subject, target = names[:2]
        origin = positions[subject]
        scene["goal_relations"].append({
            "predicate_index": index, "subject": subject, "target": target,
            "offset_m": (positions[target] - origin).tolist(),
        })
        entity = scene["entities"][subject]
        if "distances_m" not in entity:
            entity["distances_m"] = {
                peer: float(np.linalg.norm(point - origin)) for peer, point in positions.items()
            }


def scene_state(env, objects):
    """Read goal results, contact points and articulated geometry without stepping."""
    import mujoco
    from transforms3d.quaternions import mat2quat

    sim = env.sim
    model, data = sim.model, sim.data
    robot = env.robots[0]
    root = model.body_name2id(robot.robot_model.root_body)
    geom_names = [model.geom_id2name(i) or f"geom_{i}" for i in range(model.ngeom)]
    geoms_by_body = defaultdict(set)
    for geom, body in enumerate(model.geom_bodyid):
        while body:
            geoms_by_body[body].add(geom)
            body = model.body_parentid[body]

    gripper_names = set(robot.gripper.contact_geoms)
    gripper_geoms = {i for i, name in enumerate(geom_names) if name in gripper_names}
    robot_geoms = geoms_by_body[root] | gripper_geoms
    contacts = _contacts(sim, geom_names, robot_geoms, gripper_geoms)
    entities = {}
    for name, body in env.obj_body_id.items():
        geom_ids = sorted(geoms_by_body[body])
        entities[name] = {
            "geometry_ids": geom_ids,
            "grasped": bool(geom_ids and env._check_grasp(robot.gripper, [geom_names[i] for i in geom_ids])),
            "movable": name in env.objects_dict,
        }
    sites = []
    for name in env.object_sites_dict:
        site = model.site_name2id(name)
        sites.append({
            "name": name, "frame": "world",
            "position": data.site_xpos[site].tolist(),
            "quaternion_wxyz": mat2quat(data.site_xmat[site].reshape(3, 3)).tolist(),
        })

    goal_predicates = []
    for predicate in env.parsed_problem["goal_state"]:
        satisfied = env._eval_predicate(predicate)
        goal_predicates.append({
            "name": predicate[0], "arguments": list(predicate[1:]),
            "satisfied": None if satisfied is None else bool(satisfied),
        })

    joints = []
    geometry_ids = set(gripper_geoms)
    for index, joint_type in enumerate(model.jnt_type):
        if joint_type not in (2, 3):
            continue
        body = model.jnt_bodyid[index]
        geom_ids = [
            i for i in sorted(geoms_by_body[body] - robot_geoms)
            if model.geom_contype[i] or model.geom_conaffinity[i]
        ]
        geometry_ids.update(geom_ids)
        joints.append({
            "name": model.joint_id2name(index) or f"joint_{index}",
            "type": "slide" if joint_type == 2 else "hinge",
            "position": float(data.qpos[model.jnt_qposadr[index]]),
            "velocity": float(data.qvel[model.jnt_dofadr[index]]),
            "limits": model.jnt_range[index].tolist(),
            "anchor_world": data.xanchor[index].tolist(),
            "axis_world": data.xaxis[index].tolist(),
            "geometry_ids": geom_ids,
        })
    scene = {
        "goal_predicates": goal_predicates, "entities": entities, "sites": sites,
        "contact_source": "mujoco",
        "contacts": contacts, "robot_geometry_count": len(robot_geoms),
        "joints": joints, "gripper_geometry_ids": {"primary": sorted(gripper_geoms)},
        "geometry": [
            {"id": i, "name": geom_names[i],
             "shape": mujoco.mjtGeom(int(model.geom_type[i])).name.removeprefix("mjGEOM_").lower(),
             "size": model.geom_size[i].tolist(), "radius": float(model.geom_rbound[i]),
             "position_world": data.geom_xpos[i].tolist(),
             "rotation_world": data.geom_xmat[i].tolist()}
            for i in sorted(geometry_ids)
        ],
        "eef_positions_world": {"primary": env._eef_xpos.tolist()},
    }
    add_scene_facts(scene, objects)
    return scene
