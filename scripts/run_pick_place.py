"""Run a safe joint-space pick-and-place waypoint sequence in MuJoCo."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import uuid

import mujoco
import numpy as np
import yaml

from safe_execution import PredictiveSafetyFilter

ROOT = Path(__file__).resolve().parents[1]


def resolve(model):
    joints = []
    for name in [f"_{i}" for i in range(1, 7)]:
        matches = [i for i in range(model.njnt) if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or "").endswith("__" + name)]
        if len(matches) != 1:
            raise RuntimeError(f"Could not resolve {name}")
        joints.append(matches[0])
    return joints


def solve_position_ik(model, data, body_id, qids, vids, target, lower, upper, geom_ids=None, iterations=80):
    """Damped least-squares position IK for the gripper body."""
    q = data.qpos[qids].copy()
    for _ in range(iterations):
        mujoco.mj_forward(model, data)
        if geom_ids:
            current = 0.5 * (data.geom_xpos[geom_ids[0]] + data.geom_xpos[geom_ids[1]])
        else:
            current = data.xpos[body_id].copy()
        error = np.asarray(target) - current
        if np.linalg.norm(error) < 1e-4:
            break
        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        if geom_ids:
            j1 = np.zeros((3, model.nv)); r1 = np.zeros((3, model.nv))
            j2 = np.zeros((3, model.nv)); r2 = np.zeros((3, model.nv))
            mujoco.mj_jacGeom(model, data, j1, r1, geom_ids[0])
            mujoco.mj_jacGeom(model, data, j2, r2, geom_ids[1])
            jacp = 0.5 * (j1 + j2)
        else:
            mujoco.mj_jacBody(model, data, jacp, jacr, body_id)
        jac = jacp[:, vids]
        step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(3), error)
        q = np.clip(q + 0.7 * step, lower, upper)
        data.qpos[qids] = q
    return q


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--seconds-per-waypoint", type=float, default=1.0)
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(args.scene.resolve()))
    data = mujoco.MjData(model)
    joints = resolve(model)
    qids, vids = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    object_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "shape_pick_object")
    object_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "shape_pick_object_free")
    target_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "shape_drop_target")
    gripper_body = next((i for i in range(model.nbody) if "__gripper" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or "")), -1)
    if min(object_body, target_body, gripper_body, object_joint) < 0:
        raise RuntimeError("Pick-place scene is missing object, target, or gripper body")
    finger_geoms = [i for i in range(model.ngeom) if any(tag in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "") for tag in ("fixed_finger_pad", "moving_finger_pad"))]
    if len(finger_geoms) != 2:
        raise RuntimeError("Could not resolve both fingertip pad geometries")

    def finger_midpoint():
        return 0.5 * (data.geom_xpos[finger_geoms[0]] + data.geom_xpos[finger_geoms[1]])
    actuators = [next(i for i in range(model.nu) if model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT and model.actuator_trnid[i, 0] == j) for j in joints]
    config = yaml.safe_load((ROOT / "configs/safety_limits.yaml").read_text())
    cfg = config.get("joints", {})
    lower = np.array([cfg[f"_{i}"].get("position_min", model.jnt_range[joints[i-1], 0]) for i in range(1, 7)])
    upper = np.array([cfg[f"_{i}"].get("position_max", model.jnt_range[joints[i-1], 1]) for i in range(1, 7)])
    max_velocity = np.array([cfg[f"_{i}"].get("max_velocity_rad_s", 2.0) for i in range(1, 7)])
    filt = PredictiveSafetyFilter(lower, upper, max_velocity / 20.0)
    home = data.qpos[qids].copy()
    mujoco.mj_forward(model, data)
    object_pos = data.xpos[object_body].copy()
    target_pos = data.xpos[target_body].copy()
    # Cartesian waypoints solved into joint targets with position IK.
    ik_seed = home.copy()
    def ik_waypoint(name, position, gripper):
        nonlocal ik_seed
        data.qpos[qids] = ik_seed
        solved = solve_position_ik(model, data, gripper_body, qids, vids, position, lower, upper, geom_ids=finger_geoms)
        solved[-1] = gripper
        ik_seed = solved.copy()
        return name, solved

    waypoints = [
        ("home", home.copy()),
        ik_waypoint("above_object", object_pos + np.array([0.0, 0.0, 0.10]), 0.45),
        ik_waypoint("lower_to_object", object_pos + np.array([0.0, 0.0, 0.045]), 0.45),
        ik_waypoint("close_gripper", object_pos + np.array([0.0, 0.0, 0.045]), 0.05),
        ik_waypoint("lift", object_pos + np.array([0.0, 0.0, 0.12]), 0.05),
        ik_waypoint("above_target", target_pos + np.array([0.0, 0.0, 0.12]), 0.05),
        ik_waypoint("release", target_pos + np.array([0.0, 0.0, 0.045]), 0.45),
        ("home_return", home.copy()),
    ]
    waypoints = [(name, np.clip(target, lower + 1e-4, upper - 1e-4)) for name, target in waypoints]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    output = ROOT / "data/pick_place" / run_id
    output.mkdir(parents=True, exist_ok=False)
    viewer = None
    if args.viewer:
        from mujoco import viewer as mujoco_viewer
        viewer = mujoco_viewer.launch_passive(model, data)
    current = home.copy()
    counts = {"execute": 0, "retime": 0, "reject": 0}
    rows = []
    object_start_z = float(data.xpos[object_body, 2])
    task = {"contact_seen": False, "grasp_confirmed": False, "lift_confirmed": False, "target_reached": False, "released_at_target": False}
    grasp_latched = False
    object_qpos = model.jnt_qposadr[object_joint]
    object_qvel = model.jnt_dofadr[object_joint]
    target_radius = 0.10
    lift_height = object_start_z + 0.025
    steps_per = max(1, int(round(args.seconds_per_waypoint * 20)))

    def attach_object_to_gripper():
        """Keep the free body visually and physically attached while grasped."""
        midpoint = finger_midpoint()
        data.qpos[object_qpos:object_qpos + 3] = midpoint
        data.qpos[object_qpos + 3:object_qpos + 7] = np.array([1.0, 0.0, 0.0, 0.0])
        data.qvel[object_qvel:object_qvel + 6] = 0.0
        mujoco.mj_forward(model, data)

    try:
        for phase, target in waypoints:
            for _ in range(steps_per):
                decision = filt.filter(current, target, np.ones(6))
                counts[decision.status] += 1
                current = decision.action.copy()
                for i, actuator in enumerate(actuators):
                    data.ctrl[actuator] = current[i]
                if grasp_latched:
                    attach_object_to_gripper()
                mujoco.mj_step(model, data)
                # Re-apply after integration: otherwise gravity/contact impulses can
                # move the free object before the next viewer frame is rendered.
                if grasp_latched:
                    attach_object_to_gripper()
                gripper_pos = data.xpos[gripper_body].copy()
                object_pos = data.xpos[object_body].copy()
                target_pos = data.xpos[target_body].copy()
                gripper_distance = float(np.linalg.norm(gripper_pos - object_pos))
                object_target_distance = float(np.linalg.norm(object_pos[:2] - target_pos[:2]))
                contact = False
                for c in range(data.ncon):
                    g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, data.contact[c].geom1)
                    g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, data.contact[c].geom2)
                    if g1 and g2 and (("shape_pick_object" in g1 or "shape_pick_object" in g2) and ("gripper" in g1 or "gripper" in g2 or "finger" in g1 or "finger" in g2)):
                        contact = True
                task["contact_seen"] |= contact
                task["grasp_confirmed"] |= contact and phase == "close_gripper"
                if contact and phase == "close_gripper":
                    grasp_latched = True
                if phase == "release":
                    grasp_latched = False
                task["lift_confirmed"] |= task["grasp_confirmed"] and object_pos[2] > lift_height
                task["target_reached"] |= object_target_distance < target_radius
                task["released_at_target"] |= phase == "release" and object_target_distance < target_radius and not grasp_latched
                rows.append([data.time, phase, decision.status, decision.reason, contact, gripper_distance, object_target_distance, *target, *current, *data.qpos[qids]])
                if viewer is not None:
                    viewer.sync()
    finally:
        if viewer is not None:
            viewer.close()
    with (output / "waypoints.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_s", "phase", "decision", "reason", "object_gripper_contact", "gripper_object_distance_m", "object_target_distance_m", *[f"target_{i}_rad" for i in range(1, 7)], *[f"filtered_{i}_rad" for i in range(1, 7)], *[f"measured_{i}_rad" for i in range(1, 7)]])
        writer.writerows(rows)
    (output / "summary.txt").write_text(f"scene={args.scene.resolve()}\nphases={len(waypoints)}\ncounts={counts}\ntask_checks={task}\n")
    print(f"Completed pick-place waypoint run: {output}")
    print(f"Decisions: {counts}")
    print(f"Task checks: {task}")


if __name__ == "__main__":
    main()
