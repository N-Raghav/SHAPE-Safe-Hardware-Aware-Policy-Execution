"""Run policy -> safety filter -> local MuJoCo -> health telemetry end to end."""
from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import threading
from datetime import datetime, timezone
from pathlib import Path
import uuid
import time

import mujoco
import numpy as np
import yaml

from safe_execution import HealthEstimator, PredictiveSafetyFilter

ROOT = Path(__file__).resolve().parents[1]


def resolve_joints(model):
    joints = []
    for name in [f"_{i}" for i in range(1, 7)]:
        matches = [i for i in range(model.njnt) if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or "").endswith("__" + name)]
        if len(matches) != 1:
            raise RuntimeError(f"Could not uniquely resolve joint {name}")
        joints.append(matches[0])
    return joints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--amplitude", type=float, default=0.7)
    parser.add_argument("--frequency", type=float, default=0.5)
    parser.add_argument("--capability", type=float, default=1.0, help="fault-injection multiplier applied to estimated capability")
    parser.add_argument("--actuator-force-scale", type=float, default=1.0, help="scale MuJoCo actuator force limits to inject plant degradation")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/safety_limits.yaml")
    parser.add_argument("--viewer", action="store_true", help="open the interactive MuJoCo GUI")
    parser.add_argument("--mirror", action="store_true", help="publish filtered local state to the Cyberwave twin")
    args = parser.parse_args()
    if not 0 < args.actuator_force_scale <= 1.0:
        parser.error("--actuator-force-scale must be in (0, 1]")

    cyberwave_client = None
    mirror_transport = None
    mirror_queue = queue.Queue(maxsize=1)
    mirror_stop = threading.Event()
    mirror_stats = {"published": 0, "error": None}
    mirror_worker = None

    model = mujoco.MjModel.from_xml_path(str(args.scene.resolve()))
    data = mujoco.MjData(model)
    joints = resolve_joints(model)
    qids = model.jnt_qposadr[joints]
    vids = model.jnt_dofadr[joints]
    actuators = []
    for joint in joints:
        found = [i for i in range(model.nu) if model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT and model.actuator_trnid[i, 0] == joint]
        if len(found) != 1:
            raise RuntimeError(f"Could not resolve actuator for joint {joint}")
        actuators.append(found[0])
    if args.actuator_force_scale < 1.0:
        for actuator in actuators:
            model.actuator_forcerange[actuator, :] *= args.actuator_force_scale

    config = yaml.safe_load(args.config.read_text()) if args.config.exists() else {}
    configured = config.get("joints", {})
    lower = np.array([configured.get(f"_{i}", {}).get("position_min", model.jnt_range[joints[i-1], 0]) for i in range(1, 7)], dtype=float)
    upper = np.array([configured.get(f"_{i}", {}).get("position_max", model.jnt_range[joints[i-1], 1]) for i in range(1, 7)], dtype=float)
    max_velocity = np.array([configured.get(f"_{i}", {}).get("max_velocity_rad_s", 2.0) for i in range(1, 7)], dtype=float)
    max_step = max_velocity * float(model.opt.timestep)
    filt = PredictiveSafetyFilter(lower, upper, max_step, capability=np.ones(6))
    health_estimator = HealthEstimator(6)
    home = data.qpos[qids].copy()
    last_command = home.copy()

    if args.mirror:
        if not os.getenv("CYBERWAVE_API_KEY"):
            raise RuntimeError("--mirror requires CYBERWAVE_API_KEY in the authenticated terminal")
        resources_path = ROOT / ".local/resources.json"
        if not resources_path.exists():
            raise RuntimeError("--mirror requires .local/resources.json")
        resources = json.loads(resources_path.read_text())
        from cyberwave import Cyberwave
        cyberwave_client = Cyberwave(mode="playground", workspace_id=resources["workspace_id"], environment_id=resources["environment_id"])
        try:
            if cyberwave_client.environments.simulations.list(resources["environment_id"]):
                raise RuntimeError("A cloud simulation is active; refusing competing state producers")
            mirror_transport = cyberwave_client.mqtt
            mirror_transport.connect()
            if not mirror_transport.connected:
                raise RuntimeError("MQTT did not connect")
            topic = f"{mirror_transport.topic_prefix}cyberwave/joint/{resources['twin_id']}/update"
            run_id_for_mirror = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]

            def mirror_loop():
                while not mirror_stop.is_set():
                    try:
                        payload = mirror_queue.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    try:
                        if not mirror_transport.publish(topic, payload):
                            raise RuntimeError("MQTT publish refused")
                        mirror_stats["published"] += 1
                    except Exception as exc:
                        mirror_stats["error"] = type(exc).__name__
                        return

            mirror_worker = threading.Thread(target=mirror_loop, daemon=True)
            mirror_worker.start()
            print(f"Cyberwave mirror connected for twin {resources['twin_id']}")
        except Exception:
            cyberwave_client.disconnect()
            raise

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    output = ROOT / "data/safe_execution" / run_id
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    steps = int(np.ceil(args.seconds / model.opt.timestep))
    counts = {"execute": 0, "retime": 0, "reject": 0}
    viewer = None
    if args.viewer:
        try:
            from mujoco import viewer as mujoco_viewer
            viewer = mujoco_viewer.launch_passive(model, data)
            print("MuJoCo viewer opened. Close the viewer or wait for the run to finish.")
        except Exception as exc:
            raise RuntimeError("Could not open MuJoCo viewer; try without --viewer") from exc

    wall_start = time.monotonic()
    try:
        next_mirror_time = 0.0
        for _ in range(steps):
            if viewer is not None and not viewer.is_running():
                print("Viewer closed; stopping execution loop.")
                break
            t = float(data.time)
            # Keep the policy trajectory around the model's verified initial pose;
            # otherwise the first sample looks like a hardware fault when the
            # exported scene is not at the all-zero configuration.
            proposed = home.copy()
            proposed[1] += args.amplitude * np.sin(2 * np.pi * args.frequency * t)
            measured = data.qpos[qids].copy()
            health_by_joint = health_estimator.update(proposed, measured)
            capability_by_joint = np.clip(health_by_joint * args.capability, 0.0, 1.0)
            # Rate-limit against the last approved command, not measured qpos.
            # This avoids repeatedly retiming a smooth trajectory merely because
            # a position actuator has normal closed-loop tracking lag.
            decision = filt.filter(last_command, proposed, capability_by_joint)
            health = float(np.mean(health_by_joint))
            counts[decision.status] += 1
            last_command = decision.action.copy()
            for i, actuator in enumerate(actuators):
                data.ctrl[actuator] = decision.action[i]
            mujoco.mj_step(model, data)
            q = data.qpos[qids].copy()
            v = data.qvel[vids].copy()
            effort = data.qfrc_actuator[vids].copy()
            rows.append([data.time, decision.status, decision.reason, health, *capability_by_joint, *proposed, *decision.action, *q, *v, *effort])
            if mirror_transport is not None and data.time >= next_mirror_time:
                next_mirror_time += 0.05
                payload = {
                    "positions": dict(zip([f"_{i}" for i in range(1, 7)], q.tolist())),
                    "velocities": dict(zip([f"_{i}" for i in range(1, 7)], v.tolist())),
                    "efforts": dict(zip([f"_{i}" for i in range(1, 7)], effort.tolist())),
                    "timestamp": time.time(), "source_type": "sim", "source_subtype": "shape_safe_execution",
                    "session_id": run_id, "shape": {"decision": decision.status, "reason": decision.reason,
                    "health_mean": health, "capability": capability_by_joint.tolist(), "policy_target": proposed.tolist(),
                    "filtered_target": decision.action.tolist()}
                }
                if mirror_queue.full():
                    try: mirror_queue.get_nowait()
                    except queue.Empty: pass
                mirror_queue.put_nowait(payload)
            if viewer is not None:
                viewer.sync()
            if viewer is not None or mirror_transport is not None:
                time.sleep(max(0.0, wall_start + data.time - time.monotonic()))
    finally:
        mirror_stop.set()
        if mirror_worker is not None:
            mirror_worker.join(timeout=3)
        if cyberwave_client is not None:
            cyberwave_client.disconnect()
        if viewer is not None:
            viewer.close()

    header = ["time_s", "decision", "reason", "health_mean", *[f"capability_{i}" for i in range(1, 7)], *[f"policy_{i}_rad" for i in range(1, 7)], *[f"filtered_{i}_rad" for i in range(1, 7)], *[f"measured_{i}_rad" for i in range(1, 7)], *[f"velocity_{i}_rad_s" for i in range(1, 7)], *[f"effort_{i}_nm" for i in range(1, 7)]]
    with (output / "telemetry.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    (output / "summary.txt").write_text(f"scene={args.scene.resolve()}\nsteps={steps}\ncapability_multiplier={args.capability}\nactuator_force_scale={args.actuator_force_scale}\ndecisions={counts}\nmirror={mirror_stats}\n")
    print(f"Completed safe local execution: {output}")
    print(f"Decisions: {counts}")
    print(f"Final health score: {health:.3f}")
    if args.mirror:
        print(f"Cyberwave mirror publishes accepted locally: {mirror_stats['published']}")


if __name__ == "__main__":
    main()
