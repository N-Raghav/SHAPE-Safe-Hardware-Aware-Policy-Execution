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

from safe_execution import CompositeResidualDetector, TorqueResidualHealthEstimator, PredictiveSafetyFilter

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
    parser.add_argument("--joint", type=int, default=2, choices=range(1, 7), help="joint receiving the test trajectory")
    parser.add_argument("--multi-joint", action="store_true", help="run a coordinated six-joint trajectory")
    parser.add_argument("--multi-scale", type=float, default=1.0, help="scale coordinated multi-joint amplitudes")
    parser.add_argument("--policy-rate-hz", type=float, default=20.0, help="policy and SHAPE decision rate")
    parser.add_argument("--capability", type=float, default=1.0, help="fault-injection multiplier applied to estimated capability")
    parser.add_argument("--actuator-force-scale", type=float, default=1.0, help="scale MuJoCo actuator force limits to inject plant degradation")
    parser.add_argument("--friction-scale", type=float, default=1.0, help="scale MuJoCo joint friction loss")
    parser.add_argument("--damping-scale", type=float, default=1.0, help="scale MuJoCo joint damping")
    parser.add_argument("--effort-noise-sigma", type=float, default=0.001, help="assumed effort-measurement noise sigma (N m)")
    parser.add_argument("--effort-sensor-noise-sigma", type=float, default=0.0, help="simulated measurement noise added to active actuator effort")
    parser.add_argument("--velocity-residual-noise-sigma", type=float, default=0.0)
    parser.add_argument("--acceleration-residual-noise-sigma", type=float, default=0.0)
    parser.add_argument("--passive-residual-noise-sigma", type=float, default=0.0)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/safety_limits.yaml")
    parser.add_argument("--viewer", action="store_true", help="open the interactive MuJoCo GUI")
    parser.add_argument("--mirror", action="store_true", help="publish filtered local state to the Cyberwave twin")
    parser.add_argument("--bypass-filter", action="store_true", help="simulation-only: execute raw policy targets for measurement")
    args = parser.parse_args()
    if not 0 < args.actuator_force_scale <= 1.0:
        parser.error("--actuator-force-scale must be in (0, 1]")
    if args.friction_scale <= 0 or args.damping_scale <= 0:
        parser.error("friction and damping scales must be positive")
    if not 1 <= args.policy_rate_hz <= 100:
        parser.error("--policy-rate-hz must be between 1 and 100 Hz")
    if args.effort_sensor_noise_sigma < 0:
        parser.error("--effort-sensor-noise-sigma cannot be negative")

    cyberwave_client = None
    mirror_transport = None
    mirror_queue = queue.Queue(maxsize=1)
    mirror_stop = threading.Event()
    mirror_stats = {"published": 0, "error": None}
    mirror_worker = None

    model = mujoco.MjModel.from_xml_path(str(args.scene.resolve()))
    data = mujoco.MjData(model)
    reference_model = mujoco.MjModel.from_xml_path(str(args.scene.resolve()))
    reference_data = mujoco.MjData(reference_model)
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
    model.dof_frictionloss[vids] *= args.friction_scale
    model.dof_damping[vids] *= args.damping_scale
    reference_joints = resolve_joints(reference_model)
    reference_qids = reference_model.jnt_qposadr[reference_joints]
    reference_vids = reference_model.jnt_dofadr[reference_joints]
    reference_actuators = actuators
    config = yaml.safe_load(args.config.read_text()) if args.config.exists() else {}
    configured = config.get("joints", {})
    noise_sigma = np.array([configured.get(f"_{i}", {}).get("effort_noise_sigma", args.effort_noise_sigma) for i in range(1, 7)], dtype=float)
    residual_threshold = np.maximum(3.0 * noise_sigma, 1e-6)
    velocity_threshold = np.array([configured.get(f"_{i}", {}).get("velocity_residual_threshold", 0.02) for i in range(1, 7)], dtype=float)
    acceleration_threshold = np.array([configured.get(f"_{i}", {}).get("acceleration_residual_threshold", 1.0) for i in range(1, 7)], dtype=float)
    passive_threshold = np.array([configured.get(f"_{i}", {}).get("passive_force_residual_threshold", 0.05) for i in range(1, 7)], dtype=float)
    lower = np.array([configured.get(f"_{i}", {}).get("position_min", model.jnt_range[joints[i-1], 0]) for i in range(1, 7)], dtype=float)
    upper = np.array([configured.get(f"_{i}", {}).get("position_max", model.jnt_range[joints[i-1], 1]) for i in range(1, 7)], dtype=float)
    max_velocity = np.array([configured.get(f"_{i}", {}).get("max_velocity_rad_s", 2.0) for i in range(1, 7)], dtype=float)
    # SHAPE evaluates policy actions at policy_rate_hz. The allowed action
    # change therefore uses the policy interval, not the MuJoCo physics step.
    max_step = max_velocity / args.policy_rate_hz
    filt = PredictiveSafetyFilter(lower, upper, max_step, capability=np.ones(6))
    torque_health = TorqueResidualHealthEstimator(6, residual_threshold)
    composite_detector = CompositeResidualDetector(residual_threshold, velocity_threshold, acceleration_threshold, passive_threshold)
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
    policy_decisions = 0
    latest_residual = np.zeros(6)
    latest_signed_residual = np.zeros(6)
    latest_residual_ratio = np.zeros(6)
    latest_velocity_residual = np.zeros(6)
    latest_acceleration_residual = np.zeros(6)
    latest_passive_residual = np.zeros(6)
    latest_clamp = False
    latest_health_alarm = np.zeros(6, dtype=bool)
    latest_residual_ratios = {"effort": np.zeros(6), "velocity": np.zeros(6), "acceleration": np.zeros(6), "passive": np.zeros(6)}
    rng = np.random.default_rng(0)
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
        next_policy_time = 0.0
        policy_dt = 1.0 / args.policy_rate_hz
        proposed = home.copy()
        capability_by_joint = np.ones(6) * args.capability
        health = 1.0
        decision = type("Decision", (), {"status": "execute", "reason": "initial", "action": home.copy()})()
        for _ in range(steps):
            if viewer is not None and not viewer.is_running():
                print("Viewer closed; stopping execution loop.")
                break
            measured = data.qpos[qids].copy()
            t = float(data.time)
            if t + 1e-9 >= next_policy_time:
                # The policy and SHAPE run at policy_rate_hz; MuJoCo runs faster
                # and holds the approved target between policy decisions.
                proposed = home.copy()
                if args.multi_joint:
                    amplitudes = np.array([0.20, 0.25, 0.22, 0.18, 0.20, 0.10])
                    frequencies = np.array([0.20, 0.25, 0.30, 0.20, 0.35, 0.15])
                    proposed += args.multi_scale * amplitudes * np.sin(2 * np.pi * frequencies * t)
                else:
                    proposed[args.joint - 1] += args.amplitude * np.sin(2 * np.pi * args.frequency * t)
                # Use the previous interval's effort residual to estimate
                # current actuator capability. Position tracking remains logged,
                # but no longer drives the runtime health value.
                health_by_joint = torque_health.update(latest_residual)
                capability_by_joint = np.clip(health_by_joint * args.capability, 0.0, 1.0)
                if args.bypass_filter:
                    decision = type("Decision", (), {"status": "execute", "reason": "filter bypassed for measurement", "action": proposed.copy()})()
                else:
                    decision = filt.filter(last_command, proposed, capability_by_joint)
                health = float(np.mean(health_by_joint))
                # Evaluate expected effort using the healthy model at the same
                # observed state and approved control. This is diagnostic only;
                # it does not yet modify the safety limits.
                reference_data.qpos[:] = data.qpos
                reference_data.qvel[:] = data.qvel
                reference_data.act[:] = data.act
                for i, actuator in enumerate(actuators):
                    reference_data.ctrl[actuator] = decision.action[i]
                    data.ctrl[actuator] = decision.action[i]
                mujoco.mj_forward(reference_model, reference_data)
                mujoco.mj_forward(model, data)
                tau_expected = reference_data.actuator_force[reference_actuators].copy()
                tau_measured = data.actuator_force[actuators].copy()
                if args.effort_sensor_noise_sigma:
                    tau_measured += rng.normal(0.0, args.effort_sensor_noise_sigma, size=6)
                latest_signed_residual = tau_measured - tau_expected
                latest_residual = np.abs(latest_signed_residual)
                latest_residual_ratio = latest_residual / residual_threshold
                latest_clamp = decision.status != "execute"
                counts[decision.status] += 1
                policy_decisions += 1
                last_command = decision.action.copy()
                next_policy_time += policy_dt
            for i, actuator in enumerate(actuators):
                data.ctrl[actuator] = decision.action[i]
            # Sample effort residual at every physics step. The policy decision
            # remains 20 Hz, but short saturation/friction events must not be
            # missed between policy ticks.
            reference_data.qpos[:] = data.qpos
            reference_data.qvel[:] = data.qvel
            reference_data.act[:] = data.act
            for i, actuator in enumerate(reference_actuators):
                reference_data.ctrl[actuator] = decision.action[i]
            mujoco.mj_forward(reference_model, reference_data)
            mujoco.mj_forward(model, data)
            tau_expected = reference_data.actuator_force[reference_actuators].copy()
            tau_measured = data.actuator_force[actuators].copy()
            if args.effort_sensor_noise_sigma:
                tau_measured += rng.normal(0.0, args.effort_sensor_noise_sigma, size=6)
            latest_signed_residual = tau_measured - tau_expected
            latest_residual = np.abs(latest_signed_residual)
            latest_residual_ratio = latest_residual / residual_threshold
            health_by_joint = torque_health.update(latest_residual)
            capability_by_joint = np.clip(health_by_joint * args.capability, 0.0, 1.0)
            mujoco.mj_step(model, data)
            mujoco.mj_step(reference_model, reference_data)
            q = data.qpos[qids].copy()
            v = data.qvel[vids].copy()
            qacc = data.qacc[vids].copy()
            ref_v = reference_data.qvel[reference_vids].copy()
            ref_acc = reference_data.qacc[reference_vids].copy()
            latest_velocity_residual = v - ref_v
            latest_acceleration_residual = qacc - ref_acc
            latest_passive_residual = data.qfrc_passive[vids].copy() - reference_data.qfrc_passive[reference_vids].copy()
            if args.velocity_residual_noise_sigma:
                latest_velocity_residual += rng.normal(0.0, args.velocity_residual_noise_sigma, size=6)
            if args.acceleration_residual_noise_sigma:
                latest_acceleration_residual += rng.normal(0.0, args.acceleration_residual_noise_sigma, size=6)
            if args.passive_residual_noise_sigma:
                latest_passive_residual += rng.normal(0.0, args.passive_residual_noise_sigma, size=6)
            latest_residual_ratios, latest_health_alarm = composite_detector.update(latest_residual, latest_velocity_residual, latest_acceleration_residual, latest_passive_residual)
            effort = data.qfrc_actuator[vids].copy()
            actuator_force = data.actuator_force[actuators].copy()
            rows.append([data.time, decision.status, decision.reason, health, latest_clamp, *latest_health_alarm, *capability_by_joint, *latest_signed_residual, *latest_residual, *latest_residual_ratio, *latest_residual_ratios["velocity"], *latest_residual_ratios["acceleration"], *latest_residual_ratios["passive"], *latest_velocity_residual, *latest_acceleration_residual, *latest_passive_residual, *proposed, *decision.action, *q, *v, *qacc, *effort, *actuator_force])
            if mirror_transport is not None and data.time >= next_mirror_time:
                next_mirror_time += 0.05
                payload = {
                    "positions": dict(zip([f"_{i}" for i in range(1, 7)], q.tolist())),
                    "velocities": dict(zip([f"_{i}" for i in range(1, 7)], v.tolist())),
                    "efforts": dict(zip([f"_{i}" for i in range(1, 7)], effort.tolist())),
                    "timestamp": time.time(), "source_type": "sim", "source_subtype": "shape_safe_execution",
                    "session_id": run_id, "shape": {"decision": decision.status, "reason": decision.reason,
                    "health_mean": health, "capability": capability_by_joint.tolist(), "policy_target": proposed.tolist(),
                    "filtered_target": decision.action.tolist(), "effort_residual_signed": latest_signed_residual.tolist(), "effort_residual": latest_residual.tolist(),
                    "effort_residual_ratio": latest_residual_ratio.tolist(), "velocity_residual": latest_velocity_residual.tolist(),
                    "health_alarm": latest_health_alarm.tolist(),
                    "acceleration_residual": latest_acceleration_residual.tolist(), "passive_force_residual": latest_passive_residual.tolist(),
                    "safety_clamp_active": latest_clamp}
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

    header = ["time_s", "decision", "reason", "health_mean", "safety_clamp_active", *[f"health_alarm_{i}" for i in range(1, 7)], *[f"capability_{i}" for i in range(1, 7)], *[f"effort_residual_signed_{i}_nm" for i in range(1, 7)], *[f"effort_residual_{i}_nm" for i in range(1, 7)], *[f"effort_residual_ratio_{i}" for i in range(1, 7)], *[f"velocity_residual_ratio_{i}" for i in range(1, 7)], *[f"acceleration_residual_ratio_{i}" for i in range(1, 7)], *[f"passive_force_residual_ratio_{i}" for i in range(1, 7)], *[f"velocity_residual_{i}_rad_s" for i in range(1, 7)], *[f"acceleration_residual_{i}_rad_s2" for i in range(1, 7)], *[f"passive_force_residual_{i}_nm" for i in range(1, 7)], *[f"policy_{i}_rad" for i in range(1, 7)], *[f"filtered_{i}_rad" for i in range(1, 7)], *[f"measured_{i}_rad" for i in range(1, 7)], *[f"velocity_{i}_rad_s" for i in range(1, 7)], *[f"acceleration_{i}_rad_s2" for i in range(1, 7)], *[f"effort_{i}_nm" for i in range(1, 7)], *[f"actuator_force_{i}_nm" for i in range(1, 7)]]
    with (output / "telemetry.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    (output / "summary.txt").write_text(f"scene={args.scene.resolve()}\nphysics_steps={steps}\npolicy_rate_hz={args.policy_rate_hz}\npolicy_decisions={policy_decisions}\ncapability_multiplier={args.capability}\nactuator_force_scale={args.actuator_force_scale}\neffort_residual_threshold_nm={residual_threshold}\ndecisions={counts}\nmirror={mirror_stats}\n")
    print(f"Completed safe local execution: {output}")
    print(f"Decisions: {counts}")
    print(f"Policy decisions: {policy_decisions} at {args.policy_rate_hz:g} Hz")
    print(f"Final health score: {health:.3f}")
    if args.mirror:
        print(f"Cyberwave mirror publishes accepted locally: {mirror_stats['published']}")


if __name__ == "__main__":
    main()
