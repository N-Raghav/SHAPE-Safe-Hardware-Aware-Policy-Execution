"""Run policy -> safety filter -> local MuJoCo -> health telemetry end to end."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import uuid

import mujoco
import numpy as np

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
    parser.add_argument("--capability", type=float, default=1.0, help="local actuator capability multiplier")
    args = parser.parse_args()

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

    # Limits are deliberately conservative for the first demo.
    lower = model.jnt_range[joints, 0].copy()
    upper = model.jnt_range[joints, 1].copy()
    max_step = np.full(6, 0.04)  # rad per physics step
    filt = PredictiveSafetyFilter(lower, upper, max_step, capability=np.full(6, args.capability))
    health_estimator = HealthEstimator(6)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    output = ROOT / "data/safe_execution" / run_id
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    steps = int(np.ceil(args.seconds / model.opt.timestep))
    counts = {"execute": 0, "retime": 0, "reject": 0}

    for _ in range(steps):
        t = float(data.time)
        proposed = np.zeros(6)
        proposed[1] = args.amplitude * np.sin(2 * np.pi * args.frequency * t)
        measured = data.qpos[qids].copy()
        health = health_estimator.update(proposed, measured)
        decision = filt.filter(measured, proposed, health)
        counts[decision.status] += 1
        for i, actuator in enumerate(actuators):
            data.ctrl[actuator] = decision.action[i]
        mujoco.mj_step(model, data)
        q = data.qpos[qids].copy()
        v = data.qvel[vids].copy()
        effort = data.qfrc_actuator[vids].copy()
        rows.append([data.time, decision.status, decision.reason, health, *proposed, *decision.action, *q, *v, *effort])

    header = ["time_s", "decision", "reason", "health", *[f"policy_{i}_rad" for i in range(1, 7)], *[f"filtered_{i}_rad" for i in range(1, 7)], *[f"measured_{i}_rad" for i in range(1, 7)], *[f"velocity_{i}_rad_s" for i in range(1, 7)], *[f"effort_{i}_nm" for i in range(1, 7)]]
    with (output / "telemetry.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    (output / "summary.txt").write_text(f"scene={args.scene.resolve()}\nsteps={steps}\ncapability={args.capability}\ndecisions={counts}\n")
    print(f"Completed safe local execution: {output}")
    print(f"Decisions: {counts}")
    print(f"Final health score: {health:.3f}")


if __name__ == "__main__":
    main()
