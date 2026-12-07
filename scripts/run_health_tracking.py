"""Compare nominal and locally degraded SO-101 actuator tracking in MuJoCo."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import uuid
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {"nominal": 1.0, "efficiency_60": 0.60, "efficiency_30": 0.30}


def run_variant(scene: Path, force_scale: float, seconds: float, amplitude: float, frequency: float, friction_scale: float = 1.0):
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    names = [f"_{i}" for i in range(1, 7)]
    twin_prefix = next((model.joint(i) for i in range(model.njnt)), None)
    # The exported names end in ___1 ... ___6; preserve model order explicitly.
    joints = []
    for name in names:
        matches = [i for i in range(model.njnt) if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or "").endswith("__" + name)]
        if len(matches) != 1:
            raise RuntimeError(f"Could not uniquely resolve joint {name}")
        joints.append(matches[0])
    qids = model.jnt_qposadr[joints]
    vids = model.jnt_dofadr[joints]
    model.dof_frictionloss[vids] *= friction_scale
    actuators = []
    for j in joints:
        found = [i for i in range(model.nu) if model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT and model.actuator_trnid[i, 0] == j]
        if len(found) != 1:
            raise RuntimeError(f"Could not resolve actuator for joint {j}")
        actuators.append(found[0])
        model.actuator_forcerange[found[0], :] *= force_scale

    rows = []
    steps = int(np.ceil(seconds / model.opt.timestep))
    for _ in range(steps):
        t = float(data.time)
        target = np.zeros(6)
        target[1] = amplitude * np.sin(2 * np.pi * frequency * t)
        for i, actuator in enumerate(actuators):
            data.ctrl[actuator] = target[i]
        mujoco.mj_step(model, data)
        q = data.qpos[qids].copy()
        v = data.qvel[vids].copy()
        effort = data.qfrc_actuator[vids].copy()
        rows.append((data.time, *target, *q, *v, *effort))
    arr = np.asarray(rows)
    target = arr[:, 1:7]
    measured = arr[:, 7:13]
    effort = arr[:, 19:25]
    error = target - measured
    force_limits = np.array([abs(model.actuator_forcerange[a, 1]) for a in actuators])
    metrics = {
        "force_scale": force_scale,
        "samples": int(len(arr)),
        "tracking_rmse_rad": np.sqrt(np.mean(error**2, axis=0)).tolist(),
        "tracking_mae_rad": np.mean(np.abs(error), axis=0).tolist(),
        "max_abs_error_rad": np.max(np.abs(error), axis=0).tolist(),
        "peak_effort_nm": np.max(np.abs(effort), axis=0).tolist(),
        "saturation_fraction": np.mean(np.abs(effort) >= (0.995 * force_limits), axis=0).tolist(),
    }
    return arr, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--amplitude", type=float, default=0.30,
                        help="Shoulder-lift amplitude in radians")
    parser.add_argument("--frequency", type=float, default=0.20,
                        help="Trajectory frequency in Hz")
    args = parser.parse_args()
    if not 0 < args.seconds <= 60 or not 0 < args.amplitude <= 0.8 or not 0 < args.frequency <= 1:
        parser.error("Use seconds 0–60, amplitude 0–0.8 rad, frequency 0–1 Hz")
    scene = args.scene.resolve()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    output = ROOT / "data/health_tracking" / run_id
    output.mkdir(parents=True, exist_ok=False)
    all_metrics = {}
    traces = {}
    for name, scale in VARIANTS.items():
        arr, metrics = run_variant(scene, scale, args.seconds, args.amplitude, args.frequency)
        traces[name] = arr
        all_metrics[name] = metrics
        with (output / f"{name}.csv").open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["time_s", *[f"target_{i}_rad" for i in range(1, 7)], *[f"measured_{i}_rad" for i in range(1, 7)], *[f"velocity_{i}_rad_s" for i in range(1, 7)], *[f"effort_{i}_nm" for i in range(1, 7)]])
            writer.writerows(arr.tolist())
    with (output / "metrics.json").open("x") as stream:
        json.dump({"scene": str(scene), "trajectory": {"joint": "_2", "amplitude_rad": args.amplitude, "frequency_hz": args.frequency}, "variants": all_metrics}, stream, indent=2)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for name, arr in traces.items():
        axes[0].plot(arr[:, 0], np.rad2deg(arr[:, 1]), "--", alpha=0.45)
        axes[0].plot(arr[:, 0], np.rad2deg(arr[:, 7 + 1]), label=f"{name} measured")
        axes[1].plot(arr[:, 0], np.rad2deg(arr[:, 1] - arr[:, 8]), label=name)
    axes[0].set_ylabel("Joint _2 angle (degrees)")
    axes[0].set_title("Local SO-101 actuator health experiment")
    axes[0].legend()
    axes[1].set_ylabel("Tracking error (degrees)")
    axes[1].set_xlabel("Simulation time (s)")
    axes[1].axhline(0, color="black", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)
    print(f"Completed local comparison: {output}")
    for name, metrics in all_metrics.items():
        print(f"{name}: joint _2 RMSE={metrics['tracking_rmse_rad'][1]:.6f} rad, saturation={metrics['saturation_fraction'][1]:.3f}")


if __name__ == "__main__":
    main()
