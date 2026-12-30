"""Experiment 4: calibrate SHAPE limits and residual thresholds from clean runs.

1. Clean bypass episodes (no SHAPE): record healthy residuals and joint speeds.
   Residual threshold = max(1.25 x p99.9, observed max) per joint and channel.
2. Rate sweep (static gate, clean): measure success, duration, clamp rate,
   saturation and tracking error for candidate per-joint rate limits.
3. Pick the slowest candidate that keeps clean success and duration within 10%
   of bypass, and write configs/safety_limits_calibrated.yaml (the original
   safety_limits.yaml is left untouched).

  python scripts/calibrate_shape.py --episodes 20
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shape_benchmark import DEFAULT_CONFIG, DEFAULT_MODEL, ROOT, load_config, run_episode  # noqa: E402
from shape_layer import CHANNELS  # noqa: E402
from so101_task import Robot, build_model  # noqa: E402

GRIPPER_RATE = 7.0  # expert ramps the gripper at ~5.3 rad/s; 1.0 broke every grasp


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", type=Path, default=ROOT / "configs/safety_limits_calibrated.yaml")
    args = p.parse_args()
    model, cfg = str(DEFAULT_MODEL), str(DEFAULT_CONFIG)
    robot = Robot(build_model(DEFAULT_MODEL))
    lower, upper, _, _, _, _ = load_config(DEFAULT_CONFIG, robot)

    base_rate = [2, 2, 2, 2, 2, GRIPPER_RATE]
    with ProcessPoolExecutor(args.workers) as pool:
        clean = list(pool.map(run_episode, [(model, cfg, "clean", "bypass", e, True, {"rate": base_rate}) for e in range(args.episodes)]))
    cat = lambda k: np.concatenate([r["_rec"][k] for r in clean])
    thresholds = {c: np.maximum(1.25 * np.percentile(cat(f"res_{c}"), 99.9, axis=0), cat(f"res_{c}").max(0)) for c in CHANNELS}
    qvel = cat("qvel")
    v99 = np.percentile(qvel, 99, axis=0)
    bypass_success = float(np.mean([r["success"] for r in clean]))
    bypass_duration = float(np.mean([r["duration_s"] for r in clean]))

    candidates = {f"uniform_{v:g}": [v] * 5 + [GRIPPER_RATE] for v in (1.5, 2.0, 3.0, 4.0)}
    candidates["measured_p99_qvel"] = list(np.round(v99[:5], 2)) + [GRIPPER_RATE]
    sweep = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for name, rate in candidates.items():
            rows = list(pool.map(run_episode, [(model, cfg, "clean", "static", e, False, {"rate": rate}) for e in range(args.episodes)]))
            sweep[name] = {
                "rate_rad_s": [float(x) for x in rate],
                "success_rate": float(np.mean([r["success"] for r in rows])),
                "mean_duration_s": float(np.mean([r["duration_s"] for r in rows])),
                "false_clamp_pct": float(np.mean([r["intervention_pct"] for r in rows])),
                "per_joint_clamp_pct": np.mean([r["joint_clamp_pct"] for r in rows], axis=0).round(2).tolist(),
                "j2_max_tracking_error_rad": float(np.mean([r["max_tracking_error_rad"][1] for r in rows])),
            }
            print(f"{name:20s} {sweep[name]}")
    bypass_stats = {
        "success_rate": bypass_success, "mean_duration_s": bypass_duration,
        "j2_max_tracking_error_rad": float(np.mean([r["max_tracking_error_rad"][1] for r in clean])),
    }
    ok = {k: v for k, v in sweep.items() if v["success_rate"] >= bypass_success and v["mean_duration_s"] <= 1.1 * bypass_duration}
    chosen = min(ok, key=lambda k: max(sweep[k]["rate_rad_s"][:5])) if ok else max(sweep, key=lambda k: sweep[k]["success_rate"])
    rate = sweep[chosen]["rate_rad_s"]
    print(f"bypass {bypass_stats}\nchosen: {chosen}")

    out = {"joints": {}, "health": {"window_s": 0.1, "persistence": 3, "c_min": 0.25, "recover_per_s": 0.5,
                                    "severe_track_rad": 0.15, "severe_hold_s": 0.5,
                                    "leash_rad": 0.1, "stall_vel": 0.05, "stall_hold_s": 1.0, "stall_hold_contact_s": 3.0,
                                    "torque_in_contact": True},
           "effort": {"enabled": True, "gravity_margin": 1.3},
           "fallback": {"mode": "hold", "rest_pose": [None, -1.28, 1.13, 1.66, None], "rate_rad_s": 0.5}}
    for i in range(6):
        out["joints"][f"_{i + 1}"] = {
            "position_min": round(float(lower[i]), 5), "position_max": round(float(upper[i]), 5),
            "max_velocity_rad_s": round(float(rate[i]), 3),
            "effort_noise_sigma": 0.001,
            "effort_residual_threshold": round(float(thresholds["effort"][i]), 6),
            "velocity_residual_threshold": round(float(thresholds["velocity"][i]), 6),
            "acceleration_residual_threshold": round(float(thresholds["acceleration"][i]), 6),
            "passive_force_residual_threshold": round(float(thresholds["passive"][i]), 6),
            "torque_residual_threshold": round(float(thresholds["torque"][i]), 6),
        }
    header = ("# SHAPE limits calibrated by scripts/calibrate_shape.py on the Policy Lab SO101.xml\n"
              "# with injected sensor noise. Simulation calibration only: thresholds MUST be\n"
              "# re-fit on the physical arm, where model mismatch, not sensor noise, dominates.\n"
              "# Position limits are the intersection of safety_limits.yaml and the model ctrlrange.\n")
    args.out.write_text(header + yaml.safe_dump(out, sort_keys=False))
    report = {"episodes": args.episodes, "bypass": bypass_stats, "clean_qvel_p99": v99.round(3).tolist(),
              "thresholds": {k: v.round(6).tolist() for k, v in thresholds.items()}, "sweep": sweep, "chosen": chosen}
    rep = ROOT / "results/calibration.json"
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps(report, indent=2))
    print(f"Wrote {args.out} and {rep}")


if __name__ == "__main__":
    main()
