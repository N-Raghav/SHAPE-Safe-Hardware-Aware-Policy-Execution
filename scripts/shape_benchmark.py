"""Repeated clean/degraded SO-101 pick-and-place benchmark for SHAPE.

Each episode runs the Policy Lab scripted expert on the Policy Lab task model,
with a healthy reference copy of the arm stepped from the measured state to
produce effort/velocity/acceleration/passive residuals.

Modes
  bypass    raw expert targets go straight to the plant (no SHAPE)
  static    position + fixed per-joint rate gate (today's browser gate, at policy rate)
  adaptive  static gate whose per-joint rate is scaled by residual-driven capability,
            plus latched fallback on persistent severe residuals

Usage
  python scripts/shape_benchmark.py --episodes 20                     # full matrix
  python scripts/shape_benchmark.py --episodes 20 --calibrate         # Exp 4 only
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import mujoco
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from so101_task import (HOME, JOINTS, DLSIK, Faults, Robot, ScriptedExpert, build_model, sample_cube_xy)  # noqa: E402
from shape_layer import CHANNELS, HealthMonitor, ShapeGate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "external/so101-policy-lab/public/models/so101/SO101.xml"
DEFAULT_CONFIG = ROOT / "configs/safety_limits.yaml"
TICK_STEPS = 7          # 7 x 5 ms = 35 ms policy tick (browser expert sleeps 33 ms)

CONDITIONS = {
    "clean": Faults(),
    "force_loss": Faults(force_scale=0.4),
    "friction_damping": Faults(friction_scale=4.0, damping_scale=3.0),
    "combined": Faults(force_scale=0.4, friction_scale=4.0, damping_scale=3.0),
    "force_loss_midrun": Faults(force_scale=0.4, onset_s=3.0),
    "severe_force_loss": Faults(force_scale=0.2),
}
# Measurement noise injected into residual channels (same values as run_residual_benchmark.py).
NOISE = {"effort": 0.001, "velocity": 0.002, "acceleration": 0.2, "passive": 0.01}


def load_config(path: Path, robot: Robot):
    cfg = yaml.safe_load(path.read_text())
    j = cfg["joints"]
    key = lambda i: f"_{i + 1}"
    lower = np.maximum([j[key(i)]["position_min"] for i in range(6)], robot.ctrl_lo)
    upper = np.minimum([j[key(i)]["position_max"] for i in range(6)], robot.ctrl_hi)
    rate = np.array([j[key(i)]["max_velocity_rad_s"] for i in range(6)], float)
    th = {
        "effort": np.array([j[key(i)].get("effort_residual_threshold", 3 * j[key(i)]["effort_noise_sigma"]) for i in range(6)]),
        "velocity": np.array([j[key(i)]["velocity_residual_threshold"] for i in range(6)]),
        "acceleration": np.array([j[key(i)]["acceleration_residual_threshold"] for i in range(6)]),
        "passive": np.array([j[key(i)]["passive_force_residual_threshold"] for i in range(6)]),
        "torque": np.array([j[key(i)].get("torque_residual_threshold", 0.01) for i in range(6)]),
    }
    return lower, upper, rate, th, cfg.get("health", {})


def run_episode(job):
    model_xml, config, condition, mode, ep, record, overrides = job
    faults = CONDITIONS[condition]
    m, mr = build_model(Path(model_xml)), build_model(Path(model_xml))
    d, dr = mujoco.MjData(m), mujoco.MjData(mr)
    r, rr = Robot(m), Robot(mr)
    lower, upper, rate, th, health_cfg = load_config(Path(config), r)
    if overrides.get("rate") is not None:
        rate = np.asarray(overrides["rate"], float)
    dt_phys = m.opt.timestep
    gate = ShapeGate(lower, upper, rate, TICK_STEPS * dt_phys)
    monitor = HealthMonitor(th, m.actuator_forcerange[r.act, 1].copy(), dt_phys, **health_cfg)
    rng = np.random.default_rng(1000 + ep)

    mujoco.mj_resetData(m, d)
    d.qpos[r.qid] = HOME
    d.ctrl[r.act] = HOME
    r.place_cube(d, *sample_cube_xy(ep))
    mujoco.mj_forward(m, d)
    for _ in range(100):
        mujoco.mj_step(m, d)
    nominal = r.nominal()
    ex = ScriptedExpert(r, DLSIK(m, r), d, TICK_STEPS * dt_phys)
    gen = ex.episode()

    fj = faults.joint
    counts = {"execute": 0, "retime": 0, "reject": 0, "fallback": 0}
    joint_clamps = np.zeros(6, int)
    ticks = 0
    prev_cmd, prev_raw = HOME.copy(), HOME.copy()
    sat_steps = steps = lag_steps = 0
    max_track = np.zeros(6)
    peak_v = np.zeros(6)
    min_cap = np.ones(6)
    first_detect = None
    mvec = np.zeros(m.nv)
    false_alarm_steps = 0
    rec = {"raw_rate": [], "cmd_rate": [], "qvel": [], **{f"res_{c}": [] for c in CHANNELS}} if record else None
    fault_on = False
    fallback_time = None
    t_start = d.time
    for _ in gen:
        if not fault_on and faults.active and d.time - t_start >= faults.onset_s:
            r.apply_faults(faults, nominal)
            fault_on = True
        raw = ex.command()
        if mode == "bypass":
            cmd, status, clamped = raw, "execute", np.zeros(6, bool)
        else:
            cap = monitor.capability if mode == "adaptive" else np.ones(6)
            adaptive = mode == "adaptive"
            dec = gate.filter(prev_cmd, raw, cap, fallback=adaptive and monitor.fallback,
                              measured=d.qpos[r.qid].copy() if adaptive else None,
                              leash_mask=monitor.alarm | (monitor.capability < 1.0) if adaptive else None)
            cmd, status, clamped = dec.action, dec.status, dec.clamped
        counts[status] += 1
        joint_clamps += clamped
        ticks += 1
        if record:
            rec["raw_rate"].append(np.abs(raw - prev_raw) / gate.dt)
            rec["cmd_rate"].append(np.abs(cmd - prev_cmd) / gate.dt)
        prev_cmd, prev_raw = cmd.copy(), raw.copy()
        d.ctrl[r.act] = cmd
        for _ in range(TICK_STEPS):
            # Healthy reference: same state, same command, one step ahead.
            dr.qpos[:], dr.qvel[:], dr.act[:] = d.qpos, d.qvel, d.act
            dr.ctrl[rr.act] = cmd
            mujoco.mj_step(mr, dr)
            mujoco.mj_step(m, d)
            res = {
                "effort": d.actuator_force[r.act] - dr.actuator_force[rr.act],
                "velocity": d.qvel[r.vid] - dr.qvel[rr.vid],
                "acceleration": d.qacc[r.vid] - dr.qacc[rr.vid],
                "passive": d.qfrc_passive[r.vid] - dr.qfrc_passive[rr.vid],
            }
            for c in ("effort", "velocity", "acceleration", "passive"):
                res[c] = res[c] + rng.normal(0.0, NOISE[c], 6)
            # Generalized-torque residual M(q) @ dqacc localises the fault to its joint.
            dqacc = d.qacc - dr.qacc
            dqacc[r.vid] = res["acceleration"]
            mujoco.mj_mulM(m, d, mvec, dqacc)
            res["torque"] = mvec[r.vid].copy()
            monitor.update(res, cmd - d.qpos[r.qid])
            if monitor.fallback and fallback_time is None:
                fallback_time = d.time - t_start
            steps += 1
            fr = m.actuator_forcerange[r.act[fj], 1]
            sat_steps += abs(d.actuator_force[r.act[fj]]) >= 0.99 * fr
            err = np.abs(cmd - d.qpos[r.qid])
            max_track = np.maximum(max_track, err)
            lag_steps += err[fj] > 0.1
            peak_v = np.maximum(peak_v, np.abs(d.qvel[r.vid]))
            min_cap = np.minimum(min_cap, monitor.capability)
            persistent = monitor.alarm
            if fault_on and first_detect is None and persistent[fj]:
                first_detect = d.time - t_start - faults.onset_s
            false_alarm_steps += int(np.sum(np.delete(persistent, fj))) if fault_on else int(np.sum(persistent))
            if record:
                rec["qvel"].append(np.abs(d.qvel[r.vid].copy()))
                for c in CHANNELS:
                    rec[f"res_{c}"].append(np.abs(res[c]))
    metrics = dict(ex.metrics)
    aborted = mode == "adaptive" and monitor.fallback
    if aborted:
        # A safe stop aborts the task. Without this, a held arm that sags onto the
        # pad with the cube still gripped would be scored as "placed".
        metrics["success"] = False
    out = {
        "condition": condition, "mode": mode, "episode": ep, **metrics, "aborted_by_fallback": bool(aborted),
        "fallback_time_s": fallback_time,
        "duration_s": d.time - t_start, "ticks": ticks, **counts,
        "intervention_pct": 100.0 * (ticks - counts["execute"]) / max(ticks, 1),
        "joint_clamp_pct": (100.0 * joint_clamps / max(ticks, 1)).round(2).tolist(),
        "fault_joint_saturation_pct": 100.0 * sat_steps / max(steps, 1),
        "max_tracking_error_rad": max_track.round(4).tolist(),
        "fault_joint_lag_pct": 100.0 * lag_steps / max(steps, 1),
        "peak_qvel_rad_s": peak_v.round(3).tolist(),
        "min_capability": min_cap.round(3).tolist(),
        "fallback_triggered": bool(monitor.fallback),
        "detection_latency_s": first_detect,
        "false_alarm_steps": false_alarm_steps,
        "timeouts": sum("TIMEOUT" in s for s in ex.log),
        "regrasps": sum("regrasp" in s for s in ex.log),
    }
    if record:
        out["_rec"] = {k: np.asarray(v) for k, v in rec.items()}
    return out


def summarize(rows):
    out = {}
    for key in sorted({(r["condition"], r["mode"]) for r in rows}):
        g = [r for r in rows if (r["condition"], r["mode"]) == key]
        mean = lambda f: float(np.mean([r[f] for r in g]))
        det = [r["detection_latency_s"] for r in g if r["detection_latency_s"] is not None]
        out[f"{key[0]}/{key[1]}"] = {
            "episodes": len(g),
            "success_rate": mean("success"),
            "lifted_rate": mean("lifted"), "held_rate": mean("held"), "placed_rate": mean("placed"),
            "mean_duration_s": mean("duration_s"),
            "mean_intervention_pct": mean("intervention_pct"),
            "retime": int(sum(r["retime"] for r in g)), "reject": int(sum(r["reject"] for r in g)),
            "fallback_ticks": int(sum(r["fallback"] for r in g)),
            "fallback_episodes": int(sum(r["fallback_triggered"] for r in g)),
            "aborted_episodes": int(sum(r["aborted_by_fallback"] for r in g)),
            "mean_fault_joint_saturation_pct": mean("fault_joint_saturation_pct"),
            "mean_max_tracking_error_j2_rad": float(np.mean([r["max_tracking_error_rad"][1] for r in g])),
            "mean_j2_lag_pct": mean("fault_joint_lag_pct"),
            "mean_peak_qvel_j2_rad_s": float(np.mean([r["peak_qvel_rad_s"][1] for r in g])),
            "mean_min_capability_j2": float(np.mean([r["min_capability"][1] for r in g])),
            "detected_episodes": len(det),
            "median_detection_latency_s": float(np.median(det)) if det else None,
            "false_alarm_steps": int(sum(r["false_alarm_steps"] for r in g)),
            "mean_regrasps": mean("regrasps"),
        }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    p.add_argument("--modes", nargs="+", default=["bypass", "static", "adaptive"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", type=Path, default=ROOT / "results/shape_benchmark")
    args = p.parse_args()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = args.out / run_id
    out.mkdir(parents=True, exist_ok=False)
    jobs = [(str(args.model), str(args.config), c, mo, e, False, {}) for c in args.conditions for mo in args.modes for e in range(args.episodes)]
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run_episode, jobs, chunksize=4))
    (out / "episodes.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    summary = {"run_id": run_id, "episodes_per_cell": args.episodes, "config": str(args.config),
               "tick_s": TICK_STEPS * 0.005, "noise": NOISE,
               "conditions": {k: asdict(v) for k, v in CONDITIONS.items() if k in args.conditions},
               "cells": summarize(rows), "wall_s": round(time.time() - t0, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    for k, v in summary["cells"].items():
        print(f"{k:28s} success={v['success_rate']:.2f} interv={v['mean_intervention_pct']:5.1f}% "
              f"dur={v['mean_duration_s']:.1f}s sat={v['mean_fault_joint_saturation_pct']:5.1f}% "
              f"track_j2={v['mean_max_tracking_error_j2_rad']:.3f} lag={v['mean_j2_lag_pct']:4.1f}% cap_j2={v['mean_min_capability_j2']:.2f} "
              f"det={v['detected_episodes']}/{v['episodes']} fa={v['false_alarm_steps']} abort={v['aborted_episodes']}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
