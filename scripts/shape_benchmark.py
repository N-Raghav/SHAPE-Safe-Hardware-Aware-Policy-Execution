"""Clean/degraded SO-101 benchmark for SHAPE: any joint, joint combinations, several tasks.

Each episode runs the Policy Lab scripted expert on the Policy Lab task model,
with a healthy reference copy of the arm stepped from the measured state to
produce effort/velocity/acceleration/passive/torque residuals.

Modes
  bypass    raw expert targets go straight to the plant (no SHAPE)
  static    position + fixed per-joint rate gate (today's browser gate, at policy rate)
  adaptive  residual-driven per-joint capability + command leash + behavioural fallback

Tasks
  standard    Policy Lab layout: cube in the small front box, fixed green pad, full gripper orientation
  wide        cube anywhere on the reachable arc, pad on the opposite side (large pan + wrist-roll swings),
              gripper only constrained to point down
  round_trip  standard pick-and-place, then pick the cube off the pad and return it (two placements,
              twice the loaded motion)

Usage
  python scripts/shape_benchmark.py --episodes 20 --config configs/safety_limits_calibrated.yaml
  python scripts/shape_benchmark.py --suite joints --tasks standard wide round_trip --modes bypass adaptive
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
from so101_task import (HOME, JOINTS, DLSIK, Faults, JointFault, Robot, ScriptedExpert, build_model,  # noqa: E402
                        sample_cube_xy)
from shape_layer import CHANNELS, HealthMonitor, ShapeGate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "external/so101-policy-lab/public/models/so101/SO101.xml"
DEFAULT_CONFIG = ROOT / "configs/safety_limits.yaml"
TICK_STEPS = 7          # 7 x 5 ms = 35 ms policy tick (browser expert sleeps 33 ms)
SHORT = ["pan", "lift", "elbow", "wflex", "wroll", "grip"]

FORCE = dict(force_scale=0.4)
FRICDAMP = dict(friction_scale=4.0, damping_scale=3.0)
COMBINED = dict(force_scale=0.4, friction_scale=4.0, damping_scale=3.0)


def _f(*specs, onset_s=0.0):
    return Faults(tuple(JointFault(j, **kw) for j, kw in specs), onset_s)


# Original joint-2 suite (kept so earlier results stay reproducible).
LIFT_SUITE = {
    "clean": _f(),
    "force_loss": _f((1, FORCE)),
    "friction_damping": _f((1, FRICDAMP)),
    "combined": _f((1, COMBINED)),
    "force_loss_midrun": _f((1, FORCE), onset_s=3.0),
    "severe_force_loss": _f((1, dict(force_scale=0.2))),
}
# Every joint, one at a time, plus multi-joint combinations and severe faults.
JOINT_SUITE = {"clean": _f()}
for _j, _n in enumerate(SHORT):
    JOINT_SUITE[f"{_n}_force"] = _f((_j, FORCE))
    JOINT_SUITE[f"{_n}_fricdamp"] = _f((_j, FRICDAMP))
JOINT_SUITE.update({
    "lift+elbow_force": _f((1, dict(force_scale=0.5)), (2, dict(force_scale=0.5))),
    "pan+lift_fricdamp": _f((0, FRICDAMP), (1, FRICDAMP)),
    "elbow+wflex_combined": _f((2, COMBINED), (3, COMBINED)),
    "lift_force+wroll_fricdamp": _f((1, FORCE), (4, FRICDAMP)),
    "global_wear": _f(*[(j, dict(force_scale=0.7, friction_scale=2.0, damping_scale=2.0)) for j in range(5)]),
    "lift_severe": _f((1, dict(force_scale=0.2))),
    "elbow_severe": _f((2, dict(force_scale=0.2))),
    "grip_severe": _f((5, dict(force_scale=0.1))),
    "elbow_force_midrun": _f((2, FORCE), onset_s=3.0),
})
CONDITIONS = {**LIFT_SUITE, **{k: v for k, v in JOINT_SUITE.items() if k not in LIFT_SUITE}}
SUITES = {"lift": list(LIFT_SUITE), "joints": list(JOINT_SUITE)}
TASKS = ("standard", "wide", "round_trip")
# Reachable arc for a down-pointing gripper (see docs/shape_benchmark_results.md).
WIDE_X, WIDE_Y = (0.50, 0.55), (-0.45, -0.17)
# Measurement noise injected into residual channels (same values as run_residual_benchmark.py).
NOISE = {"effort": 0.001, "velocity": 0.002, "acceleration": 0.2, "passive": 0.01}


def task_layout(task, ep):
    """Cube start xy and list of drop xy targets for one episode."""
    if task == "standard":
        cube = sample_cube_xy(ep)
        return cube, [None], False
    if task == "wide":
        g = np.random.default_rng(500 + ep)
        cube = (g.uniform(*WIDE_X), g.uniform(*WIDE_Y))
        # Pad on the opposite side of the arc: forces a large pan swing while loaded.
        drop_y = -0.42 if cube[1] > -0.31 else -0.19
        return cube, [(g.uniform(*WIDE_X), drop_y)], True
    if task == "round_trip":
        cube = sample_cube_xy(ep)
        return cube, [(0.53, -0.22), cube], True
    raise ValueError(task)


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
    model_xml, config, condition, mode, ep, record, overrides = job[:7]
    task = job[7] if len(job) > 7 else "standard"
    faults = CONDITIONS[condition]
    faulted = np.zeros(6, bool)
    faulted[faults.faulted] = True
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

    cube_xy, drops, yaw_free = task_layout(task, ep)
    if drops[0] is not None:  # move the visual pad to the first drop target
        for mm in (m, mr):
            mm.body_pos[r.target][:2] = drops[0]
    mujoco.mj_resetData(m, d)
    d.qpos[r.qid] = HOME
    d.ctrl[r.act] = HOME
    r.place_cube(d, *cube_xy)
    mujoco.mj_forward(m, d)
    for _ in range(100):
        mujoco.mj_step(m, d)
    nominal = r.nominal()
    ex = ScriptedExpert(r, DLSIK(m, r), d, TICK_STEPS * dt_phys, yaw_free=yaw_free)
    leg_metrics = []

    def legs():
        for drop in drops:
            yield from ex.episode(drop)
            leg_metrics.append(dict(ex.metrics))

    counts = {"execute": 0, "retime": 0, "reject": 0, "fallback": 0}
    joint_clamps = np.zeros(6, int)
    ticks = steps = 0
    prev_cmd, prev_raw = HOME.copy(), HOME.copy()
    lag_steps = np.zeros(6, int)
    max_track = np.zeros(6)
    peak_v = np.zeros(6)
    min_cap = np.ones(6)
    first_detect = np.full(6, np.nan)
    false_alarm = np.zeros(6, int)
    mvec = np.zeros(m.nv)
    robot_root = m.body_rootid[r.jaws[0]]
    is_robot = m.body_rootid == robot_root
    rec = {"raw_rate": [], "cmd_rate": [], "qvel": [], **{f"res_{c}": [] for c in CHANNELS}} if record else None
    fault_on = False
    fallback_time = None
    t_start = d.time
    for _ in legs():
        if not fault_on and faults.active and d.time - t_start >= faults.onset_s:
            r.apply_faults(faults, nominal)
            fault_on = True
        raw = ex.command()
        if mode == "bypass":
            cmd, status, clamped = raw, "execute", np.zeros(6, bool)
        else:
            adaptive = mode == "adaptive"
            cap = monitor.capability if adaptive else np.ones(6)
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
            free_space = not any(is_robot[m.geom_bodyid[d.contact[i].geom1]] != is_robot[m.geom_bodyid[d.contact[i].geom2]]
                                 for i in range(d.ncon))
            monitor.update(res, cmd - d.qpos[r.qid], d.qvel[r.vid], torque_valid=free_space)
            if monitor.fallback and fallback_time is None:
                fallback_time = d.time - t_start
            steps += 1
            err = np.abs(cmd - d.qpos[r.qid])
            max_track = np.maximum(max_track, err)
            lag_steps += err > 0.1
            peak_v = np.maximum(peak_v, np.abs(d.qvel[r.vid]))
            min_cap = np.minimum(min_cap, monitor.capability)
            alarm = monitor.alarm
            if fault_on:
                new = alarm & faulted & np.isnan(first_detect)
                first_detect[new] = d.time - t_start - faults.onset_s
                false_alarm += alarm & ~faulted
            else:
                false_alarm += alarm
            if record:
                rec["qvel"].append(np.abs(d.qvel[r.vid].copy()))
                for c in CHANNELS:
                    rec[f"res_{c}"].append(np.abs(res[c]))
    metrics = {k: all(lm[k] for lm in leg_metrics) if isinstance(leg_metrics[0][k], bool) else float(np.max([lm[k] for lm in leg_metrics]))
               for k in leg_metrics[0]} if len(leg_metrics) == len(drops) else {"success": False, "both_jaws": False, "lifted": False,
                                                                                    "held": False, "placed": False, "qpos_sane": False,
                                                                                    "place_error_m": float("nan")}
    aborted = mode == "adaptive" and monitor.fallback
    if aborted:
        # A safe stop aborts the task. Without this, a held arm that sags onto the
        # pad with the cube still gripped would be scored as "placed".
        metrics["success"] = False
    fj = faults.faulted
    lag_pct = 100.0 * lag_steps / max(steps, 1)
    out = {
        "condition": condition, "task": task, "mode": mode, "episode": ep, "faulted_joints": fj,
        **metrics, "aborted_by_fallback": bool(aborted), "fallback_time_s": fallback_time,
        "fallback_reason": monitor.fallback_reason,
        "duration_s": d.time - t_start, "ticks": ticks, **counts,
        "intervention_pct": 100.0 * (ticks - counts["execute"]) / max(ticks, 1),
        "joint_clamp_pct": (100.0 * joint_clamps / max(ticks, 1)).round(2).tolist(),
        "max_tracking_error_rad": max_track.round(4).tolist(),
        "lag_pct": lag_pct.round(2).tolist(),
        # Worst faulted joint (or worst joint overall when clean).
        "worst_track_rad": float(max_track[fj].max() if fj else max_track[:5].max()),
        "worst_lag_pct": float(lag_pct[fj].max() if fj else lag_pct[:5].max()),
        "peak_qvel_rad_s": peak_v.round(3).tolist(),
        "min_capability": min_cap.round(3).tolist(),
        "fallback_triggered": bool(monitor.fallback),
        "detection_latency_s": [None if np.isnan(x) else float(x) for x in first_detect],
        "detected_all": bool(fj) and bool(np.all(~np.isnan(first_detect[fj]))),
        "missed_joints": [j for j in fj if np.isnan(first_detect[j])],
        "false_alarm_steps": false_alarm.tolist(),
        "timeouts": sum("TIMEOUT" in s for s in ex.log),
        "regrasps": sum("regrasp" in s for s in ex.log),
    }
    if record:
        out["_rec"] = {k: np.asarray(v) for k, v in rec.items()}
    return out


def summarize(rows):
    out = {}
    for key in sorted({(r["condition"], r.get("task", "standard"), r["mode"]) for r in rows}):
        g = [r for r in rows if (r["condition"], r.get("task", "standard"), r["mode"]) == key]
        mean = lambda f: float(np.mean([r[f] for r in g]))
        fj = g[0]["faulted_joints"]
        lat = [max(r["detection_latency_s"][j] for j in fj) for r in g if r["detected_all"]]
        missed = {}
        for r in g:
            for j in r["missed_joints"]:
                missed[SHORT[j]] = missed.get(SHORT[j], 0) + 1
        out["/".join(key)] = {
            "condition": key[0], "task": key[1], "mode": key[2], "faulted": [SHORT[j] for j in fj],
            "episodes": len(g),
            "success_rate": mean("success"),
            "mean_duration_s": mean("duration_s"),
            "mean_intervention_pct": mean("intervention_pct"),
            "aborted_episodes": int(sum(r["aborted_by_fallback"] for r in g)),
            "abort_reasons": {k: sum(1 for r in g if r["aborted_by_fallback"] and r["fallback_reason"] == k) for k in ("lost_tracking", "stall")},
            "mean_worst_track_rad": mean("worst_track_rad"),
            "mean_worst_lag_pct": mean("worst_lag_pct"),
            "mean_min_capability_faulted": {SHORT[j]: float(np.mean([r["min_capability"][j] for r in g])) for j in fj},
            "detected_all_episodes": int(sum(r["detected_all"] for r in g)),
            "missed_by_joint": missed,
            "median_detection_latency_s": float(np.median(lat)) if lat else None,
            "false_alarm_steps_by_joint": {SHORT[j]: int(sum(r["false_alarm_steps"][j] for r in g)) for j in range(6)
                                           if sum(r["false_alarm_steps"][j] for r in g)},
            "mean_regrasps": mean("regrasps"),
            "mean_timeouts": mean("timeouts"),
        }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--suite", choices=list(SUITES), default="lift")
    p.add_argument("--conditions", nargs="+", help="overrides --suite")
    p.add_argument("--tasks", nargs="+", default=["standard"], choices=TASKS)
    p.add_argument("--modes", nargs="+", default=["bypass", "static", "adaptive"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", type=Path, default=ROOT / "results/shape_benchmark")
    args = p.parse_args()
    conditions = args.conditions or SUITES[args.suite]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = args.out / run_id
    out.mkdir(parents=True, exist_ok=False)
    jobs = [(str(args.model), str(args.config), c, mo, e, False, {}, t)
            for t in args.tasks for c in conditions for mo in args.modes for e in range(args.episodes)]
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run_episode, jobs, chunksize=4))
    (out / "episodes.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    summary = {"run_id": run_id, "episodes_per_cell": args.episodes, "config": str(args.config),
               "tick_s": TICK_STEPS * 0.005, "noise": NOISE, "tasks": args.tasks,
               "conditions": {k: asdict(CONDITIONS[k]) for k in conditions},
               "cells": summarize(rows), "wall_s": round(time.time() - t0, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    for k, v in summary["cells"].items():
        print(f"{k:42s} succ={v['success_rate']:.2f} dur={v['mean_duration_s']:4.1f}s track={v['mean_worst_track_rad']:.3f} "
              f"lag={v['mean_worst_lag_pct']:4.1f}% det={v['detected_all_episodes']}/{v['episodes']} "
              f"miss={v['missed_by_joint']} cap={ {a: round(b, 2) for a, b in v['mean_min_capability_faulted'].items()} } "
              f"fa={v['false_alarm_steps_by_joint']} abort={v['aborted_episodes']}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
