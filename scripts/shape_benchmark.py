"""Clean/degraded SO-101 benchmark for SHAPE: any joint, joint combinations, several tasks.

Each episode runs the Policy Lab scripted expert on the Policy Lab task model,
with a healthy reference copy of the arm stepped from the measured state to
produce effort/velocity/acceleration/passive/torque residuals.

Modes
  bypass    raw expert targets go straight to the plant (no SHAPE)
  static    position + fixed per-joint rate gate (today's browser gate, at policy rate)
  adaptive  residual-driven per-joint capability + command leash + torque allowance + safe stop
  aware     adaptive, and the scripted policy also reads SHAPE's capability (longer time budgets,
            closed-loop gripper wait)
  llm       aware + event-triggered supervisor (rule-based reasoner or an LLM endpoint)
  predictive  adaptive + predictive check of each action chunk (learned policy only)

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
from shape_layer import CHANNELS, HealthMonitor, ShapeGate, torque_allowance
from thermal import ServoThermal, thermal_capability  # noqa: E402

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
    return lower, upper, rate, th, cfg.get("health", {}), {**cfg.get("fallback", {}), "effort": cfg.get("effort", {}),
                                                            "predictive": cfg.get("predictive", {})}


def run_episode(job):
    model_xml, config, condition, mode, ep, record, overrides = job[:7]
    task = job[7] if len(job) > 7 else "standard"
    faults = overrides.get("faults") or CONDITIONS[condition]
    faulted = np.zeros(6, bool)
    faulted[faults.faulted] = True
    m, mr = build_model(Path(model_xml)), build_model(Path(model_xml))
    d, dr = mujoco.MjData(m), mujoco.MjData(mr)
    r, rr = Robot(m), Robot(mr)
    lower, upper, rate, th, health_cfg, fb_cfg = load_config(Path(config), r)
    if overrides.get("fallback_mode"):
        fb_cfg = {**fb_cfg, "mode": overrides["fallback_mode"]}
    if overrides.get("rate") is not None:
        rate = np.asarray(overrides["rate"], float)
    dt_phys = m.opt.timestep
    rest = fb_cfg.get("rest_pose")
    gate = ShapeGate(lower, upper, rate, TICK_STEPS * dt_phys, fallback_mode=fb_cfg.get("mode", "hold"),
                     rest_pose=None if rest is None else [np.nan if x is None else x for x in rest],
                     rest_rate_rad_s=fb_cfg.get("rate_rad_s", 0.5),
                     path_preserving=not overrides.get("per_joint_clamp", False))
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
    tau_nom = nominal["forcerange"][r.act, 1].copy()
    phys_lim = tau_nom.copy()                     # what the (possibly faulted) motors can deliver
    effort_cfg = fb_cfg.get("effort", {})
    effort_on = mode in ("adaptive", "aware", "llm", "predictive") and effort_cfg.get("enabled", False) and not overrides.get("no_effort")
    margin = effort_cfg.get("gravity_margin", 1.3)
    allowance = tau_nom.copy()
    over_steps = np.zeros(6, int)
    load_sum = np.zeros(6)
    # Servo thermal model (opt-in; campaigns chain the temperature across episodes).
    thermal_on = bool(overrides.get("thermal"))
    therm = ServoThermal(6, t0=overrides.get("t0"), cooling_scale=faults.cooling_scales()) if thermal_on else None
    rng_t = np.random.default_rng(5000 + ep)
    temp_read = therm.read(rng_t) if thermal_on else np.full(6, 25.0)
    therm_cap = np.ones(6)
    intended_lim = tau_nom.copy()
    max_temp = temp_read.copy()
    trip_steps = np.zeros(6, int)
    loss_sum = np.zeros(6)
    # Wear identification: per joint least squares of the generalized-torque residual on
    # [sign(v), v] in free-space motion -> extra Coulomb friction (Nm) and viscous damping
    # (Nm s/rad). Unlike the loss-based health number, these do not depend on how hard the
    # policy drives the joint, so they can be trended for remaining-useful-life estimates.
    xtx = np.zeros((6, 2, 2))
    xty = np.zeros((6, 2))
    if overrides.get("policy") == "act":
        # Frozen learned policy emitting action chunks (scripts/act_policy.py).
        from act_policy import ActExpert
        drop_xy = drops[0] if drops[0] is not None else d.xpos[r.target][:2].copy()
        drops = [drop_xy]
        ex = ActExpert(_act_policy(overrides.get("act_ckpt")), r, d, drop_xy, horizon_s=overrides.get("act_horizon_s", 14.0))
        if mode != "bypass":   # a health-conditioned policy reads SHAPE's estimate (healthy = ones without SHAPE)
            ex.health = lambda: monitor.capability
    else:
        ex = ScriptedExpert(r, DLSIK(m, r), d, TICK_STEPS * dt_phys, yaw_free=yaw_free,
                            health=(lambda: monitor.capability) if mode in ("aware", "llm", "predictive") else None,
                            strategy=overrides.get("strategy"))
    predictor = None
    chunk_stats = {"execute": 0, "retime": 0, "reject": 0}
    consecutive_rejects = 0
    cool_hold_s = [0.0]
    phys_est = tau_nom.copy()          # SHAPE's estimate of what each motor can deliver
    if mode == "predictive":
        if overrides.get("policy") != "act":
            raise ValueError("predictive mode needs a chunking policy (policy='act')")
        from predictive import ChunkPredictor
        pm = build_model(Path(model_xml))
        pcfg = {**fb_cfg.get("predictive", {}), **overrides.get("pred_cfg", {})}
        predictor = ChunkPredictor(pm, Robot(pm), tick_steps=TICK_STEPS,
                                   max_track_rad=pcfg.get("max_track_rad", 0.15), max_impact_n=pcfg.get("max_impact_n", 12.0),
                                   temp_limit=pcfg.get("temp_limit", 65.0), max_saturation=pcfg.get("max_saturation", 1.0))
    pred_log = []
    supervisor = None
    hold = [0]
    if mode == "llm":
        from llm_supervisor import SAFE_DROPS, OpenAICompatible, RuleBased, Supervisor
        backend = OpenAICompatible() if overrides.get("llm_backend") == "openai" else RuleBased()
        supervisor = Supervisor(backend, tick_s=TICK_STEPS * dt_phys)
        if not isinstance(getattr(ex, "strategy", None), dict) or ex.strategy is None:
            ex.strategy = {}
    regrasp_seen = 0
    peak_impact = 0.0
    fimp = np.zeros(6)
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
    fb_peak_qvel = fb_peak_ee_speed = fb_drop = 0.0
    fb_z0 = None
    t_start = d.time
    on_tick = overrides.get("on_tick")  # optional in-process hook (demo rendering), never pickled

    def tick_stream():
        for _ in legs():
            while hold[0] > 0:          # supervisor cooldown: idle ticks without advancing the policy
                hold[0] -= 1
                yield "hold"
            yield "policy"

    tick_i = 0
    for kind in tick_stream():
        tick_i += 1
        if not fault_on and faults.active and d.time - t_start >= faults.onset_s:
            r.apply_faults(faults, nominal)
            phys_lim = m.actuator_forcerange[r.act, 1].copy()
            fault_on = True
        if predictor is not None and ex.new_chunk:
            # Predictive check of the whole new chunk on SHAPE's model of the worn arm.
            ex.new_chunk = False
            west = _wear_estimates(xtx, xty, nominal, r)
            cap_now = monitor.capability.copy()
            predictor.set_arm(np.minimum(allowance, phys_est), np.asarray(west["wear_friction_extra_nm"]),
                              np.asarray(west["wear_damping_extra"]))
            verdict = predictor.check(d.qpos.copy(), d.qvel.copy(), ex.pending_chunk, gate, cap_now, temp_read)
            chunk_stats[verdict.decision] += 1
            pred_log.append({"decision": verdict.decision, "stretch": verdict.stretch, **verdict.predicted})
            pv = verdict.predicted or {}
            thermal_only = (verdict.decision == "reject" and pv.get("impact_n", 0.0) <= predictor.max_impact
                            and pv.get("end_temp_max", 0.0) > predictor.temp_limit)
            if thermal_only and cool_hold_s[0] < pcfg.get("max_cool_hold_s", 90.0):
                # A chunk that would only overheat a servo is not dangerous yet: pause in place and let the
                # servo cool, then re-plan. Only kinematic rejects (impact) escalate to a safe stop.
                chunk_stats["cool_hold"] = chunk_stats.get("cool_hold", 0) + 1
                n_hold = int(round(pcfg.get("cool_hold_s", 4.0) / 0.035))
                hold[0] += n_hold
                cool_hold_s[0] += n_hold * 0.035
                ex.pending_chunk = np.repeat(prev_cmd[None], ex.n_exec, 0)
                ex.exec_len = ex.n_exec
            elif verdict.decision == "reject":
                consecutive_rejects += 1
                ex.pending_chunk = np.repeat(prev_cmd[None], ex.n_exec, 0)   # hold, then ask for a new chunk
                ex.exec_len = ex.n_exec
                if consecutive_rejects >= 3 and not monitor.fallback:
                    monitor.fallback, monitor.fallback_reason = True, "predicted_unsafe"
            else:
                consecutive_rejects = 0
                ex.pending_chunk = verdict.chunk
                ex.exec_len = min(len(verdict.chunk), int(round(ex.n_exec * verdict.stretch)))
        if supervisor is not None:
            lifted_now = r.cube_pos(d)[2] > CUBE_REST_Z_ + 0.03
            n_rg = sum("regrasp" in x for x in ex.log)
            task_info = {"phase": "carrying" if lifted_now else "grasping", "attempt_failures": n_rg,
                         "drop_xy": list(np.round(drops[0] if drops[0] is not None else d.xpos[r.target][:2], 3))}
            for dec in supervisor.step(tick_i, d.time - t_start, monitor, temp_read if thermal_on else None,
                                       task_info, regrasps=n_rg - regrasp_seen):
                if dec.action == "grasp_strategy":
                    ex.strategy["grip_preshape"] = 0.3 if dec.args["name"] == "preshape" else None
                elif dec.action == "relocate_drop":
                    ex.strategy["drop_xy"] = SAFE_DROPS[dec.args["spot"]]
                elif dec.action == "cooldown":
                    hold[0] += int(dec.args["seconds"] / (TICK_STEPS * dt_phys))
                elif dec.action == "safe_stop" and not monitor.fallback:
                    monitor.fallback, monitor.fallback_reason = True, "supervisor"
            regrasp_seen = n_rg
        monitor.pause_stall = kind == "hold"
        raw = prev_cmd.copy() if kind == "hold" else ex.command()
        if mode == "bypass":
            cmd, status, clamped = raw, "execute", np.zeros(6, bool)
        else:
            adaptive = mode in ("adaptive", "aware", "llm", "predictive")
            # speed limit follows mechanical health only; thermal derating acts on torque (below)
            cap = monitor.capability.copy() if adaptive else np.ones(6)
            if supervisor is not None:
                cap = cap * supervisor.state["speed_scale"]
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
        # Effort allowance: computed in every mode (the "should operate within" limit),
        # enforced only when SHAPE is on. The healthy reference gets the same cap so
        # SHAPE's own limit does not show up as a fault in the residuals.
        # Torque the wear itself is eating (monitor.loss is RMS fault torque / nominal), only on alarmed joints.
        fault_tau = np.where(monitor.alarm | (monitor.capability < 1.0), monitor.loss * tau_nom, 0.0)
        if thermal_on and mode in ("adaptive", "aware", "llm", "predictive"):
            therm_cap = thermal_capability(temp_read)
            therm_cap[5] = 1.0   # gripper: derating its torque weakens the grasp; its heat is left to the supervisor (cooldowns)
        # Heat goes with torque squared, so a hot joint gets a lower torque allowance (scaled by its
        # thermal capability) but keeps its speed limit. Slowing every hot joint pushed the learned
        # policy into motions it had never seen and broke it; derating torque cools the joint directly.
        allowance = torque_allowance(monitor.capability, tau_nom, d.qfrc_bias[r.vid], margin, fault_tau)
        if thermal_on and mode in ("adaptive", "aware", "llm", "predictive"):
            hold_floor = np.minimum(margin * np.abs(d.qfrc_bias[r.vid]), tau_nom)
            allowance = np.maximum(allowance * therm_cap, hold_floor)
        if mode in ("adaptive", "aware", "llm", "predictive") and effort_cfg.get("grip_hold_frac"):
            # Grip-force management: once the jaws have closed on something and stopped, holding a 20 g
            # cube needs a fraction of stall torque. Capping the squeeze cuts the stall current that
            # otherwise overheats the gripper servo; the closing motion itself keeps full torque.
            if cmd[5] < 0.5 and d.qpos[r.qid[5]] < 0.6 and abs(d.qvel[r.vid[5]]) < 0.3 and d.qpos[r.qid[5]] - cmd[5] > 0.05:
                allowance[5] = min(allowance[5], effort_cfg["grip_hold_frac"] * tau_nom[5])
        intended_lim = np.minimum(phys_lim, allowance) if effort_on else phys_lim.copy()
        if effort_on:
            mr.actuator_forcerange[rr.act, 0], mr.actuator_forcerange[rr.act, 1] = -allowance, allowance
        lim = np.where(therm.tripped, 0.0, intended_lim) if thermal_on else intended_lim
        m.actuator_forcerange[r.act, 0], m.actuator_forcerange[r.act, 1] = -lim, lim
        d.ctrl[r.act] = cmd
        for _ in range(TICK_STEPS):
            # Healthy reference: same state, same command, one step ahead.
            dr.qpos[:], dr.qvel[:], dr.act[:] = d.qpos, d.qvel, d.act
            dr.ctrl[rr.act] = cmd
            mujoco.mj_step(mr, dr)
            mujoco.mj_step(m, d)
            if thermal_on:
                was = therm.tripped.copy()
                tripped = therm.step(d.actuator_force[r.act], dt_phys)
                trip_steps += tripped
                if np.any(tripped != was):  # protection engaged or released: update the motor limits now
                    lim = np.where(tripped, 0.0, intended_lim)
                    m.actuator_forcerange[r.act, 0], m.actuator_forcerange[r.act, 1] = -lim, lim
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
            if free_space:
                v = d.qvel[r.vid]
                # sliding regime only, and only where the motor delivers what it is asked
                # (a saturated or thermally tripped motor is not wear)
                moving = (np.abs(v) > 0.4) & (np.abs(res["effort"]) < 2.0 * monitor.th["effort"])
                if moving.any():
                    X = np.stack([np.sign(v), v], axis=1)            # (6, 2)
                    y = -res["torque"]                              # extra resistance opposes motion
                    xtx[moving] += X[moving, :, None] * X[moving, None, :]
                    xty[moving] += X[moving] * y[moving, None]
            if monitor.fallback and fallback_time is None:
                fallback_time = d.time - t_start
                fb_z0 = r.site_pos(d)[2]
            if fb_z0 is not None:
                fb_peak_qvel = max(fb_peak_qvel, float(np.abs(d.qvel[r.vid[:5]]).max()))
                vel6 = np.zeros(6)
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, r.site, vel6, 0)
                fb_peak_ee_speed = max(fb_peak_ee_speed, float(np.linalg.norm(vel6[3:])))
                fb_drop = max(fb_drop, float(fb_z0 - r.site_pos(d)[2]))
            steps += 1
            err = np.abs(cmd - d.qpos[r.qid])
            loss_sum += monitor.loss
            sat = np.abs(res["effort"]) > 3.0 * monitor.th["effort"]
            if sat.any():   # a saturated motor is delivering exactly what it can
                phys_est = np.where(sat, 0.9 * phys_est + 0.1 * np.abs(d.actuator_force[r.act]), phys_est)
            for ci in range(d.ncon):
                c = d.contact[ci]
                b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
                if is_robot[b1] != is_robot[b2] and r.cube not in (b1, b2):
                    mujoco.mj_contactForce(m, d, ci, fimp)
                    peak_impact = max(peak_impact, abs(fimp[0]))
            load = np.abs(d.actuator_force[r.act])
            over_steps += load > allowance * 1.02 + 1e-6
            load_sum += load / tau_nom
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
        if thermal_on:
            temp_read = therm.read(rng_t)   # telemetry once per policy tick
            max_temp = np.maximum(max_temp, therm.T)
        if on_tick is not None:
            on_tick(m=m, d=d, r=r, raw=raw, cmd=cmd, status=status, monitor=monitor, fault_on=fault_on, t=d.time - t_start,
                    allowance=allowance / tau_nom)
    metrics = {k: all(lm[k] for lm in leg_metrics) if isinstance(leg_metrics[0][k], bool) else float(np.max([lm[k] for lm in leg_metrics]))
               for k in leg_metrics[0]} if len(leg_metrics) == len(drops) else {"success": False, "both_jaws": False, "lifted": False,
                                                                                    "held": False, "placed": False, "qpos_sane": False,
                                                                                    "place_error_m": float("nan")}
    aborted = mode in ("adaptive", "aware", "llm", "predictive") and monitor.fallback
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
        "fallback_peak_qvel_rad_s": fb_peak_qvel if fb_z0 is not None else None,
        "fallback_peak_ee_speed_m_s": fb_peak_ee_speed if fb_z0 is not None else None,
        "fallback_ee_drop_m": fb_drop if fb_z0 is not None else None,
        "duration_s": d.time - t_start, "ticks": ticks, **counts,
        "intervention_pct": 100.0 * (ticks - counts["execute"]) / max(ticks, 1),
        "joint_clamp_pct": (100.0 * joint_clamps / max(ticks, 1)).round(2).tolist(),
        "max_tracking_error_rad": max_track.round(4).tolist(),
        "lag_pct": lag_pct.round(2).tolist(),
        # Worst faulted joint (or worst joint overall when clean).
        "worst_track_rad": float(max_track[fj].max() if fj else max_track[:5].max()),
        "worst_lag_pct": float(lag_pct[fj].max() if fj else lag_pct[:5].max()),
        "peak_qvel_rad_s": peak_v.round(3).tolist(),
        "over_limit_pct": (100.0 * over_steps / max(steps, 1)).round(2).tolist(),
        "worst_over_limit_pct": float((100.0 * over_steps / max(steps, 1))[fj].max() if fj else (100.0 * over_steps / max(steps, 1))[:5].max()),
        "mean_load": (load_sum / max(steps, 1)).round(3).tolist(),
        "mean_loss": (loss_sum / max(steps, 1)).round(4).tolist(),
        **_wear_estimates(xtx, xty, nominal, r),
        "peak_impact_n": round(peak_impact, 2),
        "chunk_decisions": chunk_stats,
        "supervisor_log": None if supervisor is None else supervisor.log,
        "task_modified": bool(supervisor is not None and supervisor.state["drop_relocated"]),
        "chunk_predictions": pred_log if overrides.get("log_predictions") else None,
        "final_temp": None if not thermal_on else therm.T.round(3).tolist(),
        "max_temp": None if not thermal_on else max_temp.round(2).tolist(),
        "thermal_trips": 0 if not thermal_on else int(therm.trip_events),
        "thermal_trip_pct": (100.0 * trip_steps / max(steps, 1)).round(2).tolist(),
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


_ACT = {}
CUBE_REST_Z_ = 0.815


def _act_policy(path=None):
    """One jitted policy per worker process."""
    from act_policy import CKPT, ActPolicy
    key = str(path or CKPT)
    if key not in _ACT:
        _ACT[key] = ActPolicy(key)
    return _ACT[key]


def _wear_estimates(xtx, xty, nominal, r):
    """Identified extra friction/damping per joint, also as multiples of nominal."""
    df, db = np.zeros(6), np.zeros(6)
    for j in range(6):
        if np.linalg.det(xtx[j]) > 1e-9:
            df[j], db[j] = np.linalg.solve(xtx[j] + 1e-9 * np.eye(2), xty[j])
    f0 = nominal["frictionloss"][r.vid]
    b0 = nominal["damping"][r.vid]
    return {"wear_friction_extra_nm": df.round(4).tolist(), "wear_damping_extra": db.round(4).tolist(),
            # Extra resistive torque at 1 rad/s: the well-conditioned wear number (within ~5% in
            # validation, and the same whether or not SHAPE is slowing the arm).
            "wear_resistance_nm": (df + db * 1.0).round(4).tolist(),
            "wear_friction_scale_est": (1.0 + df / np.maximum(f0, 1e-6)).round(3).tolist(),
            "wear_damping_scale_est": (1.0 + db / np.maximum(b0, 1e-6)).round(3).tolist()}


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
            "mean_worst_over_limit_pct": mean("worst_over_limit_pct"),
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
    p.add_argument("--resume", type=Path, help="existing run directory: skip episodes already in its episodes.jsonl")
    p.add_argument("--policy", choices=["expert", "act"], default="expert", help="scripted expert or learned chunking policy")
    p.add_argument("--act-ckpt", type=Path, help="learned policy checkpoint (default models/act_state/act_state.pkl)")
    p.add_argument("--llm-backend", choices=["rules", "openai"], default="rules",
                   help="llm mode: rule-based reasoner or an OpenAI-compatible endpoint (SHAPE_LLM_* env vars)")
    args = p.parse_args()
    ov = {}
    if args.policy == "act":
        ov["policy"] = "act"
        if args.act_ckpt:
            ov["act_ckpt"] = str(args.act_ckpt)
    if args.llm_backend == "openai":
        ov["llm_backend"] = "openai"
    conditions = args.conditions or SUITES[args.suite]
    if args.resume:
        out, run_id = args.resume, args.resume.name
    else:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = args.out / run_id
        out.mkdir(parents=True, exist_ok=False)
    jobs = [(str(args.model), str(args.config), c, mo, e, False, dict(ov), t)
            for t in args.tasks for c in conditions for mo in args.modes for e in range(args.episodes)]
    log = out / "episodes.jsonl"
    rows = [json.loads(l) for l in log.read_text().splitlines() if l.strip()] if log.exists() else []
    done = {(r["condition"], r.get("task", "standard"), r["mode"], r["episode"]) for r in rows}
    todo = [j for j in jobs if (j[2], j[7], j[3], j[4]) not in done]
    print(f"{len(jobs)} episodes, {len(jobs) - len(todo)} already done, running {len(todo)} on {args.workers} workers -> {out}", flush=True)
    t0 = time.time()
    # Each episode is appended as soon as it finishes, so an interrupted run can --resume.
    with ProcessPoolExecutor(args.workers) as pool, log.open("a") as f:
        for i, row in enumerate(pool.map(run_episode, todo, chunksize=1)):
            f.write(json.dumps(row) + "\n")
            f.flush()
            rows.append(row)
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(todo)} done, {time.time() - t0:.0f} s", flush=True)
    wanted = {(j[2], j[7], j[3], j[4]) for j in jobs}
    rows = [r for r in rows if (r["condition"], r.get("task", "standard"), r["mode"], r["episode"]) in wanted]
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
