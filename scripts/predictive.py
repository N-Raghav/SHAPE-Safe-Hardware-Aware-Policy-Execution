"""Predictive safety filter: check a whole action chunk on a model of the worn arm before
executing it (the "predictive safety filter" block of the Day 1 architecture).

When the policy emits a new chunk, SHAPE builds a copy of the arm whose parameters come
from its own estimates (identified extra friction and damping, available torque from the
health estimate, the torque allowance it will enforce), simulates the chunk forward from
the measured state through the same gate, and predicts:
  * tracking error (can the worn joints follow it?)
  * table impact force (does the arm hit the table harder than a normal grasp?)
  * end-of-chunk servo temperature (will a joint hit its thermal cut-off?)
  * torque saturation (fraction of the chunk a joint spends pinned at its torque limit;
    slowing the chunk reduces it, so this is the main reason to retime)

Decision:
  execute  prediction is within limits
  retime   too fast for the worn arm: stretch the chunk in time (1.5x, 2x, 3x) and re-check
  reject   no stretch makes it acceptable: hold position and request a new chunk
  (repeated rejects escalate to the gate's safe stop)
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from thermal import ThermalParams


@dataclass
class ChunkVerdict:
    decision: str          # execute | retime | reject
    stretch: float
    chunk: np.ndarray      # chunk to execute (time-stretched when retimed)
    predicted: dict


def stretch_chunk(chunk, factor):
    """Resample a (K, 6) chunk to round(K * factor) ticks by linear interpolation."""
    K = len(chunk)
    n = max(K, int(round(K * factor)))
    src = np.linspace(0.0, K - 1, n)
    return np.stack([np.interp(src, np.arange(K), chunk[:, j]) for j in range(chunk.shape[1])], axis=1)


class ChunkPredictor:
    def __init__(self, model: mujoco.MjModel, robot, tick_steps=7, max_track_rad=0.15,
                 max_impact_n=12.0, temp_limit=65.0, max_saturation=1.0, stretches=(1.0, 1.5, 2.0, 3.0), horizon=None):
        self.m = model
        self.d = mujoco.MjData(model)
        self.r = robot
        self.tick_steps = tick_steps
        self.max_track, self.max_impact, self.temp_limit = max_track_rad, max_impact_n, temp_limit
        self.max_sat = max_saturation
        self.stretches = stretches
        self.horizon = horizon              # ticks to check (None = whole chunk)
        self.nom_f = model.dof_frictionloss.copy()
        self.nom_b = model.dof_damping.copy()
        self.tp = ThermalParams()
        robot_root = model.body_rootid[robot.jaws[0]]
        self.is_robot = model.body_rootid == robot_root
        self.cube_body = robot.cube

    def set_arm(self, torque_limit, extra_friction, extra_damping):
        """Make the predictor's arm match SHAPE's current belief about the real one."""
        a, v = self.r.act, self.r.vid
        self.m.actuator_forcerange[a, 0], self.m.actuator_forcerange[a, 1] = -torque_limit, torque_limit
        self.m.dof_frictionloss[v] = self.nom_f[v] + np.maximum(extra_friction, 0.0)
        self.m.dof_damping[v] = self.nom_b[v] + np.maximum(extra_damping, 0.0)

    def _impact(self):
        worst = 0.0
        f = np.zeros(6)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            # robot against the world (table/floor), not against the cube
            if (self.is_robot[b1] != self.is_robot[b2]) and self.cube_body not in (b1, b2):
                mujoco.mj_contactForce(self.m, self.d, i, f)
                worst = max(worst, abs(f[0]))
        return worst

    def rollout(self, qpos, qvel, chunk, gate, capability, temp):
        d = self.d
        d.qpos[:], d.qvel[:] = qpos, qvel
        d.act[:] = 0
        mujoco.mj_forward(self.m, d)
        prev = d.qpos[self.r.qid].copy()   # start from where the arm is
        T = np.asarray(temp, float).copy()
        p = self.tp
        max_track = peak_impact = 0.0
        n = len(chunk) if self.horizon is None else min(len(chunk), self.horizon)
        sat = np.zeros(6)
        lim = np.abs(self.m.actuator_forcerange[self.r.act, 1])
        dt = self.m.opt.timestep
        for t in range(n):
            dec = gate.filter(prev, chunk[t], capability, measured=d.qpos[self.r.qid].copy(),
                              leash_mask=capability < 1.0)
            prev = dec.action
            d.ctrl[self.r.act] = prev
            for _ in range(self.tick_steps):
                mujoco.mj_step(self.m, d)
                tau = d.actuator_force[self.r.act]
                sat += np.abs(tau) >= 0.98 * lim
                T += dt * ((tau / p.k_t) ** 2 * p.r_winding - (T - p.t_amb) / p.r_th) / p.c_th
            # error against the command SHAPE sends (not the raw chunk target, whose step-like
            # jumps the gate smooths on purpose): can the worn joints follow it?
            max_track = max(max_track, float(np.abs(prev - d.qpos[self.r.qid])[:5].max()))
            peak_impact = max(peak_impact, self._impact())
        frac = sat[:5] / max(n * self.tick_steps, 1)    # arm joints: fraction of steps pinned at the torque limit
        return {"max_track_rad": max_track, "impact_n": peak_impact, "end_temp_max": float(T[:5].max()),  # arm joints; gripper heat is handled by the grip-force cap
               
                "saturation": float(frac.max())}

    def check(self, qpos, qvel, chunk, gate, capability, temp):
        last = None
        for s in self.stretches:
            c = stretch_chunk(chunk, s) if s != 1.0 else chunk
            pred = self.rollout(qpos, qvel, c, gate, capability, temp)
            last = pred
            ok = (pred["max_track_rad"] <= self.max_track and pred["impact_n"] <= self.max_impact
                  and pred["end_temp_max"] <= self.temp_limit and pred["saturation"] <= self.max_sat)
            if ok:
                return ChunkVerdict("execute" if s == 1.0 else "retime", s, c, pred)
            if pred["impact_n"] > self.max_impact or pred["end_temp_max"] > self.temp_limit:
                # slowing a chunk does not stop it hitting the table or cool a servo much: reject now
                break
        return ChunkVerdict("reject", 0.0, chunk, last)
