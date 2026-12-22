"""SHAPE runtime: residual health monitor -> per-joint capability -> action gate.

Policy tick:   proposed target -> ShapeGate.filter(prev, proposed, capability, fallback)
Physics step:  residuals -> HealthMonitor.update()

Residual channels (all per joint, plant minus healthy reference from the same state):
  effort        actuator torque                      (local to the actuator)
  velocity      joint velocity after one step        (coupled across joints)
  acceleration  joint acceleration                   (coupled across joints)
  passive       damping/spring torque                (local)
  torque        M(q) @ d(qacc): generalized torque   (local; captures friction too)

Detection (is joint j abnormal?) uses the LOCAL channels (effort, passive, torque),
normalised by calibrated healthy thresholds, and must persist `persistence` steps.
Velocity/acceleration are kept as diagnostics because a fault on one joint shows
up on its neighbours through the mass matrix, which makes them poor for attribution.
The torque residual is exact (M @ dqacc equals the true generalized-force
difference) but a weak joint genuinely changes friction-constraint and contact
forces on its neighbours, so torque only counts against the joint where its
normalised ratio is largest. In contact (torque_valid False) a weak joint
redistributes contact forces onto healthy joints (a weak elbow pressing the arm
into the table shows up on the shoulder and gripper), so attribution from M @ dqacc
is unreliable there. Set torque_in_contact=False to drop the torque channel while
in contact: it removes those false alarms but lets real friction alarms drop out
mid-carry (see docs/shape_benchmark_results.md for the trade-off). Effort and passive are
attributed as-is at all times.

Capability (how much of joint j's torque budget is left) is physical, not
statistical:  loss_j = peak-held windowed RMS of the local torque-equivalent
residual / nominal actuator torque limit;  capability_j = clip(1 - loss_j, c_min, 1).
It is only applied while joint j is alarmed, drops immediately and recovers at
`recover_per_s`. Capability scales joint j's rate limit in the gate. For alarmed joints the gate
also applies a command leash: a step may not take the command further than
`leash_rad` from the measured position, so a weak joint is never asked to chase
a growing backlog. The leash never drags the command toward a sagging joint; it
only blocks motion that would widen the gap.

Fallback is behavioural and only fires once throttling is exhausted: joint j is
alarmed, already at the capability floor (c_min), and still cannot follow its
command (|command - measured| > severe_track_rad) for severe_hold_s. Then the gate
latches and holds the last approved command. A torque-loss threshold alone was
too conservative: a damped joint can have most of its torque budget eaten by the
fault yet still track well once slowed down.
Stall stop: an alarmed joint (at any capability) that is held back by the
leash (lagging >= 0.9 x leash) and not moving (|qvel| < stall_vel) for stall_hold_s
also latches the fallback. It cannot reach its target, and pushing at the torque
limit indefinitely overheats a real servo. In contact the window is longer
(stall_hold_contact_s) because the policy presses into the table on purpose while
grasping and placing.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CHANNELS = ("effort", "velocity", "acceleration", "passive", "torque")
LOCAL = ("effort", "passive", "torque")


@dataclass
class GateDecision:
    action: np.ndarray
    status: str            # execute | retime | reject | fallback
    clamped: np.ndarray    # per-joint bool


class ShapeGate:
    def __init__(self, lower, upper, max_rate, dt, min_capability_scale=0.1, leash_rad=0.1):
        self.leash = leash_rad
        self.lower, self.upper = np.asarray(lower, float), np.asarray(upper, float)
        self.max_rate, self.dt = np.asarray(max_rate, float), dt
        self.min_scale = min_capability_scale

    def filter(self, prev, proposed, capability, fallback=False, measured=None, leash_mask=None) -> GateDecision:
        prev, proposed = np.asarray(prev, float), np.asarray(proposed, float)
        if fallback:
            return GateDecision(prev.copy(), "fallback", np.ones_like(prev, bool))
        if np.any(~np.isfinite(proposed)):
            return GateDecision(prev.copy(), "reject", np.ones_like(prev, bool))
        allowed = self.max_rate * self.dt * np.clip(capability, self.min_scale, 1.0)
        target = np.clip(proposed, self.lower, self.upper)
        action = prev + np.clip(target - prev, -allowed, allowed)
        if measured is not None and leash_mask is not None:
            gap_new, gap_old = np.abs(action - measured), np.abs(prev - measured)
            widen = leash_mask & (gap_new > self.leash) & (gap_new > gap_old)
            action = np.where(widen, prev, action)
        clamped = np.abs(action - proposed) > 1e-9
        return GateDecision(action, "retime" if clamped.any() else "execute", clamped)


class HealthMonitor:
    def __init__(self, thresholds: dict, torque_limit, physics_dt, window_s=0.1, persistence=3,
                 c_min=0.25, recover_per_s=0.5, severe_track_rad=0.15, severe_hold_s=0.5,
                 leash_rad=0.1, stall_vel=0.05, stall_hold_s=1.0, stall_hold_contact_s=3.0, torque_in_contact=True, joints=6):
        self.th = {k: np.maximum(np.asarray(thresholds[k], float), 1e-9) for k in CHANNELS if k in thresholds}
        self.tau_max = np.asarray(torque_limit, float)
        self.n = max(1, int(round(window_s / physics_dt)))
        self.dt, self.persistence = physics_dt, persistence
        self.buf = np.zeros((self.n, joints))
        self.i = 0
        self.c_min, self.recover = c_min, recover_per_s
        self.severe_track, self.severe_steps = severe_track_rad, int(round(severe_hold_s / physics_dt))
        self.leash, self.stall_vel, self.stall_steps = leash_rad, stall_vel, int(round(stall_hold_s / physics_dt))
        self.stall_steps_contact = int(round(stall_hold_contact_s / physics_dt))
        self.torque_in_contact = torque_in_contact
        self.stall_count = np.zeros(joints, int)
        self.fallback_reason = None
        self.capability = np.ones(joints)
        self.loss = np.zeros(joints)
        self.ratio = {k: np.zeros(joints) for k in self.th}
        self.run = np.zeros(joints, int)
        self.alarm = np.zeros(joints, bool)
        self.severe_count = np.zeros(joints, int)
        self.fallback = False

    def update(self, residuals: dict, tracking_error=None, qvel=None, torque_valid=True):
        self.ratio = {k: np.abs(residuals[k]) / self.th[k] for k in self.th}
        dominant = np.zeros_like(self.ratio["torque"], bool)
        if torque_valid or self.torque_in_contact:
            dominant[np.argmax(self.ratio["torque"])] = True

        torque_ratio = np.where(dominant, self.ratio["torque"], 0.0)
        torque_abs = np.where(dominant, np.abs(residuals["torque"]), 0.0)
        local = np.max([self.ratio["effort"], self.ratio["passive"], torque_ratio], axis=0)
        self.run = np.where(local > 1.0, self.run + 1, 0)
        self.alarm = self.run >= self.persistence
        torque_eq = np.max([np.abs(residuals["effort"]), np.abs(residuals["passive"]), torque_abs], axis=0)
        self.buf[self.i % self.n] = torque_eq
        self.i += 1
        rms = np.sqrt(np.mean(self.buf[:min(self.i, self.n)] ** 2, axis=0))
        self.loss = np.clip(rms / self.tau_max, 0.0, 1.0)
        target = np.where(self.alarm, np.clip(1.0 - self.loss, self.c_min, 1.0), 1.0)
        rising = np.minimum(target, self.capability + self.recover * self.dt)
        self.capability = np.where(target < self.capability, target, rising)
        exhausted = self.capability <= self.c_min + 1e-9
        lagging = np.zeros_like(self.alarm) if tracking_error is None else np.abs(tracking_error) > self.severe_track
        self.severe_count = np.where(self.alarm & exhausted & lagging, self.severe_count + 1, 0)
        if qvel is not None and tracking_error is not None:
            stalled = self.alarm & (np.abs(tracking_error) >= 0.9 * self.leash) & (np.abs(qvel) < self.stall_vel)
            self.stall_count = np.where(stalled, self.stall_count + 1, 0)
        if not self.fallback:  # latched until reset
            if np.any(self.severe_count >= self.severe_steps):
                self.fallback, self.fallback_reason = True, "lost_tracking"
            elif np.any(self.stall_count >= (self.stall_steps_contact if not torque_valid else self.stall_steps)):
                self.fallback, self.fallback_reason = True, "stall"
        return self.capability
