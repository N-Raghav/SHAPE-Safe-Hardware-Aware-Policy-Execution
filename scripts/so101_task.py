"""Headless SO-101 pick-and-place task matching the browser Policy Lab.

Port of external/so101-policy-lab (SO101.xml + so101.ts scene objects +
ScriptedExpert.tsx + verifier.ts) to Python so SHAPE can be benchmarked over
many episodes with fault injection and a healthy reference model. Nothing is
teleported: the cube is moved only by contact physics.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
ARM_DOF = 5
GRIPPER_CLOSED = -0.1
GRIPPER_OPEN = 1.5
HOME = np.array([0.0, -1.2, 1.2, 0.9, -1.5708, GRIPPER_OPEN])
BASE_XY = (0.35, -0.3)
TABLE_TOP_Z = 0.8
CUBE_HALF = 0.015
CUBE_REST_Z = TABLE_TOP_Z + CUBE_HALF
DEFAULT_TARGET = (0.62, -0.25, TABLE_TOP_Z + 0.004)
CUBE_BOX_X = (0.48, 0.51)
CUBE_BOX_Y = (-0.42, -0.38)

HOVER_DZ, GRASP_DZ, LIFT_DZ, LIFT_THRESHOLD = 0.06, -0.006, 0.055, 0.03
# Site z must point down: Euler(pi, 0, 0) as in ScriptedExpert.tsx.
GRASP_DOWN = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])


def sample_cube_xy(i: int):
    """Same LCG as sampleCubeXY() in so101.ts (reproducible episodes)."""
    h1 = ((i * 1103515245 + 12345) & 0x7FFFFFFF) / 0x7FFFFFFF
    h2 = ((i * 1664525 + 1013904223) & 0x7FFFFFFF) / 0x7FFFFFFF
    return CUBE_BOX_X[0] + h1 * (CUBE_BOX_X[1] - CUBE_BOX_X[0]), CUBE_BOX_Y[0] + h2 * (CUBE_BOX_Y[1] - CUBE_BOX_Y[0])


def build_model(model_xml: Path) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(model_xml))
    w = spec.worldbody
    g = w.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_BOX, size=[2, 2, 0.005], pos=[0, 0, -0.005])
    t = w.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.4, 0.4, 0.4], pos=[BASE_XY[0], BASE_XY[1], 0.4],
                   friction=[1.5, 0.3, 0.1], condim=4)
    t.solref = [0.01, 1]; t.solimp = [0.95, 0.99, 0.001, 0.5, 2]
    cube = w.add_body(name="red_cube", pos=[0.5, -0.4, CUBE_REST_Z])
    cube.add_freejoint(name="red_cube_free")
    c = cube.add_geom(name="red_cube_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[CUBE_HALF] * 3, mass=0.02,
                      friction=[2, 0.3, 0.1], condim=4, rgba=[0.92, 0.12, 0.08, 1])
    c.solref = [0.01, 1]; c.solimp = [0.95, 0.99, 0.001, 0.5, 2]
    tgt = w.add_body(name="green_target", pos=list(DEFAULT_TARGET))
    tgt.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 0.05, 0.004], contype=0, conaffinity=0, rgba=[0.12, 0.72, 0.38, 0.6])
    return spec.compile()


@dataclass(frozen=True)
class JointFault:
    joint: int                     # 0-based; 1 == shoulder_lift == '_2'
    force_scale: float = 1.0
    friction_scale: float = 1.0
    damping_scale: float = 1.0
    cooling_scale: float = 1.0     # thermal resistance multiplier (blocked airflow, worn heat path)


@dataclass(frozen=True)
class Faults:
    """Plant degradation applied to the simulated 'real' arm only (any set of joints)."""
    joints: tuple = ()
    onset_s: float = 0.0           # faults switch on at this sim time

    @property
    def active(self):
        return any(f.force_scale != 1.0 or f.friction_scale != 1.0 or f.damping_scale != 1.0 or f.cooling_scale != 1.0
                   for f in self.joints)

    def cooling_scales(self, n=6):
        c = np.ones(n)
        for f in self.joints:
            c[f.joint] *= f.cooling_scale
        return c

    @property
    def faulted(self):
        return sorted({f.joint for f in self.joints})


class Robot:
    """Indices and helpers shared by plant and reference model."""

    def __init__(self, model: mujoco.MjModel):
        self.m = model
        self.jnt = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS]
        self.qid = model.jnt_qposadr[self.jnt]
        self.vid = model.jnt_dofadr[self.jnt]
        self.act = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in JOINTS]
        self.ctrl_lo = model.actuator_ctrlrange[self.act, 0].copy()
        self.ctrl_hi = model.actuator_ctrlrange[self.act, 1].copy()
        self.site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self.cube = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "red_cube")
        self.cube_q = model.jnt_qposadr[model.body_jntadr[self.cube]]
        self.cube_v = model.jnt_dofadr[model.body_jntadr[self.cube]]
        self.target = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "green_target")
        self.jaws = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("gripper", "moving_jaw_so101_v1")]
        gid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)
        self.pocket_fixed = [i for i in map(gid, ["fixed_jaw_box3", "fixed_jaw_box4", "fixed_jaw_box5", "fixed_jaw_box6"]) if i >= 0]
        self.pocket_moving = [i for i in map(gid, ["moving_jaw_box2", "moving_jaw_box3"]) if i >= 0]
        assert min(self.jnt + self.act + [self.site, self.cube, self.target] + self.jaws) >= 0, "model is missing names"
        assert self.pocket_fixed and self.pocket_moving, "pocket geoms not found"

    def apply_faults(self, faults: Faults, nominal: dict):
        for f in faults.joints:
            a, v = self.act[f.joint], self.vid[f.joint]
            self.m.actuator_forcerange[a] = nominal["forcerange"][a] * f.force_scale
            self.m.dof_frictionloss[v] = nominal["frictionloss"][v] * f.friction_scale
            self.m.dof_damping[v] = nominal["damping"][v] * f.damping_scale

    def nominal(self):
        return {"forcerange": self.m.actuator_forcerange.copy(), "frictionloss": self.m.dof_frictionloss.copy(),
                "damping": self.m.dof_damping.copy()}

    def place_cube(self, d, x, y):
        d.qpos[self.cube_q:self.cube_q + 7] = [x, y, CUBE_REST_Z, 1, 0, 0, 0]
        d.qvel[self.cube_v:self.cube_v + 6] = 0

    def cube_pos(self, d):
        return d.xpos[self.cube].copy()

    def cube_yaw(self, d):
        w, x, y, z = d.xquat[self.cube]
        return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

    def site_pos(self, d):
        return d.site_xpos[self.site].copy()

    def pocket(self, d):
        return 0.5 * (d.geom_xpos[self.pocket_fixed].mean(0) + d.geom_xpos[self.pocket_moving].mean(0))

    def grasped(self, d):
        touched = set()
        for i in range(d.ncon):
            b1 = self.m.geom_bodyid[d.contact[i].geom1]
            b2 = self.m.geom_bodyid[d.contact[i].geom2]
            other = b2 if b1 == self.cube else b1 if b2 == self.cube else -1
            if other in self.jaws:
                touched.add(other)
        return len(touched) >= 2


class DLSIK:
    """Weighted damped-least-squares IK on gripperframe (posW 1, rotW 0.5, damping 0.05 as in App.tsx)."""

    def __init__(self, model, robot: Robot, iters=60, pos_w=1.0, rot_w=0.5, damping=0.05):
        self.m, self.r = model, robot
        self.d = mujoco.MjData(model)
        self.iters, self.w = iters, np.r_[np.full(3, pos_w), np.full(3, rot_w)]
        self.lam2 = damping ** 2
        self.jp = np.zeros((3, model.nv)); self.jr = np.zeros((3, model.nv))
        self.cols = robot.vid[:ARM_DOF]

    def solve(self, q_seed, pos, rot=GRASP_DOWN, yaw_free=False, snap_yaw=None):
        """snap_yaw: with yaw_free, turn the gripper to the nearest 90-degree multiple of this
        heading (cube face alignment) instead of leaving yaw free."""
        q = np.array(q_seed[:ARM_DOF], dtype=float)
        lo, hi = self.r.ctrl_lo[:ARM_DOF], self.r.ctrl_hi[:ARM_DOF]
        qa = self.r.qid[:ARM_DOF]
        for _ in range(self.iters):
            self.d.qpos[qa] = q
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_comPos(self.m, self.d)
            R = self.d.site_xmat[self.r.site].reshape(3, 3)
            ep = pos - self.d.site_xpos[self.r.site]
            if yaw_free and snap_yaw is not None:
                h = np.arctan2(R[1, 0], R[0, 0])
                t = snap_yaw + np.round((h - snap_yaw) / (np.pi / 2)) * (np.pi / 2)
                Rt = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1.0]]) @ GRASP_DOWN
                er = 0.5 * (np.cross(R[:, 0], Rt[:, 0]) + np.cross(R[:, 1], Rt[:, 1]) + np.cross(R[:, 2], Rt[:, 2]))
            elif yaw_free:  # only point the gripper down; yaw about vertical is free
                er = np.cross(R[:, 2], rot[:, 2])
            else:
                er = 0.5 * (np.cross(R[:, 0], rot[:, 0]) + np.cross(R[:, 1], rot[:, 1]) + np.cross(R[:, 2], rot[:, 2]))
            e = self.w * np.r_[ep, er]
            if np.linalg.norm(ep) < 2e-4 and np.linalg.norm(er) < 2e-3:
                break
            mujoco.mj_jacSite(self.m, self.d, self.jp, self.jr, self.r.site)
            J = self.w[:, None] * np.vstack([self.jp[:, self.cols], self.jr[:, self.cols]])
            dq = J.T @ np.linalg.solve(J @ J.T + self.lam2 * np.eye(6), e)
            q = np.clip(q + dq, lo, hi)
        return q


class ScriptedExpert:
    """Generator port of ScriptedExpert.tsx. Each `yield` is one policy tick.

    The expert reads the *measured* state (EE, pocket, cube) and outputs a raw
    6-D joint target. It never sees whether SHAPE modified that target, which
    matches the browser where the gate sits after the controllers.

    health (optional): a callable returning SHAPE's per-joint capability (6,).
    When given, the expert becomes capability-aware:
      * move/glide time budgets stretch by 1 / (min arm capability)
      * gripper ramps stretch by 1 / gripper capability, and the grasp check waits
        until the jaws have stopped moving
    It does not fix degraded-gripper grasps: a slow jaw shoves the cube about 13 mm
    out of the pocket before the fixed jaw engages, and grasp-height and pre-offset
    changes did not help (0/64 in a sweep). That needs a different grasp strategy.
    Without health it behaves exactly like ScriptedExpert.tsx.
    """

    MAX_STRETCH = 4.0

    def __init__(self, robot: Robot, ik: DLSIK, data, dt: float, yaw_free=False, health=None, strategy=None):
        self.r, self.ik, self.d, self.dt = robot, ik, data, dt
        self.health = health
        # Recovery strategy knobs (set by the supervisor; empty dict = original behaviour):
        #   grip_preshape: gripper angle (rad) to close to before descending, so a weak or slow
        #                  jaw only travels a few millimetres to the cube
        #   close_ramp_s:  duration of the final gripper close ramp
        #   drop_xy:       place the cube here instead (pre-approved spot nearer the base)
        self.strategy = strategy if strategy is not None else {}
        self.yaw_free = yaw_free
        self.snap_yaw = None
        self.arm = HOME[:ARM_DOF].copy()
        self.grip = GRIPPER_OPEN
        self.ik_target = None
        self.homing = False
        self.metrics = None
        self.log = []

    def command(self):
        if self.ik_target is not None and not self.homing:
            self.arm = self.ik.solve(self.arm, self.ik_target, yaw_free=self.yaw_free, snap_yaw=self.snap_yaw)
        return np.r_[self.arm, np.clip(self.grip, self.r.ctrl_lo[5], self.r.ctrl_hi[5])]

    def _cap(self):
        return np.ones(6) if self.health is None else np.clip(np.asarray(self.health(), float), 1e-3, 1.0)

    def arm_stretch(self):
        return min(self.MAX_STRETCH, 1.0 / self._cap()[:ARM_DOF].min())

    def grip_stretch(self):
        return min(self.MAX_STRETCH, 1.0 / self._cap()[5])

    def ticks(self, seconds):
        for _ in range(max(1, int(round(seconds / self.dt)))):
            yield

    def move_to(self, label, pos, eps=0.012, timeout=2.5):
        self.ik_target = np.array(pos, dtype=float)
        t = 0.0
        while True:
            yield
            t += self.dt
            dist = np.linalg.norm(self.r.site_pos(self.d) - self.ik_target)
            if dist < eps:
                return True
            if t > timeout * self.arm_stretch():
                self.log.append(f"TIMEOUT {label} d={dist:.4f}")
                return False

    def glide_to(self, label, pos, seconds, eps=0.012):
        start = self.ik_target.copy()
        n = max(1, int(round(seconds * self.arm_stretch() / self.dt)))
        for s in range(1, n + 1):
            self.ik_target = start + (np.asarray(pos) - start) * s / n
            yield
        return (yield from self.move_to(label, pos, eps, 0.9))

    def ramp_gripper(self, value, ramp=0.3, settle=0.25):
        start = self.grip
        k = self.grip_stretch()
        n = max(1, int(round(ramp * k / self.dt)))
        for s in range(1, n + 1):
            self.grip = start + (value - start) * s / n
            yield
        yield from self.ticks(settle * k)
        if self.health is not None and k > 1.0:
            # Closed-loop: wait for the jaws to actually stop before trusting contacts.
            still, waited = 0, 0.0
            while still < 4 and waited < 1.5 * k:
                yield
                waited += self.dt
                still = still + 1 if abs(self.d.qvel[self.r.vid[5]]) < 0.05 else 0

    def episode(self, drop_xy=None):
        """One pick-and-place. drop_xy defaults to the green pad position."""
        r, d = self.r, self.d
        self.ik_target, self.homing, self.arm = None, False, self.arm
        cube0 = r.cube_pos(d)
        both = lifted = False
        for attempt in range(3):
            if both and lifted:
                break
            c = r.cube_pos(d)
            self.grip = GRIPPER_OPEN
            self.snap_yaw = r.cube_yaw(d)  # align jaws with cube faces for the grasp
            tgt = np.array([c[0], c[1], c[2] + HOVER_DZ])
            for _ in range(6):
                yield from self.move_to("align", tgt, 0.005, 1.5)
                err = c[:2] - r.pocket(d)[:2]
                if np.hypot(*err) < 0.004:
                    break
                tgt[:2] += err
            grasp_dz = GRASP_DZ
            pre = self.strategy.get("grip_preshape")
            if pre is not None:
                yield from self.ramp_gripper(float(pre), 0.25, 0.15)
            yield from self.move_to("descend", [tgt[0], tgt[1], c[2] + grasp_dz], 0.008, 1.8)
            for _ in range(2):
                err = r.cube_pos(d)[:2] - r.pocket(d)[:2]
                if np.hypot(*err) < 0.004:
                    break
                tgt[:2] += err
                yield from self.move_to("re-center", [tgt[0], tgt[1], c[2] + grasp_dz], 0.006, 1.2)
            yield from self.ticks(0.15)
            yield from self.ramp_gripper(GRIPPER_CLOSED, self.strategy.get("close_ramp_s", 0.3), 0.25)
            hits = 0
            for _ in range(5):
                hits += r.grasped(d)
                yield from self.ticks(0.04)
            both = hits * 2 > 5
            yield from self.move_to("lift", [tgt[0], tgt[1], c[2] + LIFT_DZ])
            lifted = r.cube_pos(d)[2] > cube0[2] + LIFT_THRESHOLD
            if not (both and lifted) and attempt < 2:
                self.log.append(f"regrasp attempt={attempt + 1} both={both} lifted={lifted}")
                self.grip = GRIPPER_OPEN
                yield from self.ticks(0.4)
                c2 = r.cube_pos(d)
                yield from self.move_to("re-hover", [c2[0], c2[1], CUBE_REST_Z + HOVER_DZ], 0.012, 1.5)
                yield from self.ticks(0.3)
        self.snap_yaw = None
        drop = np.array(drop_xy, float) if drop_xy is not None else d.xpos[r.target][:2].copy()
        if self.strategy.get("drop_xy") is not None:      # supervisor moved the drop to a safer spot
            drop = np.array(self.strategy["drop_xy"], float)
        yield from self.move_to("carry", [drop[0], drop[1], cube0[2] + LIFT_DZ], 0.025)
        held = r.cube_pos(d)[2] > cube0[2] + LIFT_THRESHOLD and r.grasped(d)
        yield from self.move_to("pre-place", [drop[0], drop[1], cube0[2] + 0.045], 0.010)
        yield from self.glide_to("place", [drop[0], drop[1], cube0[2] + 0.012], 0.38, 0.010)
        yield from self.ramp_gripper(GRIPPER_OPEN, 0.25, 0.2)
        yield from self.glide_to("retreat", [drop[0], drop[1], cube0[2] + 0.12], 0.3, 0.07)
        yield from self.glide_to("clear", [BASE_XY[0] + 0.13, drop[1], cube0[2] + 0.12], 0.3, 0.07)
        self.homing = True
        for _ in range(20):
            self.arm = self.arm + (HOME[:ARM_DOF] - self.arm) * 0.19
            yield
        yield from self.ticks(0.5)
        fc = r.cube_pos(d)
        placed = np.hypot(*(fc[:2] - drop)) < 0.06 and fc[2] < cube0[2] + 0.02
        sane = bool(np.all(np.isfinite(d.qpos[r.qid])) and np.all(np.abs(d.qpos[r.qid]) < 1e3))
        self.metrics = dict(both_jaws=bool(both), lifted=bool(lifted), held=bool(held), placed=bool(placed),
                            qpos_sane=sane, success=bool(both and lifted and held and placed and sane),
                            place_error_m=float(np.hypot(*(fc[:2] - drop))))
