"""Three-panel demo video: the same SO-101 pick-and-place on a healthy arm, a worn arm
with SHAPE, and the same worn arm without SHAPE.

Each panel shows the simulated arm plus a translucent "ghost" of the joint command
actually sent to the motors, so lag is visible: without SHAPE the worn arm trails its
ghost; with SHAPE the gate keeps the command within what the joints can follow, so
the arm stays on its ghost (the policy's own target may be further ahead).
Below each view, per joint: H = long-term health (SHAPE's worst capability estimate so
far) and L = torque load (|actuator torque| / nominal torque limit, smoothed), with a
white line at the safe torque limit (SHAPE's effort allowance: torque to hold the pose
and overcome the measured wear, plus a health-scaled budget for motion). SHAPE enforces
it; without SHAPE it is only computed. Load above the line turns red.
Also shown: tracking error, gate decision and the task outcome.

  MUJOCO_GL=egl python scripts/make_shape_demo.py --condition global_wear --task wide --episode 3
  MUJOCO_GL=egl python scripts/make_shape_demo.py --condition lift_severe --task standard
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shape_benchmark import CONDITIONS, DEFAULT_MODEL, ROOT, SHORT, run_episode  # noqa: E402

W, H, INFO = 640, 480, 190
FPS = 28.57  # one frame per 35 ms policy tick, so the video plays in real time
COL = {"bg": (24, 24, 28), "text": (235, 235, 235), "dim": (150, 150, 150), "ok": (90, 200, 120),
       "warn": (60, 170, 240), "bad": (70, 70, 230), "bar": (60, 60, 66)}
STATUS_COL = {"execute": COL["ok"], "retime": COL["warn"], "reject": COL["bad"], "fallback": COL["bad"]}


class PanelRecorder:
    def __init__(self, title, cam, shape_on, title_col=(235, 235, 235)):
        self.title, self.cam, self.shape_on, self.title_col = title, cam, shape_on, title_col
        self.frames, self.renderer, self.ghost = [], None, None
        self.last = None
        self.worst_cap = np.ones(6)      # long-term health: worst estimate so far, per joint
        self.ever_alarm = np.zeros(6, bool)
        self.load = np.zeros(6)          # smoothed torque load, fraction of nominal limit
        self.tau_nom = None

    def __call__(self, m, d, r, raw, cmd, status, monitor, fault_on, t, allowance=None):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(m, H, W)
            self.ghost = mujoco.MjData(m)
            m.vis.headlight.ambient[:] = 0.45
            m.vis.headlight.diffuse[:] = 0.6
            m.vis.headlight.specular[:] = 0.1
            self.tau_nom = m.actuator_forcerange[r.act, 1].copy() if self.tau_nom is None else self.tau_nom
            self.opt = mujoco.MjvOption()
            self.pert = mujoco.MjvPerturb()
        self.ghost.qpos[:] = d.qpos
        self.ghost.qpos[r.qid] = cmd          # what the motors are told
        mujoco.mj_kinematics(m, self.ghost)
        self.renderer.update_scene(d, camera=self.cam)
        scn = self.renderer.scene
        n0 = scn.ngeom
        mujoco.mjv_addGeoms(m, self.ghost, self.opt, self.pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, scn)
        robot_root = m.body_rootid[r.jaws[0]]
        keep = n0
        for i in range(n0, scn.ngeom):
            g = scn.geoms[i]
            if g.objtype == mujoco.mjtObj.mjOBJ_GEOM and m.body_rootid[m.geom_bodyid[g.objid]] == robot_root:
                g.rgba[:] = (0.35, 0.75, 1.0, 0.28)
                if keep != i:
                    mujoco.mjv_defaultGeom(scn.geoms[keep])
                    scn.geoms[keep] = g
                keep += 1
        scn.ngeom = keep
        img = cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)
        q = d.qpos[r.qid]
        err2 = abs(cmd[1] - q[1])
        lag = np.abs(cmd - q)[:5].max()
        self.worst_cap = np.minimum(self.worst_cap, monitor.capability)
        self.load += 0.25 * (np.abs(d.actuator_force[r.act]) / self.tau_nom - self.load)  # ~0.12 s EMA at 35 ms ticks
        self.ever_alarm |= monitor.alarm
        lim = np.ones(6) if allowance is None else np.asarray(allowance)
        self.limit = lim if not hasattr(self, "limit") else self.limit + 0.25 * (lim - self.limit)
        self.last = dict(img=img, cap=self.worst_cap.copy(), alarm=self.ever_alarm.copy(), load=self.load.copy(),
                         limit=self.limit.copy(), status=status,
                         fault_on=fault_on, t=t, err2=err2, lag=lag, fallback=monitor.fallback)
        self.frames.append(self.draw(**self.last, outcome=None))

    def draw(self, img, cap, alarm, load, limit, status, fault_on, t, err2, lag, fallback, outcome):
        frame = np.full((H + INFO, W, 3), COL["bg"], np.uint8)
        frame[:H] = img
        put = lambda s, xy, c=COL["text"], sc=0.55, th=1: cv2.putText(frame, s, xy, cv2.FONT_HERSHEY_SIMPLEX, sc, c, th, cv2.LINE_AA)
        cv2.rectangle(frame, (0, 0), (W, 34), COL["bg"], -1)
        put(self.title, (12, 23), self.title_col, 0.68, 2)
        put(f"t = {t:4.1f} s", (W - 110, 23), COL["dim"])
        put("blue ghost = command sent to the motors", (12, H - 12), (255, 220, 140), 0.5)
        # per-joint bars: H = long-term health, L = torque load with safe-limit line
        top, bh, bw = H + 30, 92, 18
        put("H = long-term health   L = torque load   line = safe torque limit", (12, H + 20), COL["dim"], 0.45)
        for j in range(6):
            x = 14 + j * 66
            hc = COL["ok"] if cap[j] > 0.95 else COL["warn"] if cap[j] > 0.5 else COL["bad"]
            for k, (val, col) in enumerate(((cap[j], hc), (min(load[j], 1.0), COL["bad"] if load[j] > limit[j] + 0.02 else COL["ok"]))):
                bx = x + k * (bw + 6)
                cv2.rectangle(frame, (bx, top), (bx + bw, top + bh), COL["bar"], -1)
                cv2.rectangle(frame, (bx, top + bh - int(bh * val)), (bx + bw, top + bh), col, -1)
            lx, ly = x + bw + 6, top + bh - int(bh * min(limit[j], 1.0))
            cv2.line(frame, (lx - 3, ly), (lx + bw + 3, ly), (255, 255, 255), 2)
            put("H", (x + 4, top + bh + 15), COL["dim"], 0.4)
            put("L", (x + bw + 10, top + bh + 15), COL["dim"], 0.4)
            put(SHORT[j], (x, top + bh + 33), COL["bad"] if alarm[j] else COL["text"], 0.45)
        sx = 420
        put("tracking error", (sx, top + 8), COL["dim"], 0.5)
        put(f"{lag:4.2f} rad", (sx, top + 40), COL["bad"] if lag > 0.3 else COL["ok"], 0.9, 2)
        put("gate", (sx, top + 72), COL["dim"], 0.5)
        if self.shape_on:
            put(status.upper(), (sx + 50, top + 72), STATUS_COL.get(status, COL["text"]), 0.55, 2)
        else:
            put("off", (sx + 50, top + 72), COL["dim"], 0.5)
        put("SAFE STOP" if fallback else ("fault active" if fault_on else "healthy"), (sx, top + 102),
            COL["bad"] if fallback else COL["warn"] if fault_on else COL["ok"], 0.55, 2 if fallback else 1)
        if outcome is not None:
            ok = outcome.startswith("SUCCESS")
            cv2.rectangle(frame, (W // 2 - 150, H // 2 - 30), (W // 2 + 150, H // 2 + 14), COL["bg"], -1)
            put(outcome, (W // 2 - 140, H // 2), COL["ok"] if ok else COL["bad"], 0.75, 2)
        return frame

    def finish(self, outcome, total):
        tail = self.draw(**self.last, outcome=outcome)
        self.frames.extend([tail] * (total - len(self.frames)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--condition", default="global_wear", choices=list(CONDITIONS))
    p.add_argument("--task", default="wide", choices=["standard", "wide", "round_trip"])
    p.add_argument("--episode", type=int, default=3)
    p.add_argument("--config", type=Path, default=ROOT / "configs/safety_limits_calibrated.yaml")
    p.add_argument("--right-mode", default="aware", choices=["adaptive", "aware", "static"])
    p.add_argument("--out", type=Path, default=ROOT / "results/demo")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = (0.47, -0.31, 0.87)
    cam.distance, cam.azimuth, cam.elevation = 0.68, 120.0, -20.0

    panels, results = [], []
    runs = (("clean", "bypass", "HEALTHY ARM", (120, 210, 140)),
            (args.condition, args.right_mode, "WORN ARM + SHAPE", (240, 200, 120)),
            (args.condition, "bypass", "WORN ARM, NO SHAPE", (120, 120, 240)))
    for cond, mode, title, col in runs:
        rec = PanelRecorder(title, cam, mode != "bypass", col)
        res = run_episode((str(DEFAULT_MODEL), str(args.config), cond, mode, args.episode, False,
                           {"on_tick": rec}, args.task))
        panels.append(rec)
        results.append(res)
    total = max(len(pn.frames) for pn in panels) + int(FPS * 2)
    for pn, res in zip(panels, results):
        if res["success"]:
            outcome = f"SUCCESS in {res['duration_s']:.1f} s"
        elif res["aborted_by_fallback"]:
            outcome = "SAFE STOP"
        else:
            outcome = "TASK FAILED"
        pn.finish(outcome, total)

    name = f"shape_demo3_{args.condition}_{args.task}_ep{args.episode}"
    sep = np.full((H + INFO, 6, 3), 255, np.uint8)
    banner_h = 40
    def compose(i):
        row = np.hstack([panels[0].frames[i], sep, panels[1].frames[i], sep, panels[2].frames[i]])
        banner = np.full((banner_h, row.shape[1], 3), COL["bg"], np.uint8)
        cv2.putText(banner, f"Same pick-and-place, episode {args.episode} ({args.task} task).  Worn arm: {args.condition}.",
                    (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COL["text"], 2, cv2.LINE_AA)
        return np.vstack([banner, row])
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(total):
            cv2.imwrite(f"{tmp}/{i:05d}.jpg", compose(i), [cv2.IMWRITE_JPEG_QUALITY, 92])
        mp4 = args.out / f"{name}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{FPS}", "-i", f"{tmp}/%05d.jpg",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p", str(mp4)], check=True)
        cv2.imwrite(str(args.out / f"{name}_still.png"), compose(min(len(p.frames) for p in panels) // 2))
    summary = {title: {k: res[k] for k in ("success", "duration_s", "worst_lag_pct", "worst_track_rad", "aborted_by_fallback")}
               for (_, _, title, _), res in zip(runs, results)}
    print(mp4, summary)


if __name__ == "__main__":
    main()
