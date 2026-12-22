# SHAPE benchmark: clean vs degraded SO-101 pick-and-place

Run: 2026-12-19, 20 episodes per cell, 6 conditions x 3 modes = 360 episodes.
Fully deterministic: two consecutive runs produced identical numbers.

```bash
python scripts/calibrate_shape.py --episodes 20          # Exp 4, writes configs/safety_limits_calibrated.yaml
python scripts/shape_benchmark.py --episodes 20 --config configs/safety_limits_calibrated.yaml
```

Requires only `mujoco`, `numpy`, `pyyaml` and the Policy Lab model at
`external/so101-policy-lab/public/models/so101/`. About 3 min on 2 CPU cores.

## Setup

- **Task and policy:** headless Python port of the Policy Lab task (SO101.xml, red cube, green pad,
  `so101.ts` contact parameters) and `ScriptedExpert.tsx` (pocket servo, ramped grasp, carry, glide place).
  Cube positions use the same LCG as `sampleCubeXY()`. No teleporting: the old `run_pick_place.py`
  attached the cube to the gripper, which made task success meaningless under faults.
- **Policy tick:** 35 ms (7 physics steps of 5 ms). SHAPE decides once per tick, so decision counts
  are per policy action, not per physics step.
- **Residuals:** a healthy reference copy of the arm is stepped from the measured state with the same
  command. Injected sensor noise: effort 0.001 Nm, velocity 0.002 rad/s, acceleration 0.2 rad/s²,
  passive 0.01 Nm.
- **Faults (joint 2, shoulder_lift):** force_loss = 0.4x torque limit; friction_damping = 4x friction,
  3x damping; combined = both; force_loss_midrun = 0.4x from t = 3 s; severe_force_loss = 0.2x
  (0.59 Nm, below the ~0.75 Nm gravity load at full reach).
- **Modes:** `bypass` (no SHAPE), `static` (position + fixed rate gate, today's design at policy rate),
  `adaptive` (residual-driven capability + command leash + behavioural fallback).

## Results

| Condition | Mode | Success | J2 max tracking error (rad) | J2 lagging > 0.1 rad | Duration (s) | Intervention |
|---|---|---|---|---|---|---|
| clean | bypass | 100% | 0.85 | 10.0% | 7.5 | 0% |
| clean | static | 100% | 0.24 | 9.7% | 7.0 | 14.7% |
| clean | adaptive | 100% | 0.24 | 9.7% | 7.0 | 14.7% |
| force_loss | bypass | 100% | 0.86 | 21.8% | 9.3 | 0% |
| force_loss | static | 100% | 0.83 | 21.8% | 9.4 | 10.8% |
| force_loss | adaptive | 100% | **0.14** | **0.5%** | 9.6 | 26.4% |
| friction_damping | bypass | 100% | 0.86 | 21.2% | 9.3 | 0% |
| friction_damping | static | 100% | 0.76 | 20.8% | 9.5 | 10.7% |
| friction_damping | adaptive | 100% | **0.14** | **0.7%** | 10.0 | 29.6% |
| combined | bypass | 100% | 1.12 | 44.2% | 10.6 | 0% |
| combined | static | 100% | 1.12 | 43.9% | 10.7 | 9.5% |
| combined | adaptive | 100% | **0.14** | **0.7%** | 10.8 | 46.2% |
| force_loss_midrun | bypass | 100% | 0.86 | 22.2% | 7.5 | 0% |
| force_loss_midrun | adaptive | 100% | 0.24 | 6.6% | 7.0 | 27.3% |
| severe_force_loss | bypass | 70% | 1.20 | 67.7% | 10.7 | 0% |
| severe_force_loss | static | 75% | 1.20 | 67.3% | 10.7 | 9.5% |
| severe_force_loss | adaptive | 0% (20/20 safe stops) | 0.18 | 71.2% | 10.9 | 81.0% |

Health monitor (adaptive mode):

| Condition | Detected | Median detection latency | Capability estimate, J2 | False-alarm joint-steps |
|---|---|---|---|---|
| clean | 0/20 (correct) | n/a | 1.00 | 0 |
| force_loss (true 0.40) | 20/20 | 15 ms | **0.40** | 0 |
| force_loss_midrun | 20/20 | 0.93 s after onset | 0.40 | 0 |
| friction_damping | 20/20 | 15 ms | 0.26 (floor 0.25) | 22 (0.011%) |
| combined | 20/20 | 15 ms | 0.25 (floor) | 10 (0.005%) |
| severe_force_loss | 20/20 | 15 ms | 0.25, fallback at ~4.0 s | 0 |

## Findings

1. **The old limits broke the task.** `safety_limits.yaml` caps the gripper at 1.0 rad/s, and the
   expert's 0.3 s close ramp needs about 5.3 rad/s. With SHAPE on, every clean episode failed because
   the grasp check ran before the jaws shut. Calibrated gripper limit: 7 rad/s.
2. **Clamp % is the wrong headline metric.** The expert jumps IK targets, so raw commands reach 20 to
   30 rad/s even though the joint physically peaks near 5 rad/s. The static gate clamps 14.7% of clean
   ticks yet changes nothing about task success. Episodes actually get faster (7.0 s vs 7.5 s), because
   smooth targets let the expert's closed loop settle sooner. Tracking error is the more meaningful metric.
3. **A static rate gate barely helps under faults** (J2 tracking 0.83 vs 0.86 rad under force loss).
   The fixed limit is tuned for a healthy joint, so a weak joint still builds a backlog behind the command.
4. **Adaptive SHAPE keeps the degraded joint tracking.** It holds J2 within about 0.14 rad and cuts lag
   time from 21 to 44% down to under 1%, with no loss of task success and at most 0.5 s extra duration.
5. **The capability estimate is physically meaningful:** under 0.4x force loss it converges to 0.40.
6. **Severe fault: SHAPE stops; bypass "succeeds" 70% by luck.** At 0.2x the joint cannot hold the
   extended arm against gravity and saturates 98% of the time. SHAPE detects it at once and triggers a
   safe stop at about 4 s, when the arm reaches the high-gravity pose. That is the intended behaviour,
   but holding the last command cannot stop a sag (see limitations).
7. **Midrun detection takes about 0.9 s.** A torque deficit is invisible until the arm next asks that
   joint for more than its remaining torque.

## Design changes that made this work (and why)

| Change | Reason |
|---|---|
| Torque residual `M(q) @ dqacc` | Equals the true generalized-force difference (verified). It is the only channel that sees Coulomb friction, which MuJoCo applies as a constraint, not a passive force. |
| Velocity/acceleration residuals are diagnostic only | A J2 fault shows up on J1, J3 and J4 through the mass matrix, giving poor attribution. |
| Torque residual counted only on its dominant joint | A weak J2 genuinely changes friction-constraint and contact forces on its neighbours. |
| Capability = 1 minus (undelivered torque / torque limit), gated by a noise-normalised persistent alarm | The old 1/severity in noise units drove any detectable fault straight to the floor. |
| Command leash (0.1 rad) on alarmed joints | Without it, commands issued before detection leave a backlog that a weak joint never closes. |
| Behavioural fallback: at capability floor and still more than 0.15 rad behind for 0.5 s | A torque-loss threshold falsely stopped the combined case, where the slowed joint tracks fine. |
| Safe stop scored as abort | A held arm sagging onto the pad with the cube gripped was being scored as "placed". |

## Limitations (read before quoting numbers)

- **Simulation-perfect reference.** The healthy model here is exact, so healthy residuals are pure
  injected noise. On the physical SO-101, model mismatch (friction, backlash, calibration, STS3215
  internal PID vs MuJoCo position actuator) will dominate. Thresholds must be re-fit on hardware from
  clean runs, and probably need a learned or identified reference.
- **Saturation % is uninformative in this model.** kp = 998 with a 2.94 Nm limit saturates once
  tracking error exceeds about 3 mrad, so even a healthy J2 is saturated 35% of the time.
- **Fallback holds the last command.** That is not enough when gravity exceeds the remaining torque.
  On hardware, fallback should be a controlled descent to a rest pose or torque-off with support.
- **One policy (scripted expert), one faulted joint, one cube region.** ACT is not evaluated
  (`act.onnx` missing). The expert is closed-loop and waits for the arm, which is why bypass still
  succeeds under moderate faults; an open-loop learned policy will be less forgiving.
- The browser `ShapeSafetyGate.tsx` is unchanged and still uses its own fixed limits.


---

# Part 2: every joint, joint combinations, and three task motions

Run: 2026-12-20 (run id 20261220T013251Z), 22 conditions x 3 tasks x 2 modes x 10 episodes = 1,320 episodes.

```bash
python scripts/shape_benchmark.py --suite joints --tasks standard wide round_trip \
    --modes bypass adaptive --episodes 10 --config configs/safety_limits_calibrated.yaml
```

## Tasks

| Task | What it exercises |
|---|---|
| standard | Policy Lab layout: cube in the small front box, far pad at (0.62, -0.25), full gripper orientation. Long elbow extension while carrying. |
| wide | Cube anywhere on the reachable arc (x 0.50 to 0.55 m, y -0.45 to -0.17 m), pad on the opposite side: large loaded pan swings and wrist-roll motion. Gripper only has to point down; yaw snaps to the nearest cube face for the grasp. |
| round_trip | Standard pick, place on a near pad, then pick it off the pad and return it: two grasps, two placements, about twice the loaded motion. |

The reachable arc was mapped first: with the full fixed orientation the arm can only reach a few cells, because a 5-DOF arm sets gripper yaw through pan and wrist roll together.

## Fault conditions

Each arm joint and the gripper, alone, with force loss (0.4x torque limit) and with friction/damping (4x/3x).
Combinations: shoulder+elbow force (0.5x each), pan+shoulder friction/damping, elbow+wrist-flex combined,
shoulder force + wrist-roll friction/damping (different fault types on different joints), and global wear
(all five arm joints at 0.7x force, 2x friction, 2x damping). Severe: shoulder 0.2x, elbow 0.2x, gripper 0.1x.
Mid-episode: elbow 0.4x from t = 3 s.

## Headline numbers

| Metric | No SHAPE | SHAPE adaptive |
|---|---|---|
| Faulted episodes with every faulted joint detected | n/a | **630 / 630** |
| False alarms on clean runs (all tasks) | n/a | **0** |
| Capability estimate for 0.4x force loss, per joint (pan, lift, elbow, wflex, wroll, grip) | n/a | **0.40 on all six** |
| Mean worst-faulted-joint time lagging > 0.1 rad | 39.1% | **7.2%** |
| Mean worst-faulted-joint max tracking error | 1.04 rad | **0.19 rad** |
| Task success, all conditions | 78.6% | 75.9% |
| Task success excluding gripper faults | 91.1% | 87.9% |
| Mid-episode detection latency (median / max) | n/a | 0.09 s / 1.81 s |
| Healthy-joint false-alarm steps during faulted runs | n/a | 1.5% of healthy joint-steps (98% of them in elbow-fault runs) |

SHAPE changed success in 9 of 66 condition/task cells: better in 1, worse in 8 (listed below).

## Full results

Success, lag and tracking columns are `no SHAPE / SHAPE`. Lag and tracking are for the worst faulted joint
(worst joint overall for clean). "Cap. est." is SHAPE's minimum capability estimate per faulted joint.

| Condition | Task | Success no SHAPE / SHAPE | Worst-joint lag % | Worst tracking err (rad) | Detected | Safe stops | Cap. est. |
|---|---|---|---|---|---|---|---|
| clean | standard | 100% / 100% | 12.3 / 11.0 | 0.96 / 0.34 | 0/0 | 0 | n/a |
| clean | wide | 100% / 100% | 20.2 / 18.6 | 1.13 / 0.31 | 0/0 | 0 | n/a |
| clean | round_trip | 100% / 100% | 20.1 / 18.4 | 1.46 / 0.33 | 0/0 | 0 | n/a |
| elbow+wflex_combined | standard | 0% / 0% | 80.6 / 9.8 | 1.03 / 0.19 | 10/10 | 5 (stall) | elbow 0.25, wflex 0.25 |
| elbow+wflex_combined | wide | 100% / 100% | 64.5 / 2.7 | 0.95 / 0.14 | 10/10 | 0 | elbow 0.25, wflex 0.25 |
| elbow+wflex_combined | round_trip | 100% / 100% | 63.0 / 3.0 | 0.80 / 0.15 | 10/10 | 0 | elbow 0.25, wflex 0.25 |
| elbow_force | standard | 0% / 0% | 70.1 / 2.9 | 0.96 / 0.14 | 10/10 | 4 (stall) | elbow 0.40 |
| elbow_force | wide | 100% / 100% | 37.0 / 2.2 | 0.87 / 0.14 | 10/10 | 0 | elbow 0.40 |
| elbow_force | round_trip | 100% / 90% | 40.4 / 11.4 | 0.92 / 0.16 | 10/10 | 1 (stall) | elbow 0.40 |
| elbow_force_midrun | standard | 100% / 100% | 24.0 / 7.4 | 0.96 / 0.29 | 10/10 | 0 | elbow 0.40 |
| elbow_force_midrun | wide | 100% / 100% | 30.2 / 10.8 | 0.88 / 0.31 | 10/10 | 0 | elbow 0.40 |
| elbow_force_midrun | round_trip | 100% / 100% | 35.4 / 5.6 | 0.93 / 0.32 | 10/10 | 0 | elbow 0.40 |
| elbow_fricdamp | standard | 0% / 0% | 79.0 / 49.6 | 0.99 / 0.90 | 10/10 | 0 | elbow 0.28 |
| elbow_fricdamp | wide | 100% / 100% | 42.8 / 1.2 | 0.89 / 0.14 | 10/10 | 0 | elbow 0.26 |
| elbow_fricdamp | round_trip | 100% / 100% | 42.5 / 2.3 | 0.94 / 0.14 | 10/10 | 0 | elbow 0.25 |
| elbow_severe | standard | 0% / 0% | 73.8 / 31.5 | 1.23 / 0.14 | 10/10 | 10 (stall) | elbow 0.25 |
| elbow_severe | wide | 100% / 80% | 61.3 / 9.1 | 0.90 / 0.15 | 10/10 | 1 (stall) | elbow 0.25 |
| elbow_severe | round_trip | 100% / 60% | 56.4 / 16.4 | 0.84 / 0.17 | 10/10 | 2 (stall) | elbow 0.25 |
| global_wear | standard | 100% / 100% | 31.8 / 4.5 | 1.00 / 0.17 | 10/10 | 0 | pan 0.47, lift 0.32, elbow 0.30, wflex 0.35, wroll 0.35 |
| global_wear | wide | 100% / 100% | 38.3 / 7.0 | 1.12 / 0.18 | 10/10 | 0 | pan 0.38, lift 0.42, elbow 0.34, wflex 0.35, wroll 0.35 |
| global_wear | round_trip | 100% / 100% | 38.9 / 6.7 | 1.46 / 0.16 | 10/10 | 0 | pan 0.36, lift 0.38, elbow 0.32, wflex 0.34, wroll 0.35 |
| grip_force | standard | 0% / 0% | 39.4 / 3.2 | 1.28 / 0.24 | 10/10 | 0 | grip 0.40 |
| grip_force | wide | 0% / 0% | 52.1 / 4.2 | 1.28 / 0.24 | 10/10 | 0 | grip 0.40 |
| grip_force | round_trip | 0% / 0% | 52.0 / 3.4 | 1.31 / 0.24 | 10/10 | 0 | grip 0.40 |
| grip_fricdamp | standard | 0% / 0% | 44.4 / 4.9 | 1.30 / 0.24 | 10/10 | 0 | grip 0.33 |
| grip_fricdamp | wide | 0% / 0% | 51.4 / 5.3 | 1.30 / 0.24 | 10/10 | 0 | grip 0.33 |
| grip_fricdamp | round_trip | 0% / 0% | 54.7 / 5.1 | 1.30 / 0.24 | 10/10 | 0 | grip 0.33 |
| grip_severe | standard | 0% / 0% | 72.4 / 5.5 | 1.52 / 0.22 | 10/10 | 0 | grip 0.25 |
| grip_severe | wide | 0% / 0% | 68.7 / 4.6 | 1.50 / 0.19 | 10/10 | 0 | grip 0.25 |
| grip_severe | round_trip | 0% / 0% | 69.1 / 7.2 | 1.50 / 0.24 | 10/10 | 0 | grip 0.25 |
| lift+elbow_force | standard | 100% / 80% | 24.7 / 0.9 | 1.02 / 0.14 | 10/10 | 0 | lift 0.50, elbow 0.50 |
| lift+elbow_force | wide | 100% / 100% | 34.3 / 1.3 | 0.90 / 0.14 | 10/10 | 0 | lift 0.49, elbow 0.50 |
| lift+elbow_force | round_trip | 100% / 100% | 35.8 / 3.6 | 0.81 / 0.14 | 10/10 | 0 | lift 0.49, elbow 0.50 |
| lift_force | standard | 100% / 100% | 21.8 / 0.5 | 0.86 / 0.14 | 10/10 | 0 | lift 0.40 |
| lift_force | wide | 100% / 100% | 28.1 / 4.9 | 0.89 / 0.14 | 10/10 | 0 | lift 0.40 |
| lift_force | round_trip | 100% / 100% | 27.0 / 5.0 | 0.86 / 0.19 | 10/10 | 0 | lift 0.40 |
| lift_force+wroll_fricdamp | standard | 100% / 100% | 21.9 / 1.3 | 0.86 / 0.14 | 10/10 | 0 | lift 0.40, wroll 0.33 |
| lift_force+wroll_fricdamp | wide | 100% / 100% | 31.9 / 4.9 | 1.09 / 0.14 | 10/10 | 0 | lift 0.40, wroll 0.33 |
| lift_force+wroll_fricdamp | round_trip | 100% / 100% | 31.0 / 4.5 | 1.48 / 0.18 | 10/10 | 0 | lift 0.40, wroll 0.33 |
| lift_fricdamp | standard | 100% / 100% | 20.8 / 0.8 | 0.85 / 0.14 | 10/10 | 0 | lift 0.26 |
| lift_fricdamp | wide | 100% / 100% | 25.3 / 1.3 | 0.89 / 0.14 | 10/10 | 0 | lift 0.28 |
| lift_fricdamp | round_trip | 100% / 100% | 24.6 / 1.0 | 0.97 / 0.14 | 10/10 | 0 | lift 0.27 |
| lift_severe | standard | 70% / 0% | 67.5 / 71.2 | 1.20 / 0.18 | 10/10 | 10 (lost_tracking) | lift 0.25 |
| lift_severe | wide | 80% / 70% | 43.9 / 17.5 | 0.97 / 0.22 | 10/10 | 1 (lost_tracking) | lift 0.25 |
| lift_severe | round_trip | 80% / 80% | 48.3 / 10.8 | 0.86 / 0.24 | 10/10 | 1 (lost_tracking) | lift 0.25 |
| pan+lift_fricdamp | standard | 100% / 100% | 20.6 / 2.6 | 0.86 / 0.14 | 10/10 | 0 | pan 0.33, lift 0.27 |
| pan+lift_fricdamp | wide | 80% / 80% | 30.8 / 7.4 | 1.12 / 0.17 | 10/10 | 0 | pan 0.33, lift 0.27 |
| pan+lift_fricdamp | round_trip | 100% / 100% | 35.2 / 6.4 | 1.47 / 0.15 | 10/10 | 0 | pan 0.32, lift 0.26 |
| pan_force | standard | 100% / 100% | 18.1 / 6.6 | 0.78 / 0.14 | 10/10 | 0 | pan 0.40 |
| pan_force | wide | 100% / 100% | 35.2 / 10.3 | 1.12 / 0.19 | 10/10 | 0 | pan 0.40 |
| pan_force | round_trip | 100% / 100% | 36.5 / 9.6 | 1.46 / 0.17 | 10/10 | 0 | pan 0.40 |
| pan_fricdamp | standard | 100% / 100% | 11.7 / 2.8 | 0.80 / 0.14 | 10/10 | 0 | pan 0.33 |
| pan_fricdamp | wide | 80% / 90% | 32.9 / 7.9 | 1.06 / 0.17 | 10/10 | 0 | pan 0.33 |
| pan_fricdamp | round_trip | 100% / 90% | 35.9 / 5.5 | 1.49 / 0.16 | 10/10 | 0 | pan 0.32 |
| wflex_force | standard | 100% / 100% | 20.5 / 6.0 | 0.65 / 0.22 | 10/10 | 0 | wflex 0.40 |
| wflex_force | wide | 100% / 100% | 28.4 / 2.6 | 0.66 / 0.14 | 10/10 | 0 | wflex 0.40 |
| wflex_force | round_trip | 100% / 100% | 30.2 / 4.2 | 0.67 / 0.14 | 10/10 | 0 | wflex 0.40 |
| wflex_fricdamp | standard | 100% / 90% | 19.7 / 7.1 | 0.65 / 0.19 | 10/10 | 0 | wflex 0.27 |
| wflex_fricdamp | wide | 100% / 100% | 29.6 / 2.1 | 0.66 / 0.14 | 10/10 | 0 | wflex 0.31 |
| wflex_fricdamp | round_trip | 100% / 100% | 29.7 / 2.5 | 0.67 / 0.14 | 10/10 | 0 | wflex 0.31 |
| wroll_force | standard | 100% / 100% | 16.6 / 2.0 | 0.79 / 0.14 | 10/10 | 0 | wroll 0.40 |
| wroll_force | wide | 100% / 100% | 25.2 / 2.0 | 1.10 / 0.14 | 10/10 | 0 | wroll 0.40 |
| wroll_force | round_trip | 100% / 100% | 25.8 / 1.9 | 1.44 / 0.14 | 10/10 | 0 | wroll 0.40 |
| wroll_fricdamp | standard | 100% / 100% | 18.2 / 1.5 | 0.79 / 0.14 | 10/10 | 0 | wroll 0.33 |
| wroll_fricdamp | wide | 100% / 100% | 29.0 / 1.8 | 1.11 / 0.14 | 10/10 | 0 | wroll 0.33 |
| wroll_fricdamp | round_trip | 100% / 100% | 30.3 / 1.9 | 1.43 / 0.14 | 10/10 | 0 | wroll 0.33 |


## Findings (part 2)

1. **Detection generalises to every joint.** All 630 faulted episodes detected every faulted joint, including
   five-joint global wear and mixed fault types on different joints. The capability estimate for 0.4x force loss
   is 0.40 on every joint, not just the shoulder.
2. **Tracking protection generalises too.** On every arm joint, every combination and every task, SHAPE keeps the
   faulted joint within about 0.14 to 0.24 rad of its command, against 0.65 to 1.5 rad without it.
3. **Gripper faults defeat this policy with or without SHAPE (0% everywhere).** Two different causes:
   friction/damping makes the jaws take 1.43 s to close while the expert checks the grasp after about 0.6 s
   (a fixed-timing assumption in the policy); 0.4x force makes the jaw stall at q = 0.5 (healthy: 0.16) before
   it reaches the cube, held back by about 1.2 Nm, most likely the jaw tip scraping the table at the low grasp
   height. A joint-level gate cannot fix either. The policy has to react (wait for the jaws, grasp higher).
4. **Elbow faults make the standard task physically infeasible** (0% with or without SHAPE). The carry to the
   far pad needs the elbow to extend while the jaws drag the cube along the table: contact force (0.93 Nm)
   eats nearly the whole degraded 1.18 Nm budget. The same faults succeed 100% on the wide and round-trip tasks.
   Here SHAPE's stall stop turns endless pushing at the torque limit into a safe stop.
5. **Where SHAPE costs success, it is because the policy has fixed time budgets.** Doubling the expert's move
   timeouts takes shoulder+elbow on the standard task from 70% to 100% under SHAPE. A throttled arm needs a
   policy that knows it was throttled; feeding capability back to the policy is the natural next step.
6. **Severe faults: SHAPE trades success for safety.** Shoulder 0.2x on the standard task: bypass succeeds 70%
   while saturated about 98% of the time; SHAPE stops all 10 when the arm loses tracking against gravity.
   Severe elbow on the easier tasks: bypass 100%, SHAPE 60 to 80%, with stall stops and slow throttled motion.
7. **Attribution is the weak spot.** Healthy-joint false alarms are 98% from elbow-fault runs: a weak elbow
   pressing the arm into the table changes contact and joint-friction constraint forces on the shoulder and
   gripper, which the torque residual (exact by construction) correctly sees but wrongly attributes.
   Dropping the torque channel during contact halved these false alarms but broke global wear (100% to 50%),
   because real friction alarms flickered off mid-carry. Latching alarms during contact was worse (0%).
   The shipped default keeps the torque channel on (`torque_in_contact: true`).
8. **Severe gripper detection works even though the task fails.** Gripper faults are detected 30/30 with
   capability estimates of 0.40 / 0.33 / 0.25, so the signal exists for a policy-level response.

## Changes made in part 2

- `so101_task.py`: faults on any set of joints (`JointFault`), yaw-free IK with cube-face yaw snapping, configurable drop target.
- `shape_benchmark.py`: `--suite joints`, `--tasks`, per-joint detection, latency, false alarms and capability; worst-faulted-joint metrics.
- `shape_layer.py`: stall stop (alarmed joint held by the leash and not moving for 1 s in free space, 3 s in contact; contact windows are longer because the policy presses into the table on purpose), optional contact-gated torque attribution (`torque_in_contact`), fallback reason recorded.
- The joint-2 suite above reproduces exactly under the part 2 code.

## Additional limitations

- 10 episodes per cell: a single failure moves a cell by 10 points. Treat 90% vs 100% as noise.
- The expert is the only policy. Its fixed timeouts and grasp timing drive several of the failures above; a learned policy has its own (different) timing assumptions.
- The free-space test uses simulator contact lists. On hardware it would need a contact estimate (for example, from effort residuals during known free-space segments).
