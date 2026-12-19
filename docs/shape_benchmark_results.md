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
