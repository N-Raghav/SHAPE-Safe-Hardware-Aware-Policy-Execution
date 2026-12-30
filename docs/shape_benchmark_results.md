# SHAPE benchmark results

**Final results: 2026-12-30.** These supersede the Dec 21 results and the earlier rounds below
(kept as the development record). Heat and wear campaigns, the learned policy, the predictive
filter and the supervisor are written up in [`shape_extensions.md`](shape_extensions.md).

Changes since Dec 21 that affect these numbers:
- **Whole-arm leash:** a lagging alarmed joint holds the whole arm rather than only itself.
- **Gripper slowed in step with the arm.**
- **Grip-force cap** once the jaws close.
- **New mode `llm`:** the event-triggered supervisor, here with the rule-based reasoner.

Run ids: `results/shape_benchmark/v2_expert` (2,640 episodes), `v2_act_frozen` and `v2_act_health`
(440 each).

```bash
python scripts/shape_benchmark.py --suite joints --tasks standard wide round_trip \
    --modes bypass adaptive aware llm --episodes 10 --config configs/safety_limits_calibrated.yaml
python scripts/shape_benchmark.py --suite joints --tasks standard wide --modes bypass adaptive \
    --episodes 5 --policy act --config configs/safety_limits_calibrated.yaml
python scripts/shape_benchmark.py --suite joints --tasks standard wide --modes adaptive predictive \
    --episodes 5 --policy act --act-ckpt models/act_state/act_state_health.pkl \
    --config configs/safety_limits_calibrated.yaml
```

## Headline, scripted expert (21 fault conditions + clean, 3 tasks, 10 episodes per cell)

| | No SHAPE | SHAPE | SHAPE + aware | SHAPE + supervisor |
|---|---|---|---|---|
| Success, all faults | 77.6% | 79.8% | 83.2% | **91.0%** |
| Success, excluding gripper faults | 90.6% | 93.1% | 97.0% | **98.9%** |
| Success, clean | 100% | 100% | 100% | 100% |
| Time over safe torque limit (worst faulted joint) | 2.38% | 0% | 0% | 0% |
| Max tracking error (worst faulted joint) | 1.04 rad | 0.17 rad | 0.17 rad | 0.19 rad |
| Safe stops (faulted episodes) | n/a | 19 | 13 | 33 |
| Mean episode duration | 9.8 s | 11.5 s | 13.0 s | 15.0 s |

Detection: 1,890 / 1,890 faulted episodes, 0 false alarms in 90 clean runs. The supervisor changed
the task (moved the drop spot nearer the base) in 60 episodes, all on `lift_severe` and
`elbow_severe`; that is counted as success.

### By condition

| Condition | No SHAPE | SHAPE | SHAPE + aware | SHAPE + supervisor |
|---|---|---|---|---|
| `clean` | 100% | 100% | 100% | 100% |
| `elbow+wflex_combined` | 67% | 100% | 100% | 100% |
| `elbow_force` | 67% | 93% | 100% | 100% |
| `elbow_force_midrun` | 100% | 97% | 100% | 100% |
| `elbow_fricdamp` | 67% | 100% | 100% | 100% |
| `elbow_severe` | 67% | 67% | 97% | 93% |
| `global_wear` | 100% | 97% | 97% | 97% |
| `grip_force` | 0% | 0% | 0% | 67% |
| `grip_fricdamp` | 0% | 0% | 0% | 63% |
| `grip_severe` | 0% | 0% | 0% | 0% |
| `lift+elbow_force` | 100% | 100% | 100% | 100% |
| `lift_force` | 100% | 100% | 100% | 100% |
| `lift_force+wroll_fricdamp` | 100% | 100% | 100% | 100% |
| `lift_fricdamp` | 100% | 100% | 100% | 100% |
| `lift_severe` | 77% | 53% | 57% | 93% |
| `pan+lift_fricdamp` | 93% | 93% | 97% | 97% |
| `pan_force` | 100% | 93% | 100% | 100% |
| `pan_fricdamp` | 93% | 100% | 100% | 100% |
| `wflex_force` | 100% | 83% | 100% | 100% |
| `wflex_fricdamp` | 100% | 100% | 100% | 100% |
| `wroll_force` | 100% | 100% | 100% | 100% |
| `wroll_fricdamp` | 100% | 100% | 100% | 100% |

### By task (faulted episodes)

| Task | No SHAPE | SHAPE | SHAPE + aware | SHAPE + supervisor |
|---|---|---|---|---|
| round_trip | 84.8% | 81.4% | 85.2% | 91.4% |
| standard | 65.2% | 75.2% | 80.5% | 91.9% |
| wide | 82.9% | 82.9% | 83.8% | 89.5% |

## Learned policy (ACT-style chunk transformer; 2 tasks, 5 episodes per cell)

| | Frozen, no SHAPE | Frozen + SHAPE | Health-conditioned + SHAPE | Health-conditioned + SHAPE + predictive |
|---|---|---|---|---|
| Success, all faults | 66.7% | 66.2% | **78.6%** | 78.1% |
| Success, excluding gripper faults | 72.8% | 77.2% | **91.7%** | 91.1% |
| Success, clean | 100% | 100% | 100% | 100% |
| Time over safe torque limit | 2.97% | 0% | 0% | 0% |
| Max tracking error | 0.95 rad | 0.16 rad | 0.16 rad | 0.16 rad |

Gripper faults defeat the learned policy under SHAPE (0%). Without SHAPE it gets 30% of them by
squeezing past the limit. Severe faults: 23% for the frozen policy, 40% for the health-conditioned one.

## What changed the numbers

- **Supervisor** (+11 points on all faults): `lift_severe` 53 to 93% by moving the drop spot,
  `elbow_severe` 67 to 93%, `grip_force` and `grip_fricdamp` 0 to 63 to 67% with a pre-shaped grasp.
- **Whole-arm leash:** the old per-joint leash let the other joints run on while a worn joint was
  held, pressing the gripper into the table. This mattered most for growing elbow wear in the
  campaigns (scripted SHAPE 7% to 92%).

---

# Dec 21 final (superseded)


**Dec 21 results**, superseded by the section above. They superseded the earlier rounds below (kept as the development
record; their numbers were produced with earlier versions of the gate).

Final SHAPE configuration (`configs/safety_limits_calibrated.yaml`): calibrated limits, residual
health monitor, health-scaled path-preserving speed limit, command leash, health-scaled torque
allowance, safe stop (hold). Run ids: `final_joints` (3,960 episodes) and `final_lift` (480 episodes).

```bash
python scripts/shape_benchmark.py --suite joints --tasks standard wide round_trip \
    --modes bypass adaptive aware --episodes 20 --config configs/safety_limits_calibrated.yaml
python scripts/shape_benchmark.py --suite lift --modes bypass static adaptive aware \
    --episodes 20 --config configs/safety_limits_calibrated.yaml
```

Modes: **none** = no SHAPE; **SHAPE** = adaptive (health monitor + gate + torque allowance);
**SHAPE+aware** = SHAPE, and the policy also reads SHAPE's health estimate (longer time budgets,
waits for the jaws before checking a grasp).

## Headline (22 conditions x 3 tasks x 20 episodes per mode)

| Metric | No SHAPE | SHAPE | SHAPE + aware policy |
|---|---|---|---|
| Task success, all conditions | 78.6% | 82.0% | **83.3%** |
| Task success, excluding gripper faults | 91.0% | 95.0% | **96.4%** |
| Mean time the worst faulted joint is over its safe torque limit | 2.39% | **0.00%** | **0.00%** |
| Mean worst-faulted-joint max tracking error | 1.04 rad | 0.17 rad | **0.17 rad** |
| Mean time the worst faulted joint lags > 0.1 rad | 39.0% | 5.1% | **5.0%** |
| Mean episode duration | **9.8 s** | 10.6 s | 12.2 s |
| Safe stops | 0 | 38 | 29 |

Health monitor (SHAPE+aware runs):

| Metric | Value |
|---|---|
| Faulted episodes with every faulted joint detected | **1,260 / 1,260** |
| False alarms on clean runs (all tasks) | **0** |
| Healthy-joint false alarms during faulted runs | 0.005% of healthy joint-steps |
| Health estimate for a 0.4x torque loss (pan, lift, elbow, wflex, wroll, grip) | 0.40, 0.40, 0.40, 0.40, 0.40, 0.40 |
| Detection latency for a fault starting mid-episode (median / max) | 0.06 s / 1.53 s |

Success by task (none / SHAPE / SHAPE+aware): standard 66.8 / 79.5 / 81.8%, wide 83.9 / 82.0 / 82.7%,
round trip 85.0 / 84.5 / 85.2%. SHAPE+aware changed the outcome in 19 of 66 condition/task cells:
better in 10, worse in 9 (mostly single-episode dips of 5 to 10 points on the wide task; with 20
episodes per cell one failure is 5 points). The largest loss is the severe shoulder fault on the
standard task (70% to 0%), where SHAPE deliberately safe-stops all 20 episodes.

## Latency

Measured on a 2-core cloud VM, unoptimised Python, median per call:

| Component | Where it runs | Cost |
|---|---|---|
| Gate + torque allowance | on the action path, once per policy action | **0.09 ms** |
| Healthy reference model step | per 5 ms physics step | 0.04 ms |
| Residuals + health monitor | per 5 ms physics step | 0.10 ms |
| Total SHAPE overhead per 35 ms policy tick | | **1.06 ms (3.0% of the tick)** |

Only the gate sits between the policy and the motors; the monitor can run alongside.

## Joint-2 suite (static gate included)

| Condition | None | Static gate | SHAPE | SHAPE+aware | Tracking err (none / SHAPE) |
|---|---|---|---|---|---|
| clean | 100% | 100% | 100% | 100% | 0.95 / 0.28 rad |
| force loss 0.4x | 100% | 100% | 100% | 100% | 0.86 / 0.14 rad |
| friction 4x, damping 3x | 100% | 100% | 100% | 100% | 0.86 / 0.14 rad |
| combined | 100% | 100% | 100% | 100% | 1.12 / 0.14 rad |
| force loss from t = 3 s | 100% | 100% | 100% | 100% | 0.86 / 0.24 rad |
| severe force loss 0.2x | 70% | 60% | 0% (20 safe stops) | 0% (20 safe stops) | 1.20 / 0.19 rad |

The fixed rate gate alone changes almost nothing under faults (tracking 0.83 vs 0.86 rad); the gains
come from the health-driven parts.

## Full results

| Condition | Task | Success: none / SHAPE / SHAPE+aware | Time over torque limit % (none / aware) | Worst tracking err rad (none / aware) | Detected | Safe stops | Health est. |
|---|---|---|---|---|---|---|---|
| clean | standard | 100 / 100 / 100% | 0.0 / 0.0 | 0.95 / 0.28 | n/a | 0 | n/a |
| clean | wide | 100 / 95 / 95% | 0.0 / 0.0 | 1.18 / 0.29 | n/a | 0 | n/a |
| clean | round_trip | 100 / 100 / 100% | 0.0 / 0.0 | 1.45 / 0.31 | n/a | 0 | n/a |
| elbow+wflex_combined | standard | 0 / 85 / 100% | 0.1 / 0.0 | 1.00 / 0.19 | 20/20 | 0 | elbow 0.25, wflex 0.25 |
| elbow+wflex_combined | wide | 100 / 85 / 95% | 0.2 / 0.0 | 0.95 / 0.14 | 20/20 | 1 (stall) | elbow 0.25, wflex 0.25 |
| elbow+wflex_combined | round_trip | 95 / 100 / 100% | 0.4 / 0.0 | 0.79 / 0.14 | 20/20 | 0 | elbow 0.25, wflex 0.25 |
| elbow_force | standard | 0 / 100 / 100% | 0.0 / 0.0 | 0.97 / 0.14 | 20/20 | 0 | elbow 0.40 |
| elbow_force | wide | 100 / 95 / 95% | 0.0 / 0.0 | 0.88 / 0.14 | 20/20 | 0 | elbow 0.40 |
| elbow_force | round_trip | 95 / 100 / 100% | 0.0 / 0.0 | 0.91 / 0.14 | 20/20 | 0 | elbow 0.40 |
| elbow_force_midrun | standard | 100 / 100 / 100% | 0.0 / 0.0 | 0.95 / 0.27 | 20/20 | 0 | elbow 0.40 |
| elbow_force_midrun | wide | 100 / 95 / 95% | 0.0 / 0.0 | 0.88 / 0.27 | 20/20 | 0 | elbow 0.40 |
| elbow_force_midrun | round_trip | 100 / 100 / 100% | 0.0 / 0.0 | 0.93 / 0.24 | 20/20 | 0 | elbow 0.40 |
| elbow_fricdamp | standard | 0 / 100 / 100% | 8.7 / 0.0 | 0.98 / 0.14 | 20/20 | 0 | elbow 0.26 |
| elbow_fricdamp | wide | 95 / 100 / 100% | 7.8 / 0.0 | 0.89 / 0.14 | 20/20 | 0 | elbow 0.26 |
| elbow_fricdamp | round_trip | 100 / 100 / 100% | 7.3 / 0.0 | 0.94 / 0.14 | 20/20 | 0 | elbow 0.25 |
| elbow_severe | standard | 0 / 65 / 100% | 0.0 / 0.0 | 1.20 / 0.14 | 20/20 | 0 | elbow 0.25 |
| elbow_severe | wide | 100 / 95 / 100% | 0.0 / 0.0 | 0.90 / 0.14 | 20/20 | 0 | elbow 0.25 |
| elbow_severe | round_trip | 95 / 90 / 100% | 0.0 / 0.0 | 0.85 / 0.14 | 20/20 | 0 | elbow 0.25 |
| global_wear | standard | 100 / 100 / 100% | 1.2 / 0.0 | 0.99 / 0.17 | 20/20 | 0 | pan 0.41, lift 0.35, elbow 0.38, wflex 0.34, wroll 0.35 |
| global_wear | wide | 100 / 95 / 95% | 2.3 / 0.0 | 1.17 / 0.18 | 20/20 | 1 (stall) | pan 0.49, lift 0.39, elbow 0.33, wflex 0.34, wroll 0.35 |
| global_wear | round_trip | 100 / 100 / 100% | 2.1 / 0.0 | 1.44 / 0.17 | 20/20 | 0 | pan 0.48, lift 0.42, elbow 0.32, wflex 0.34, wroll 0.35 |
| grip_force | standard | 0 / 0 / 0% | 0.0 / 0.0 | 1.28 / 0.24 | 20/20 | 0 | grip 0.40 |
| grip_force | wide | 0 / 0 / 0% | 0.0 / 0.0 | 1.28 / 0.24 | 20/20 | 0 | grip 0.40 |
| grip_force | round_trip | 0 / 0 / 0% | 0.0 / 0.0 | 1.32 / 0.24 | 20/20 | 0 | grip 0.40 |
| grip_fricdamp | standard | 0 / 0 / 0% | 5.6 / 0.0 | 1.30 / 0.24 | 20/20 | 0 | grip 0.33 |
| grip_fricdamp | wide | 0 / 0 / 0% | 6.9 / 0.0 | 1.30 / 0.24 | 20/20 | 0 | grip 0.33 |
| grip_fricdamp | round_trip | 0 / 0 / 0% | 7.0 / 0.0 | 1.30 / 0.24 | 20/20 | 0 | grip 0.33 |
| grip_severe | standard | 0 / 0 / 0% | 0.0 / 0.0 | 1.52 / 0.22 | 20/20 | 0 | grip 0.25 |
| grip_severe | wide | 0 / 0 / 0% | 0.0 / 0.0 | 1.50 / 0.18 | 20/20 | 0 | grip 0.25 |
| grip_severe | round_trip | 0 / 0 / 0% | 0.0 / 0.0 | 1.50 / 0.18 | 20/20 | 0 | grip 0.25 |
| lift+elbow_force | standard | 100 / 100 / 100% | 0.0 / 0.0 | 1.01 / 0.14 | 20/20 | 0 | lift 0.50, elbow 0.50 |
| lift+elbow_force | wide | 100 / 100 / 100% | 0.0 / 0.0 | 0.90 / 0.14 | 20/20 | 0 | lift 0.50, elbow 0.50 |
| lift+elbow_force | round_trip | 100 / 100 / 100% | 0.0 / 0.0 | 0.84 / 0.14 | 20/20 | 0 | lift 0.49, elbow 0.50 |
| lift_force | standard | 100 / 100 / 100% | 0.0 / 0.0 | 0.86 / 0.14 | 20/20 | 0 | lift 0.40 |
| lift_force | wide | 100 / 100 / 100% | 0.0 / 0.0 | 0.90 / 0.14 | 20/20 | 0 | lift 0.40 |
| lift_force | round_trip | 100 / 100 / 100% | 0.0 / 0.0 | 0.87 / 0.18 | 20/20 | 0 | lift 0.40 |
| lift_force+wroll_fricdamp | standard | 100 / 100 / 100% | 0.2 / 0.0 | 0.86 / 0.14 | 20/20 | 0 | lift 0.40, wroll 0.33 |
| lift_force+wroll_fricdamp | wide | 100 / 90 / 90% | 2.8 / 0.0 | 1.13 / 0.14 | 20/20 | 0 | lift 0.40, wroll 0.33 |
| lift_force+wroll_fricdamp | round_trip | 100 / 90 / 90% | 3.4 / 0.0 | 1.47 / 0.19 | 20/20 | 0 | lift 0.40, wroll 0.33 |
| lift_fricdamp | standard | 100 / 100 / 100% | 2.4 / 0.0 | 0.85 / 0.14 | 20/20 | 0 | lift 0.25 |
| lift_fricdamp | wide | 100 / 95 / 95% | 7.5 / 0.0 | 0.90 / 0.14 | 20/20 | 0 | lift 0.30 |
| lift_fricdamp | round_trip | 100 / 100 / 100% | 7.0 / 0.0 | 0.97 / 0.12 | 20/20 | 0 | lift 0.28 |
| lift_severe | standard | 70 / 0 / 0% | 0.0 / 0.0 | 1.20 / 0.18 | 20/20 | 20 (lost_tracking,stall) | lift 0.25 |
| lift_severe | wide | 80 / 80 / 80% | 0.0 / 0.0 | 0.95 / 0.19 | 20/20 | 4 (lost_tracking,stall) | lift 0.25 |
| lift_severe | round_trip | 85 / 80 / 85% | 0.0 / 0.0 | 0.87 / 0.24 | 20/20 | 3 (lost_tracking,stall) | lift 0.25 |
| pan+lift_fricdamp | standard | 100 / 100 / 100% | 3.3 / 0.0 | 0.86 / 0.14 | 20/20 | 0 | pan 0.36, lift 0.26 |
| pan+lift_fricdamp | wide | 85 / 90 / 90% | 8.2 / 0.0 | 1.18 / 0.17 | 20/20 | 0 | pan 0.33, lift 0.31 |
| pan+lift_fricdamp | round_trip | 100 / 100 / 100% | 7.0 / 0.0 | 1.47 / 0.16 | 20/20 | 0 | pan 0.33, lift 0.29 |
| pan_force | standard | 100 / 100 / 100% | 0.0 / 0.0 | 0.78 / 0.14 | 20/20 | 0 | pan 0.40 |
| pan_force | wide | 100 / 100 / 100% | 0.0 / 0.0 | 1.15 / 0.18 | 20/20 | 0 | pan 0.40 |
| pan_force | round_trip | 100 / 100 / 100% | 0.0 / 0.0 | 1.45 / 0.18 | 20/20 | 0 | pan 0.40 |
| pan_fricdamp | standard | 100 / 100 / 100% | 4.1 / 0.0 | 0.79 / 0.12 | 20/20 | 0 | pan 0.33 |
| pan_fricdamp | wide | 85 / 90 / 90% | 5.7 / 0.0 | 1.19 / 0.16 | 20/20 | 0 | pan 0.33 |
| pan_fricdamp | round_trip | 100 / 100 / 100% | 6.7 / 0.0 | 1.46 / 0.16 | 20/20 | 0 | pan 0.33 |
| wflex_force | standard | 100 / 100 / 100% | 0.0 / 0.0 | 0.65 / 0.24 | 20/20 | 0 | wflex 0.40 |
| wflex_force | wide | 100 / 100 / 100% | 0.0 / 0.0 | 0.66 / 0.13 | 20/20 | 0 | wflex 0.40 |
| wflex_force | round_trip | 100 / 100 / 100% | 0.0 / 0.0 | 0.67 / 0.15 | 20/20 | 0 | wflex 0.40 |
| wflex_fricdamp | standard | 100 / 100 / 100% | 11.9 / 0.0 | 0.65 / 0.16 | 20/20 | 0 | wflex 0.31 |
| wflex_fricdamp | wide | 100 / 100 / 100% | 11.1 / 0.0 | 0.65 / 0.13 | 20/20 | 0 | wflex 0.31 |
| wflex_fricdamp | round_trip | 100 / 100 / 100% | 13.1 / 0.0 | 0.67 / 0.14 | 20/20 | 0 | wflex 0.31 |
| wroll_force | standard | 100 / 100 / 100% | 0.0 / 0.0 | 0.80 / 0.14 | 20/20 | 0 | wroll 0.40 |
| wroll_force | wide | 100 / 100 / 100% | 0.0 / 0.0 | 1.13 / 0.14 | 20/20 | 0 | wroll 0.40 |
| wroll_force | round_trip | 100 / 100 / 100% | 0.0 / 0.0 | 1.43 / 0.14 | 20/20 | 0 | wroll 0.40 |
| wroll_fricdamp | standard | 100 / 100 / 100% | 1.0 / 0.0 | 0.80 / 0.14 | 20/20 | 0 | wroll 0.33 |
| wroll_fricdamp | wide | 100 / 100 / 100% | 2.6 / 0.0 | 1.15 / 0.14 | 20/20 | 0 | wroll 0.33 |
| wroll_fricdamp | round_trip | 100 / 100 / 100% | 3.0 / 0.0 | 1.42 / 0.14 | 20/20 | 0 | wroll 0.33 |

## What made the difference (final round)

1. **Torque allowance.** Speed limiting alone could not keep torque under the safe line: the
   simulated servo is so stiff that a 3 mrad error already demands full torque. SHAPE now sets each
   joint's torque limit to 1.3 x (torque to hold the pose + torque lost to the measured wear) +
   health x nominal. A first version (health x nominal) left worn joints too weak to overcome their
   own friction (global wear dropped to 0% success); including the measured wear torque fixed that.
   On the SO-101 this maps to the STS3215 torque-limit register.
2. **Path-preserving retiming.** Slowing each joint independently bent the gripper's path: with a
   throttled shoulder and a faster wrist, the arm swept through a placed cube on the way home, and in
   the standard task dragged the cube along the table during the carry. Scaling the whole arm step by
   the most-limited joint's factor fixed both. Elbow faults on the standard task, previously 0% with
   or without SHAPE, now reach 100% with SHAPE+aware (still 0% without SHAPE).
3. **Health-aware policy.** Feeding SHAPE's estimate back to the policy adds a further 1.3 to 1.4
   points of success, mainly where a slowed arm previously ran out of the expert's time budget.
4. **Safe stop: hold beats fold.** Folding the arm into a low-gravity rest pose on a stop drove joints
   up to 4 rad/s (reconfiguring with a weak joint makes it give way). Holding the last command was
   stable in 30 of 31 stops (worst: 1.2 cm sag at 0.77 rad/s). Hold is the default; `rest` remains an
   option.

## Still open

- **Gripper faults: 0% in every mode.** A slow or weak jaw shoves the cube about 13 mm out of the
  pocket before the fixed jaw engages. SHAPE detects every gripper fault (health 0.40 / 0.33 / 0.25),
  and the health-aware policy waits for the jaws, but grasp-height and pre-offset changes did not help
  (0 of 64 in a sweep). This needs a different grasp strategy in the policy.
- **Severe shoulder fault:** SHAPE stops rather than completing the task 70% of the time while
  saturated. That is the intended trade, but a controlled recovery would be better than a stop.
- **Simulation-perfect reference model.** Healthy residuals here are pure injected noise. On the
  physical arm, model mismatch will dominate; thresholds must be re-fit from clean hardware runs and
  probably need an identified or learned reference.
- **Contact-based attribution** still uses the simulator's contact list to decide when the torque
  residual can be trusted; hardware needs a contact estimate.

---

# Development record (earlier rounds, superseded)

## Round 1: joint 2 only (2026-12-19)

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

## Round 2: every joint, joint combinations, and three task motions (2026-12-20)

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
