# SHAPE: Safe Hardware-Aware Policy Execution

A safety and health-awareness layer that sits between a robot policy and the SO-101 arm.
Every action the policy sends is checked against what the hardware can safely do *right now*,
using a live estimate of each joint's health, before it reaches the motors.

Built during the Cyberwave Builders Program (Cohort 3, Hardware Track). Everything below is
validated in simulation; the physical SO-101 had not arrived by the project deadline.

**Research question:** can continuously estimated hardware capabilities improve the execution
of frozen manipulation policies, reducing constraint violations and improving reliability with
little additional latency?

```text
policy (scripted expert / learned ACT-style chunk policy, optionally health-conditioned)
    | joint targets (one per tick, or a chunk of 20)
    v
SHAPE  --  capability estimator: residuals vs a healthy reference model -> per-joint capability,
                                 servo temperature, wear (Nm), remaining useful life
       --  feasibility: torque allowance per joint; optional predictive check of each action chunk
       --  action filter: position limits, health-scaled path-preserving speed limit, whole-arm
                          leash, health- and heat-scaled torque cap, grip-force cap
       --  fallback: safe stop (hold)
       --  supervisor (event-triggered, seconds): rule-based or any OpenAI-compatible LLM
           (Kimi K3, Qwen4) choosing slow down / cool down / grasp / drop spot / stop / report
    v
MuJoCo plant  /  Cyberwave digital twin (MQTT)  /  physical SO-101 (planned)
```

## Results (simulation)

### Every joint and combinations of joints (2,640 episodes, scripted expert)

21 fault conditions on every arm joint and the gripper, alone and combined (including all five
arm joints worn at once), plus clean runs, across three pick-and-place tasks, 10 episodes each.
Full tables in [`docs/shape_benchmark_results.md`](docs/shape_benchmark_results.md).

| | No SHAPE | SHAPE | SHAPE + health-aware policy | SHAPE + supervisor |
|---|---|---|---|---|
| Task success (all faults) | 77.6% | 79.8% | 83.2% | **91.0%** |
| Task success (excluding gripper faults) | 90.6% | 93.1% | 97.0% | **98.9%** |
| Time over the safe torque limit (worst faulted joint) | 2.38% | **0%** | **0%** | **0%** |
| Max tracking error (worst faulted joint) | 1.04 rad | 0.17 rad | 0.17 rad | 0.19 rad |
| Episode duration | **9.8 s** | 11.5 s | 13.0 s | 15.0 s |

- Every faulted joint detected in 1,890 / 1,890 faulted episodes; 0 false alarms in 90 clean runs.
- Overhead: 0.09 ms per action on the action path; about 1 ms per 35 ms tick for the health monitor.
- The supervisor rescues the severe shoulder fault (77% no SHAPE, 53 to 57% SHAPE, **93%** supervisor)
  by moving the drop spot nearer the base, which it reports as a modified task. With a pre-shaped
  grasp it gets 63 to 67% on weak or sticky grippers, where every other mode gets 0%. A severe
  gripper fault still defeats every mode.

### Heat and wear over 40 back-to-back cycles

| Scenario | No SHAPE | SHAPE + aware policy | SHAPE + supervisor |
|---|---|---|---|
| Healthy arm, heat builds up | 95%, 26 overheat trips | 82%, 13 trips | **100%, 1 trip** |
| Blocked cooling on shoulder and elbow | 68%, 44 trips | 95%, 5 trips | **100%, 0 trips** |
| Elbow bearing wear growing every cycle | 20%, 106 trips | 92%, 15 trips | **95%, 2 trips** |
| Shoulder wear plus blocked cooling | 90%, 34 trips | 85%, 11 trips | **100%, 0 trips** |

- Remaining useful life predicted half-way through the run: 20.4 cycles (true 20) for the elbow,
  26.2 (true 26) for the shoulder. Wear estimate error about 0.01 Nm.
- The cost: supervisor cooldowns make cycles 2 to 3 times longer.

### Learned policy

A small ACT-style chunk transformer trained here (no `act.onnx` was available) completes 100% of
clean tasks. SHAPE alone does not help a frozen learned policy: on the fault suite it gets 66%
against 67% without SHAPE, because it was never trained on slowed-down motion. The same policy
retrained with SHAPE's capability vector as an input reaches **78.6%** (91.7% excluding gripper
faults), with 0% time over the torque limit. The predictive chunk filter adds nothing on top
(78.1%). Details in [`docs/shape_extensions.md`](docs/shape_extensions.md).

Demo: `scripts/make_shape_demo.py` renders the same pick-and-place on a healthy arm, a worn arm
with SHAPE and the worn arm without SHAPE, with per-joint health and torque-load bars.


## How SHAPE works

**Health monitor.** A healthy copy of the arm model is stepped from the measured state with the
same command. Five per-joint residuals (plant minus reference) are computed every physics step:
effort, velocity, acceleration, passive force, and generalized torque `M(q) * delta_qacc`.
Effort, passive and torque are local to a joint, so they are used for detection and attribution;
velocity and acceleration spread across joints through the mass matrix and are kept as
diagnostics. A joint is alarmed when a local residual exceeds its calibrated healthy threshold
for 3 consecutive steps. Its **capability** is the fraction of its nominal torque not being eaten
by the fault (it converges to 0.40 for a 0.4x force loss on every joint).

**Gate.** For every policy action:
- position limits (calibrated, intersection of the safety config and the model);
- speed limit scaled by capability, applied to the whole arm with one factor so the gripper
  path keeps its shape (per-joint clamping bent the path into a placed cube);
- command leash: an alarmed joint's command may not run more than 0.1 rad ahead of it;
- torque allowance: each joint's torque limit = 1.3 x (torque to hold the pose + torque lost to
  the measured wear) + capability x nominal, capped at nominal. On the SO-101 this is the
  STS3215 torque-limit register;
- grip-force cap: once the jaws have closed on the cube, the squeeze is capped at 35% of stall torque;
- heat: each joint's torque allowance is derated from 50 °C to 65 °C (the servo cuts out at 70 °C);
- whole-arm leash: if an alarmed joint lags more than 0.1 rad, the whole arm waits for it
  (holding only that joint bent the path into the table);
- safe stop (hold) when an alarmed joint at the capability floor loses tracking for 0.5 s, or
  stalls against the leash for 1 s (3 s in contact).

**Capability-aware policy (optional).** The scripted policy reads SHAPE's capability estimate,
stretches its time budgets by 1 / (lowest arm capability), and waits for the jaws to stop before
checking a grasp. The learned policy takes the capability vector as an input.

**Over time.** Servo temperatures (I²R heating and cooling model), wear identification (extra
friction and damping per joint, in Nm) and a remaining-useful-life trend.

**Predictive filter (optional).** Simulates each action chunk on a model of the worn arm before it
runs, and executes, slows or rejects it.

**Supervisor (optional).** Event-triggered reasoner over a fixed action menu, validated by SHAPE.
It can only make the arm more conservative. See [`docs/shape_extensions.md`](docs/shape_extensions.md)
for running it with Kimi K3 or a local Qwen4.

## Repository layout

| Path | What it is |
|---|---|
| `scripts/shape_layer.py` | SHAPE runtime: `HealthMonitor`, `ShapeGate`, `torque_allowance` |
| `scripts/so101_task.py` | Headless SO-101 pick-and-place (port of the Policy Lab task and scripted expert), fault injection |
| `scripts/shape_benchmark.py` | Benchmark: suites, tasks, modes; resumable |
| `scripts/calibrate_shape.py` | Fits residual thresholds and rate limits from clean runs |
| `scripts/make_shape_demo.py` | Three-panel video: healthy vs worn + SHAPE vs worn without SHAPE |
| `scripts/stream_to_cyberwave.py` | Streams a benchmark episode in real time to the Cyberwave twin |
| `scripts/run_cyberwave_bridge.py` | Local HTTP to MQTT bridge for the Cyberwave twin |
| `scripts/thermal.py` | Servo temperature model and thermal derating |
| `scripts/shape_campaign.py` | Heat and wear campaigns over many cycles, wear identification, remaining useful life |
| `scripts/act_policy.py` | Learned chunk policy: demo collection (with and without SHAPE), training, inference |
| `scripts/predictive.py` | Predictive check of action chunks on a model of the worn arm |
| `scripts/llm_supervisor.py` | Event-triggered supervisor: rule-based or OpenAI-compatible LLM |
| `models/act_state/` | Trained learned-policy checkpoints (frozen and health-conditioned) |
| `configs/safety_limits_calibrated.yaml` | Calibrated limits, thresholds and SHAPE settings |
| `external/so101-policy-lab` | Browser Policy Lab (fork) with the calibrated static SHAPE gate |
| `docs/shape_benchmark_results.md` | Full results, findings and limitations |
| `docs/shape_extensions.md` | Heat and wear, learned policy, predictive filter, supervisor; mapping to the Day 1 architecture |

## Running it

```bash
pip install mujoco numpy pyyaml opencv-python   # plus ffmpeg for videos
pip install jax flax optax                       # only for the learned policy

# calibrate limits and thresholds from clean runs
python scripts/calibrate_shape.py --episodes 20

# benchmark: every joint, combinations, three tasks
python scripts/shape_benchmark.py --suite joints --tasks standard wide round_trip \
    --modes bypass adaptive aware llm --episodes 10 --config configs/safety_limits_calibrated.yaml

# learned policy (health-conditioned) with and without the predictive filter
python scripts/shape_benchmark.py --suite joints --tasks standard wide --modes adaptive predictive \
    --episodes 5 --policy act --act-ckpt models/act_state/act_state_health.pkl \
    --config configs/safety_limits_calibrated.yaml

# heat and wear over 40 cycles
python scripts/shape_campaign.py --modes bypass aware llm --episodes 40

# supervisor on an LLM endpoint (key stays in your shell)
export SHAPE_LLM_BASE_URL=... SHAPE_LLM_API_KEY=... SHAPE_LLM_MODEL=...
python scripts/shape_campaign.py --scenarios cooling_loss --modes llm --episodes 10 --llm-backend openai

# demo video
MUJOCO_GL=egl python scripts/make_shape_demo.py --condition global_wear --task wide --episode 3

# live on the Cyberwave twin (needs CYBERWAVE_API_KEY and .local/resources.json)
python scripts/run_cyberwave_bridge.py            # terminal 1
python scripts/stream_to_cyberwave.py --condition global_wear --task wide --mode aware   # terminal 2

# browser Policy Lab with the static gate
cd external/so101-policy-lab && npm ci && npm run dev   # http://localhost:3000/?mode=expert&run=false
```

Never commit `.local/` or API keys.

## Limitations

- **Simulation only.** The healthy reference model is exact in simulation, so healthy residuals
  are pure injected noise. On the physical arm, model mismatch will dominate and thresholds must
  be re-fit from clean hardware runs. The temperature model is not fitted to a real STS3215.
- **Gripper faults are only partly handled.** A pre-shaped grasp picked by the supervisor gets
  about two thirds of weak or sticky-gripper episodes; a severe gripper fault defeats every mode.
- **The reactive layer alone can lose on heat.** It stops overheating but, with the learned
  policy, an overheated gripper cuts out and SHAPE safe-stops. The supervisor's cooldowns fix this
  at a large cost in cycle time.
- **The supervisor's results use the rule-based reasoner.** The LLM path is tested against a mock
  endpoint (parsing, validation, fallback), not benchmarked against a real model.
- **The predictive filter adds little** in these scenarios; see `docs/shape_extensions.md`.
- **Attribution under contact.** A weak elbow pressing the arm into the table changes contact and
  joint-friction forces on the shoulder and gripper, which can be blamed on those joints.
- **The browser gate is the static part only** (calibrated limits, path-preserving retime with the
  gripper in step, reject); the health monitor needs a reference model and runs in the Python path.
