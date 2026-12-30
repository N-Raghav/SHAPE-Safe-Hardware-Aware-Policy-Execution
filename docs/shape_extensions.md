# SHAPE extensions: heat and wear over time, learned policy, predictive filter, LLM supervisor

Added after the Dec 21 final, for the Jan 8 deadline. All results are simulation only.
Numbers are from `results/shape_campaign/20261230T030136Z_expert_14141` (scripted expert) and
`results/shape_campaign/20261230T030928Z_act_15200` (learned policy). Both runs use the final gate
with the whole-arm leash fix described at the end of this file.

## How this maps onto the Day 1 architecture

The Day 1 draft had four boxes between the policy and the arm: a **capability estimator**, a
**feasibility check**, an **action filter**, and a **fallback**. All four now exist, and three
pieces sit on top of them.

| Day 1 box | What implements it | Rate |
|---|---|---|
| Capability estimator | `HealthMonitor`: residuals against a healthy reference model, giving per-joint capability. Added: servo temperature model, wear identification (friction and damping in Nm), remaining useful life | every 5 ms physics step |
| Feasibility check | Torque allowance: can this joint deliver this motion with the torque it has left? Added: `ChunkPredictor`, which simulates a whole action chunk on a model of the worn arm before it runs | every 35 ms tick; per chunk |
| Action filter | `ShapeGate`: position limits, health-scaled path-preserving speed limit, whole-arm leash, torque cap, grip-force cap | every 35 ms tick |
| Fallback | Safe stop (hold): stall or loss of tracking on an alarmed joint | every tick |
| *new:* health-conditioned policy | The learned policy reads SHAPE's capability vector as part of its input | every chunk |
| *new:* supervisor | Event-triggered reasoner (rules or any LLM) that picks from a fixed menu: slow down, cool down, change grasp, move the drop spot, stop, report | on events, seconds |

The layering rule is the same everywhere: anything slow (the predictor, the supervisor) can only
make the arm more conservative. The 35 ms gate is still what keeps it safe.

## Heat and wear over time

**Servo temperature.** Each STS3215 gets an I²R heating, first-order cooling model (k_t 1.09 Nm/A,
winding 2.7 Ω, thermal resistance 8 K/W, capacity 20 J/K), with sensor noise and 1 °C
quantisation like the real temperature register. At 70 °C the servo cuts torque until it is back
under 60 °C (the hysteresis of the real overload protection). SHAPE derates a joint's torque
allowance linearly from 50 °C to 65 °C. Speed is not derated: slowing a learned policy breaks its
timing, and heat comes from torque, not speed.

**Grip-force cap.** Once the jaws have closed on the cube and stopped, SHAPE caps the squeeze at
35% of stall torque. Holding a 20 g cube does not need more, and stall current in the gripper was
the main source of heat.

**Wear identification.** In free-space motion SHAPE fits the torque residual of each joint to
Coulomb friction plus viscous damping (least squares on `[sign(v), v]`). It reports the extra
resistance at 1 rad/s in Nm. The fit does not depend on how fast SHAPE lets the arm move.

**Remaining useful life.** A straight-line trend of the wear estimate across cycles, crossed with
an end-of-life threshold (1.2 Nm extra at 1 rad/s).

**Campaigns.** 40 back-to-back pick-and-place cycles with 2 s gaps, temperatures carried over
between cycles. Four scenarios:
- `healthy`: no fault; heat only builds up.
- `cooling_loss`: shoulder and elbow cool 3 times slower (blocked airflow).
- `elbow_wear`: elbow friction grows 25% and damping 8% every cycle.
- `wear_and_heat`: shoulder wear plus 2.5 times slower cooling.

### Scripted expert (40 cycles per cell)

| Scenario | No SHAPE | SHAPE + aware policy | SHAPE + supervisor (rules) |
|---|---|---|---|
| healthy | 95%, 26 trips | 82%, 13 trips, 6 stops | **100%, 1 trip** |
| cooling_loss | 68%, 44 trips | 95%, 5 trips, 2 stops | **100%, 0 trips** |
| elbow_wear | 20%, 106 trips, 5.9% time over limit | 92%, 15 trips, 3 stops | **95%, 2 trips** |
| wear_and_heat | 90%, 34 trips, 1.3% over limit | 85%, 11 trips, 6 stops | **100%, 0 trips** |
| Mean cycle time | 7.6 to 11.7 s | 8.9 to 13.3 s | 21 to 32 s |

"Trips" are servo overheat cut-outs (the arm goes limp). Without SHAPE every arm joint reaches
70 °C. With SHAPE the arm joints stay under 61 °C, but the gripper still reaches 70 °C under the
reactive layer alone. Each supervisor cooldown fixes that, and costs time: cycles take 2 to 3
times longer.

### Remaining useful life

True end of life is the cycle where real extra resistance passes 1.2 Nm.

| Scenario | True end of life | Predicted at half-way | Predicted at three-quarters | Wear estimate error |
|---|---|---|---|---|
| elbow_wear, no SHAPE | 20 | 21.3 | 20.8 | 0.030 Nm |
| elbow_wear, SHAPE | 20 | **20.4** | **20.2** | 0.012 Nm |
| wear_and_heat, no SHAPE | 26 | 27.5 | 27.2 | 0.040 Nm |
| wear_and_heat, SHAPE | 26 | **26.2** | **26.0** | 0.009 Nm |

With the learned policy the predictions are 20.7 to 21.3 (elbow) and 26.5 to 27.4 (shoulder).

## Learned policy (ACT-style chunk transformer)

`act.onnx` was not in the repo, so SHAPE trains its own: a small state-based transformer (JAX,
3 layers, d=96) that maps the 23-number robot and cube state to a chunk of 20 joint targets and
re-plans every 10 ticks, like ACT. Trained on 594 scripted-expert demos (val L1 0.075). It
completes 100% of clean standard and wide tasks.

**Health-conditioned version.** The same network, with SHAPE's 6-number capability vector added to
its input, trained on the clean demos plus 688 demos recorded with SHAPE in the loop on degraded
arms (val L1 0.085).

| Faults | Frozen policy, no SHAPE | Frozen policy + SHAPE | Health-conditioned + SHAPE |
|---|---|---|---|
| Fault types seen in training | 82.1% | 75.0% | **97.3%** |
| Held-out fault types | 57.3% | 63.5% | **90.6%** |

SHAPE alone makes a frozen learned policy *worse* on faults it was trained around. Slowed down,
it overshoots and hovers because it never saw slowed states. Telling the policy what SHAPE
knows fixes this.

### Learned policy in the heat and wear campaigns (health-conditioned, 40 cycles per cell)

| Scenario | No SHAPE | SHAPE | SHAPE + predictive filter | SHAPE + supervisor (rules) |
|---|---|---|---|---|
| healthy | **100%**, 4 trips | 68%, 14 trips, 13 stops | 78%, 11 trips, 9 stops | 98%, 1 trip |
| cooling_loss | 68%, 76 trips | 82%, 3 trips | 82%, 5 trips | **92%, 0 trips** |
| elbow_wear | 35%, 91 trips, 3.6% over limit | 50%, 16 trips, 15 stops | 42%, 18 trips, 18 stops | **78%, 0 trips** |
| wear_and_heat | **98%**, 56 trips, 0.8% over limit | 52%, 20 trips, 17 stops | 52%, 20 trips, 17 stops | 95%, 0 trips |

Here the reactive layer alone loses to no SHAPE on two scenarios. The learned policy squeezes
harder and longer than the scripted one, so its gripper overheats and cuts out. The motor that
just tripped is then held against SHAPE's leash, and the stall check triggers a safe stop. The
unprotected arm "succeeds" in those cycles while every joint runs at its 70 °C cut-out and above
its torque limit. Only the supervisor gets both success and no overheating: it sees a hot joint
coming and schedules a cooldown between tasks.

## Predictive filter (honest negative result)

`ChunkPredictor` simulates each new action chunk on a model of the worn arm built from SHAPE's own
estimates: the measured torque limits, the identified friction and damping, and the current temperatures. It predicts tracking error, impact force, end temperature and torque saturation, then
executes the chunk, slows it (1.5, 2 or 3 times), or rejects it.

- A chunk that would only overheat a servo pauses the arm to cool, then re-plans.
- Three rejects in a row for impact cause a safe stop.

In these scenarios it adds almost nothing beyond reactive SHAPE: +10 points on `healthy`, equal
on `cooling_loss` and `wear_and_heat`, and -8 points on `elbow_wear`. Of about 6,300 chunks checked
across the four scenarios, only 124 were rejected and 84 slowed. The tracking and saturation tests
did not separate safe from unsafe chunks: on a healthy arm the saturation measure is already 0.89 at the 90th percentile of chunks. They were loosened until they stopped raising false alarms, which left
temperature and impact doing the work. Reactive slowing already catches what the predictor would
catch. It would matter more on a real arm, where a collision cannot be undone after it happens.

## LLM supervisor

`scripts/llm_supervisor.py`. The supervisor never sits in the control loop.

1. **Events wake it:** a new joint alarm, a large health drop, a hot joint, a failed grasp, a predicted end of life, or a safe stop.
2. **SHAPE sends a brief:** a compact JSON summary of per-joint health, temperatures, wear, the task phase, and the actions allowed.
3. **The model replies** with one action from a fixed menu:
   - `continue`
   - `set_speed_scale` (0.25 to 1, can only lower)
   - `cooldown` (1 to 30 s)
   - `grasp_strategy` (preshape or standard)
   - `relocate_drop` (two pre-approved spots nearer the base)
   - `safe_stop`
   - `report`
4. **SHAPE validates the reply.** Anything else, any out-of-range value, or an attempt to raise a limit is rejected. A valid action is applied only after the model's real response time, converted to simulation ticks. The gate keeps the arm safe in the meantime.

The benchmark numbers above use the rule-based reasoner, which is also the fallback when the
endpoint fails or times out. Against a mock OpenAI-compatible server the parsing, the JSON
extraction from prose, the rejection of out-of-range or unknown actions, and the fall-back to rules
on a dead endpoint were all checked.

### Running it with Kimi K3 or Qwen4

Any OpenAI-compatible chat-completions endpoint works:

```bash
# hosted (e.g. Kimi K3 or Qwen4-Max); keep the key in your shell, never in the repo
export SHAPE_LLM_BASE_URL=https://api.moonshot.ai/v1
export SHAPE_LLM_API_KEY=...            # your key
export SHAPE_LLM_MODEL=kimi-k3

# or a local Qwen4-35B-A3B (open weights, about 3.8B active) behind llama.cpp or vLLM
export SHAPE_LLM_BASE_URL=http://localhost:8080/v1
export SHAPE_LLM_MODEL=qwen4-35b-a3b

python scripts/shape_campaign.py --scenarios cooling_loss --modes llm --episodes 10 --llm-backend openai
python scripts/shape_benchmark.py --suite lift --modes llm --episodes 5 --llm-backend openai \
    --config configs/safety_limits_calibrated.yaml
```

Check the model names and base URL against your provider's documentation. Each decision's
reasoning and any maintenance note are saved in `supervisor_log` in `episodes.jsonl`.

## Fixes made in this round

- **Whole-arm leash.** The leash used to hold only the lagging alarmed joint while the rest of the
  arm kept moving. With a worn elbow, the shoulder kept descending and pushed the gripper into the
  table at full elbow torque, so SHAPE failed tasks the unprotected arm completed (elbow_wear:
  scripted SHAPE 7%, now 92%). The leash now holds the whole arm until the lagging joint catches up.
- **Gripper in step with the arm.** The path-preserving speed limit now slows the gripper by the
  same factor (Python and browser gates), so a chunking policy does not open the jaws before the
  slowed arm arrives.
- **Thermal derating on torque only, not speed**, for the learned policy's timing.
- **Pauses are not stalls.** A deliberate cool-down pause no longer counts toward the stall stop.

## Limitations

- Simulation only. The temperature model is plausible but not fitted to a real STS3215; fit it
  from the temperature register over a few minutes of loaded motion.
- The supervisor's grasp-strategy and drop-relocation actions only apply to the scripted policy.
  The learned policy gets speed, cooldown and stop.
- The supervisor's throughput cost is large (2 to 3 times longer cycles). A smarter cooldown
  (shorter, or overlapped with motion of cool joints) would recover some of it.
- The predictive filter's model is SHAPE's own estimate of the arm. It inherits its errors and
  does not model contact well.
