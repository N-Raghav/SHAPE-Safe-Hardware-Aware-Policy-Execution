# Cyberwave joint pipeline audit

Audit date: 2026-12-06. Installed SDK: 0.7.6, Python 3.12.

## Follow-up: authenticated diagnostic inspected

The user ran diagnostic `20261207T022025Z-3b35f73e` (UTC timestamp; December 6
in America/New_York). Its metadata reads all succeeded. MuJoCo preflight reports
`enabled=true`, `eligible=true`, and no blocking assets. The active simulation
list is empty. No joint messages were received in 15 seconds; absence of a cloud
run is consistent with this, but MQTT delivery itself is not yet validated.

The saved twin and asset schemas provide the following anatomical interpretation
from their link chain (not physical motor-ID/calibration verification):

| ID | Joint interpretation | Parent → child | Model range, approximately |
|---|---|---|---|
| `_1` | Shoulder pan | base → shoulder | −110° to 110° |
| `_2` | Shoulder lift | shoulder → upper_arm | −100° to 100° |
| `_3` | Elbow flex | upper_arm → lower_arm | −100° to 90° |
| `_4` | Wrist flex | lower_arm → wrist | −95° to 95° |
| `_5` | Wrist roll | wrist → gripper | −160° to 160° |
| `_6` | Gripper | gripper → jaw | −10° to 100° |

All six are revolute; stored limits are radians. These are model limits, not
validated safe operating ranges for the delivered hardware. Calibration is an
empty follower mapping. The composed environment fixes the base to world.

All six declared position actuators have `kp=50`, `kd=0`, `max_torque=3.5`, and
an extension `dampratio=1`. Joint metadata declares damping/friction/armature
of 0.1, velocity limit 10, and effort limit 10. The distinct actuator torque and
joint effort values must not be conflated. These are model parameters, not
measured motor properties. Exported force/control ranges and handling of the
damping-ratio extension remain to be inspected before assuming runtime behavior.

Next recommended step: obtain and inspect the Cyberwave MuJoCo export to verify
how this schema becomes actual actuators, limits, and controller dynamics.
Then choose a local run or an explicitly approved bounded cloud run, first to
validate feedback without user-issued motion targets. No cloud run was started
while inspecting these local files.

## Evidence and scope

Inspected the four original scripts and the installed source under
`.venv/lib/python3.12/site-packages/cyberwave/`. The relevant files `client.py`,
`twin/capabilities/joints.py`, and `managers/simulations.py` match the existing
upstream checkout at commit `b29db72` byte for byte. This does not establish that
every file in the two trees matches.

NumPy 2.5.5, SciPy 1.18.1, Pandas 3.1.2, and Matplotlib 3.11.2 are installed;
MuJoCo is not installed. No dependencies were changed.

The handoff reports successful authentication, twin retrieval, and six joint
identifiers `_1` through `_6`. In this Codex process, the API key and workspace /
environment variables are absent. Consequently, the existing twin's metadata,
calibration, server compatibility, and feedback have NOT been revalidated here.
The user chose to run the read-only diagnostic in the authenticated terminal.

## Joint identities, units, limits, and calibration

`controllable_joint_names()` reads the universal schema, selects revolute,
prismatic, and continuous joints, and sorts their names. List order is not
evidence of anatomical order. The mapping of `_1`–`_6` to shoulder pan, shoulder
lift, elbow flex, wrist flex, wrist roll, and gripper remains unverified.

The SDK command contract uses radians for angular position, meters for linear
position, their time derivatives for velocity/acceleration, and N·m or N for
effort. `degrees=False` and `mode="absolute"` are the defaults. `degrees=True`
converts position values with `math.radians`; it does not establish the joint
type or convert angular velocity. The gripper representation must be verified
from the actual asset, not assumed to be a width in meters.

`JointsHandle.set()` validates known joint names but does not enforce numerical
joint limits in the inspected method. Backend enforcement is unverified.
Absolute/relative mode is forwarded; its plant-side implementation still needs
checking. Use absolute position targets for the proposed first experiment.

Calibration is readable through `arm.joints.calibration.get(robot_type=None)`
or `cw.twins.get_calibration(twin_id, robot_type=None)`. The schema exposes
`range_min`, `range_max`, `homing_offset`, `drive_mode`, `id`, `lower`, and `upper`.
Do not equate encoder ranges with physical angular limits without confirming the
driver's conversion. The new diagnostic reads calibration; it never writes it.

Next evidence: inspect joint parent/child links, axes, origins, limits, and
calibration in the diagnostic's asset/twin/composed-schema outputs. If these
cannot establish identities, inspect the exact exported URDF/MJCF before motion.

## Commands are not measurements

Installed source: `twin/capabilities/joints.py`:

- `_await_initial_joint_state()` falls back to zero entries after its first-read
  timeout (default 3 seconds). Six zeros do not prove feedback arrived.
- `JointStateView` defaults absent channels to zero. A zero effort value does
  not prove effort telemetry exists.
- `set()` publishes a command and then copies requested values into the local
  joint cache. A subsequent getter can therefore show a requested value without
  independent plant feedback.
- `get()` returns a mutable live view, not a timestamped immutable sample.
- `on_update(callback)` receives only a position snapshot. It omits source
  timestamps, source identity, and channel-presence information. The inspected
  callback path notifies on updates from either runtime bucket; it is not a
  sufficient source filter for an experimental recorder.

The parser in `data/state_representation/space/joint.py` separates `positions`,
`velocities`, `accelerations`, `efforts` from `target_positions` and other target
channels. However, the high-level setter supplies position-channel values to the
command resolver. Final wire payload and backend behavior must be verified;
field names alone cannot establish that a message came from a physics plant.

Use the public `cw.mqtt.subscribe(topic, handler, subscriber_key=...)` on the
exact `cyberwave/joint/<existing twin>/update` topic (including configured prefix).
The new passive diagnostic records SDK-delivered payloads with monotonic and
wall reception times. Preserve source timestamps as supplied, without assuming
their unit or clock origin. Keep unknown sources and missing fields explicitly
unknown; do not infer them from runtime mode.

Before computing tracking errors, identify the simulator producer, separate
commands/targets from observed state, check source time progression and duplicates,
and inspect whether the model advances qpos through actuator forces. A `sim`
source label is useful evidence, but is not alone proof of actuator dynamics.

```text
Reference trajectory ──> command log ──> actuator/controller ──> physics state
                                              │                     │
                                      requested target       independent feedback
                                                                    │
                                               source + time validation
                                                                    │
                                                       tracking analysis
```

## Simulation interfaces and costs

Verified installed signatures (do not execute start without approval):

```python
cw.affect(mode, *, environment_id=None, duration=None)
cw.environments.simulations.preflight(environment_id, *, backend="isaac", execution_profile=None)
cw.environments.simulations.start(environment_id, *, backend="mujoco",
    execution_profile=None, stream_data=True, duration=None, **options)
cw.environments.simulations.list(environment_id)
cw.environments.simulations.get_active(environment_id)
cw.environments.simulations.stop(environment_id, simulation_id)
cw.environments.export_mujoco_scene(environment_id, output_path=None,
    *, timeout=120.0, poll_interval=2.0)
```

`Cyberwave()` defaults to live mode. `Cyberwave(mode="playground", ...)` selects
the simulation runtime without invoking `affect()` or starting a cloud run.
`affect("simulation")`, `"sim"`, or `"mujoco"` may start billable MuJoCo;
`affect("isaac")` may start billable Isaac. An engine change can replace an
existing run. Do not use these as harmless connection checks.

The SDK accepts `mujoco`, `mujoco_warp` (alias `mjwarp`), and `isaac` in `start()`;
acceptance by the client does not establish account or asset eligibility.
MuJoCo's installed indicative rate is 0.01 credits/minute (0.6/hour), and Isaac's
is 0.05/minute (3/hour). No MuJoCo Warp rate was established. Actual billing and
eligibility need account confirmation before launching anything. No cloud run,
scene export, or hardware action was started in this audit.

Official [simulation documentation](https://docs.cyberwave.com/overview/features/simulation)
describes downloadable MuJoCo scenes and cloud runs. Export is implemented in
the installed SDK; it may request a background scene build, so this diagnostic
does not invoke it or assume that export has no account-side cost.

Official [timing settings](https://docs.cyberwave.com/feature-reference/environment-editor/simulation-timing)
separate physics timestep, pacing, and stream frequency. They are fixed for a
run. No actual frequency, jitter, or latency has been measured. Do not guess
`**options` keys from UI labels.

| Route | What it offers | Remaining limitations |
|---|---|---|
| Playground | Free local browser preview; docs describe limited physics | Not yet shown to expose useful actuator forces or independent dynamic feedback |
| Cyberwave cloud MuJoCo | Existing scene and SDK/MQTT integration | Paid; plant model, channels, timestamps, rates, and parameter controls unverified |
| Exported Cyberwave scene + local MuJoCo | Direct model inspection, qpos/qvel and actuator-force access once installed and validated | Export/access needs checking; local runtime and synchronization adapter would need setup |

The shortest candidate for testing the Cyberwave command/feedback route is a
bounded cloud MuJoCo run after metadata and cost review. For controlled actuator
characterization and later friction/damping/force-limit experiments, the exported
local scene may be more transparent. Choose after inspecting the model. No
architecture choice or new backend has been implemented.

Cloud APIs for modifying individual force limits, friction, damping, backlash,
or delay were not verified. In a local model these require explicit inspection
and changes to the model/controller; a generic simulation backend name does not
guarantee them. Even a physics simulation may use ideal joint positioning. It
must have finite actuator/controller dynamics to support the intended experiment.

## Documentation discrepancies

The retrieved upstream [README](https://github.com/cyberwave-os/cyberwave-python)
includes a “degrees by default” comment, a `joints.set("1", 30)` example described
as degrees, and positional `joints.get("shoulder_joint")` usage. The installed
0.7.6 setter defaults to radians; `get()` is keyword-only. Public examples also
use human-readable joint names, whereas the user's twin reports `_1`–`_6`.
Do not copy these examples into motion code without checking the actual schema.

The official simulation overview describes Isaac as coming soon while installed
SDK interfaces already accept it subject to server eligibility. Playground is
described as both limited browser physics and a kinematic runtime across the
documentation/SDK. These descriptions do not prove actuator fidelity.

The earlier post-creation 404 remains unexplained; no synchronization bug has
been established. Prior claims of driver telemetry frequency are not verified
by this audit against the eventual hardware kit.

## Proposed first experiment (design only)

First finish the passive diagnostic and model inspection. Required evidence:
joint mapping, units, finite limits, safe initial configuration, validated
actuation model, independent state channel, producer identity, timing semantics,
and a suitable observed feedback frequency. Then review the selected backend
and any cost before starting simulation or issuing commands.

Use one verified joint, preferably shoulder lift if its loading and initial
configuration are suitable. Keep the other joints at a verified configuration.
Begin with a stationary settling segment; use a smooth, ramped sinusoid and
finish by smoothly returning to the initial reference. Avoid a velocity jump at
the start/end of an unwindowed sine.

For a steady sinusoid `q_ref = q_center + A sin(2πft)`, peak reference speed is
`2πfA`, and peak acceleration is `(2πf)^2 A`. Choose A and f only after validating
limits and sample rates; check transition segments too. No numeric trajectory
parameters are authorized or assumed yet.

Record reference-generation time, command publication time, plant/source time,
and local arrival time separately. Preserve missing velocity/effort as missing.
Use simulator time for plant tracking where available, and distinguish it from
network and controller delay. Validate clock alignment before cross-clock delay
estimates. Align samples to the controller's actual interpolation/hold behavior;
do not subtract arrays merely because their lengths match.

For an accepted baseline, retain immutable raw records and configuration/model
hashes. Plot reference vs observed position, error over time, feedback intervals,
and velocity/effort only when supported. Compute MAE, RMSE, maximum/percentile
error, received frequency/jitter, and observable duplicates/gaps. Sequence gaps
cannot be claimed when the producer supplies no sequence number. Repeat the
nominal experiment before changing one physical parameter at a time.

A simulated baseline characterizes the simulation/controller model, not the
real SO-101. Physical validation comes later with approved hardware procedures.
