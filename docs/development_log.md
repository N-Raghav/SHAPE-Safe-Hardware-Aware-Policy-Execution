# Development log

## Friction degradation sweep — December 7, 2026

Added `scripts/run_friction_sweep.py`, keeping nominal actuator force while
scaling joint friction 1x, 2x, 4x, 8x, and 16x. On the same `_2` trajectory,
RMSE rose gradually from 0.147972 rad at 1x to 0.171832 rad at 16x; saturation
remained 0 through 8x and reached 2.0% at 16x. This differs from the force-limit
sweep: friction produced a gradual residual increase before substantial
saturation. These are simulated model responses, not hardware results.

Raw outputs: `data/friction_sweep/20261207T210116Z-9ac6dd17/`.

## Force-limit degradation sweep — December 7, 2026

Added `scripts/run_degradation_sweep.py` and ran a local sweep from 100% to 20%
of nominal actuator force. With the same `_2` trajectory (`0.7 rad`, `0.5 Hz`,
8 s), tracking stayed at 0.147972 rad RMSE through 50%; it rose to 0.174618 rad
at 40% with 32.5% saturation, 0.402739 rad at 30% with 92.4% saturation, and
0.876639 rad at 20% with 99.5% saturation. This gives a first candidate health
boundary near 40% for this specific model and trajectory. It is not a universal
health threshold and is not a physical measurement.

Raw outputs: `data/degradation_sweep/20261207T205954Z-9a825d7b/`.

## Local actuator health comparison — December 7, 2026

Added `scripts/run_health_tracking.py`. It runs the same shoulder-lift trajectory
against nominal, 60%, and 30% actuator force bounds in local MuJoCo and records
position error, effort, and saturation. In the stress run (`amplitude=0.7 rad`,
`frequency=0.5 Hz`), joint `_2` RMSE was 0.147972 rad for nominal and 60%, then
0.402739 rad for 30% with 92.4% saturation. These are model results, not
physical measurements; the 60% case did not stress the actuator enough to
separate from nominal.

Raw outputs: `data/health_tracking/20261207T200317Z-002911f9/`.

## Simulation-only home command

Added `scripts/send_home_command.py`. It selects simulation mode explicitly,
checks the existing twin and an already-running simulation, verifies the six
expected joints, and sends one absolute zero-radian target using
`source_type="sim_tele"`. It never auto-starts a cloud run or selects live
hardware. Added a regression check for the six home targets.

The first three-attempt run connected and published without moving the viewport.
The script now re-binds to the already-running MuJoCo runtime with
`cw.affect("simulation", environment_id=...)` after checking its status, then
lets SDK 0.7.6 select its simulation control source. It still refuses to start
a run when none is active.

## MQTT connection fix

The first user-run mirror attempt failed because the script accessed `client.mqtt`
without calling `connect()`. In SDK 0.7.6 that property only creates the client;
publishing while disconnected logs a warning without raising. Local physics
ran until the user interrupted it; the old publication counter was not evidence
of delivery. Fixed explicit connection readiness, disconnected/rejected publish
handling, and counts of locally accepted messages. Browser delivery still needs
verification. Added five offline transport regression checks.

The passive diagnostic had the same missing connection call. Its earlier
zero-message result does NOT validate a connected observation window. Added
explicit connection and subscription-acknowledgement checks. Its REST metadata
results remain useful and are unaffected by this MQTT error.

## Local hold test — December 6, 2026

The user's export compiled with six unit-gear position actuators, 2 ms timestep,
and ±3.5 N·m actuator force bounds. The damping-ratio extension compiled into
nonzero velocity bias coefficients, despite the source schema's `kd=0`.
Initial zero-angle pose had no detected contacts.

Implemented `run_local_hold.py` with CSV logging, plot output, and optional
background publishing of simulated state (source `sim`, never targets) to the
existing twin. No learned policy or trajectory filter is involved.

Executed a fully offline ten-second hold: 5,000 steps, no contacts, no limit
crossings, and no MuJoCo warnings. Final shoulder-lift angle was 0.00884682 rad
(about 0.507°), elbow 0.00705824 rad (about 0.404°), while targets stayed zero.
These are simulated model responses, not measured hardware performance.
Raw run: `data/local_hold/20261207T023031Z-a680d895`.
Browser publication/rendering awaits an authenticated run. Hold-test movement
is small; a larger visible motion is not part of this test.

Tweet suggestion:
> Day 2: the SO-101 now runs locally in MuJoCo. A 10-second hold logged actual simulated joint motion independently of the targets—a first check of the feedback pipeline. Next: mirror state into Cyberwave, then test a smooth single-joint trajectory.

## Local runtime selected

The user chose laptop execution with the existing Cyberwave browser view for
visualization. Installed MuJoCo 3.17.0 in the existing environment; Cyberwave
remains 0.7.6. Added `scripts/export_local_scene.py` to export only the existing
environment, retain a fresh archive, reject unsafe archive paths, and compile
and inspect the MJCF without physics stepping. Validated extraction, traversal
rejection, and compiled actuator-limit inspection using a synthetic fixture.
The actual SO-101 export and browser mirroring are still pending. The user must
run export in the authenticated terminal, as previously selected.

## Diagnostic follow-up — December 6, 2026

Inspected the user's authenticated report. All metadata reads succeeded;
MuJoCo is enabled and eligible; no cloud simulations were active. Calibration
is empty. The schema link chain establishes the model's joint interpretation
and angular ranges, now recorded in the integration audit. Six position
actuators and their nominal parameters are present. Runtime fidelity and actual
feedback remain unvalidated. Next: inspect exported MuJoCo actuator definitions
before selecting a runtime and testing independent feedback.

## Day 1 — Research direction (from handoff)

Explored industrial health monitoring and its possible use in learned-policy
execution. Chose actuator characterization as the first milestone. Project
name remains undecided; previously proposed names are not official.

## Day 2 — Setup and command/feedback audit, 2026-12-06

Previously completed, as reported in the handoff: SDK authentication, existing
environment and SO-101 twin creation, successful retrieval, joint discovery
(`_1`–`_6`), and initial getter output. These were not actuator measurements.

Completed this session:

- Preserved original diagnostics, virtual environment, and upstream checkout.
- Inspected installed SDK 0.7.6 and relevant official documentation.
- Identified zero fallback, missing-field defaults, local command-cache updates,
  and source/timestamp loss in high-level joint callbacks.
- Verified simulation lifecycle signatures and paid auto-start behavior.
- Identified Cyberwave scene export as a possible route to local physics.
- Added project overview, audit, experiment design, ignored local resource
  configuration, and a passive diagnostic for the authenticated terminal.

Unresolved: exact joint anatomy and limits, calibration values, actual simulator
actuation, account eligibility/cost, feedback producers and source clocks,
velocity/effort availability, real rates, and exposed physics parameters.
No motion commands, simulation starts, parameter changes, or characterization
experiments were performed. No success or latency results exist.

Validation: diagnostic syntax and CLI help passed. A network-free probe of the
installed SDK confirmed zero fallback, command-cache replacement, independent
inbound-state updates, and exclusion of target-only messages from measured
state. A mocked diagnostic passed metadata capture, source/reception timestamp
preservation, unsubscribe/disconnect cleanup, and credential redaction checks.
A real CLI invocation without credentials exited with the expected configuration
error before creating a client. These are software checks, not robot results.

Next milestone: run the diagnostic in the authenticated terminal, inspect its
metadata and any incoming messages, and choose a physics route with sufficient
observability before running a single-joint trajectory.

Suggested tweet (standard-length):

> Day 2 @Cyberwave: audited the SO-101 joint interface. A joint-state read can show cached commands or placeholder zeros—not actual motion. Trustworthy feedback comes before actuator characterization. Next: verify joint metadata and physics feedback.

Suggested diagram: reference → command log → actuator/physics → independent
feedback → timestamp alignment → tracking error. No experimental plots yet.
