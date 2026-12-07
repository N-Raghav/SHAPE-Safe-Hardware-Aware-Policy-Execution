# Health-aware execution of learned robot policies

Research project in the Cyberwave hardware cohort, initially using an SO-101.
The project name is not finalized.

Research question: can continuously estimated hardware capabilities improve the
execution of frozen manipulation policies, reducing constraint violations and
improving reliability with little additional latency?

The current milestone is much smaller: establish a trustworthy joint-command
and actual-state feedback pipeline, then characterize nominal actuator tracking.
No health estimator, safety filter, VLA integration, or characterization result
exists yet. This is experimental research, not a certified safety system.

## Current setup

Existing Python 3.12 `.venv`, with `cyberwave==0.7.6`. Preserve it. The existing
workspace, environment, and SO-101 twin are configured in ignored
`.local/resources.json`; `configs/resources.example.json` is the public template.
The API key must already be present as `CYBERWAVE_API_KEY` in the executing shell.
Never put it in source code, output, or chat.

## Next step: read-only diagnostic

Run in the already-authenticated terminal:

```bash
cd ~/Cyberwave
.venv/bin/python scripts/inspect_joint_pipeline.py --listen-seconds 15
```

This reads the existing twin, asset, calibration, composed schema, MuJoCo
preflight, and active simulation list. It optionally captures inbound MQTT joint
messages without issuing motion or starting/stopping simulation resources.
It explicitly selects the non-live runtime at construction, without `affect()`.
It creates a new local directory under `data/diagnostics/` for each run.

Zero messages is a valid diagnostic outcome, not a zero-position measurement.
The report is private local data; review it before sharing publicly. These are
SDK-delivered payloads, not packet-level captures; freshness and producer identity
still need verification. No tracking metrics are computed from this diagnostic.

See [SDK audit and experiment proposal](docs/cyberwave_integration.md) and
[development log](docs/development_log.md).

## Research direction

Local simulation is the selected route. MuJoCo 3.17.0 is installed in the existing
virtual environment. Export and compile the existing scene from the authenticated
terminal (no cloud simulation starts or motion commands):

```bash
cd ~/Cyberwave
.venv/bin/python scripts/export_local_scene.py
```

The script saves a new immutable archive and extracted model under `data/scenes/`,
then writes `model_inspection.json`. Export may take up to two minutes for the
server to prepare the scene; this is not a running cloud physics simulation.
Account-side export billing has not been independently established.

The visualization path is local MuJoCo state → Cyberwave simulation state →
existing browser view. Local qpos/qvel and actuator forces remain the measurement
source. `scripts/run_local_hold.py` runs a fixed-target hold test and optionally
publishes actual simulated state at up to 20 Hz on a background worker:

```bash
.venv/bin/python scripts/run_local_hold.py --scene /path/to/export/scene/mujoco_scene.xml --mirror
```

Run this from the authenticated terminal. Omit `--mirror` for an entirely offline,
unpaced run. Mirrored runs pace physics against wall time; neither real-time
deadlines nor browser delivery are guaranteed. The exact topic is the existing
twin's joint update channel, marked `source_type="sim"`, `as_targets=False`.
No live mode, cloud simulation start, or browser control input is used. Refuse
to mirror when a cloud simulation is active. Avoid other publishers or browser
physics competing with this local state source. Browser rendering is still
unverified. Select the simulation view without starting a cloud run.

The hold test initializes the exported default joint positions, keeps their
position targets fixed, and steps local physics. It records every physics step
to CSV and writes a plot and summary under a fresh `data/local_hold/` directory.
It stops on contacts, joint-limit crossings, nonfinite state, or MuJoCo warnings.
It is a simulation plumbing check, not a calibrated physical actuator baseline.

## Send the home target to the running simulation

With the existing Cyberwave environment already in **Simulate** and reporting a
running simulation, run:

```bash
.venv/bin/python scripts/send_home_command.py
```

This sends one absolute target to `_1` through `_6`, all `0.0` radians. It uses
`source_type="sim_tele"`, verifies an active simulation, and refuses to start
one or switch to live hardware. The viewport should move toward the model's
zero-angle pose.

## Local actuator health experiment

Run the same shoulder-lift trajectory against local actuator variants:

```bash
.venv/bin/python scripts/run_health_tracking.py \
  --scene data/scenes/20261207T022858Z-92a78ec7/scene/mujoco_scene.xml \
  --amplitude 0.7 --frequency 0.5
```

This compares nominal, 60%, and 30% actuator force bounds and writes raw CSV,
metrics, and a comparison plot under `data/health_tracking/`. It changes only
local MuJoCo copies; it does not modify or upload the Cyberwave twin.

1. Telemetry and healthy actuator characterization.
2. Interpretable online capability estimation with uncertainty.
3. A digital twin reflecting current capability.
4. Prediction and feasibility checks for future action chunks.
5. Minimal action correction and frozen-policy comparison.

Monitoring records behavior; health estimation identifies condition changes;
capability estimation describes executable motion; predictive maintenance
predicts future maintenance needs; runtime filtering intervenes on commands.
These are separate problems. Payload, contact, heat, and model error can affect
tracking without permanent degradation. Remaining useful life is out of scope.

Keep estimation asynchronous from policy inference and run the critical loop
near the hardware. Preserve manufacturer protections. Start with scripted
trajectories and simple models before introducing learning.

## Existing files

The four original diagnostics remain unchanged. `test_connection.py` can create
resources; do not use it for this read-only audit. Three original scripts contain
private resource identifiers and are ignored for future public version control.
The upstream `cyberwave-python/` checkout is preserved as reference material.
