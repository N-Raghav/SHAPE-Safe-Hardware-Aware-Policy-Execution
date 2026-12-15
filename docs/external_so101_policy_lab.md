# External SO-101 policy integration

The pick-and-place task is provided by the `external/so101-policy-lab` Git
submodule. SHAPE remains the safety layer around the policy action; the
submodule is not copied into this repository.

## Run the upstream task

```bash
cd external/so101-policy-lab
npm ci
npm run dev
```

Open the local URL and select `expert`, `act`, or `molmo` mode. The upstream
expert is only the task/policy source; it is not the SHAPE safety filter.

## SHAPE integration boundary

The upstream controller writes a six-element SO-101 joint target to MuJoCo
`data.ctrl` in this order:

```text
base, shoulder, elbow, wrist_pitch, wrist_roll, gripper
```

The integration point is immediately before that write:

```text
policy action (radians) -> SHAPE filter -> data.ctrl
```

At that boundary SHAPE should return the filtered action plus a decision
(`execute`, `retime`, or `reject`) and health telemetry. This lets us compare
the same upstream policy with and without SHAPE under injected actuator
degradation.

The submodule is pinned to a commit in `.gitmodules`; update it deliberately
with `git -C external/so101-policy-lab pull` followed by
`git add external/so101-policy-lab`.
