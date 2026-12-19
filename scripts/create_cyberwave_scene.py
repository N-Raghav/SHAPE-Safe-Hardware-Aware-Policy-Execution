"""Create/reprovision the SHAPE SO-101 Cyberwave scene with the Python SDK.

The script uses the existing authenticated resources by default. Optional
asset keys can be supplied for a fresh environment when those assets exist in
the workspace catalog.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from cyberwave import Cyberwave

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment-id", help="existing Cyberwave environment UUID")
    parser.add_argument("--arm-twin-id", help="existing SO-101 twin UUID")
    parser.add_argument("--create-environment", action="store_true")
    parser.add_argument("--name", default="SHAPE SO-101 Pick Place")
    parser.add_argument("--arm-asset", default="the-robot-studio/so101")
    parser.add_argument("--object-asset", help="catalog asset key for the red object")
    parser.add_argument("--target-asset", help="catalog asset key for the green target")
    args = parser.parse_args()

    if not os.getenv("CYBERWAVE_API_KEY"):
        raise SystemExit("CYBERWAVE_API_KEY is required in the authenticated terminal")

    resources_path = ROOT / ".local/resources.json"
    resources = json.loads(resources_path.read_text()) if resources_path.exists() else {}
    environment_id = args.environment_id or resources.get("environment_id")
    arm_twin_id = args.arm_twin_id or resources.get("twin_id")

    cw = Cyberwave(
        mode="playground",
        workspace_id=resources.get("workspace_id"),
        environment_id=environment_id,
    )

    if args.create_environment:
        env = cw.environments.create(name=args.name, description="SHAPE reproducible SO-101 pick-and-place scene")
        environment_id = str(getattr(env, "id", None) or getattr(env, "uuid", None))
        print(f"Created environment: {environment_id}")

    if not environment_id:
        raise SystemExit("Provide --environment-id or configure .local/resources.json")

    # Reuse the existing arm when targeting the current Cyberwave environment;
    # otherwise instantiate the requested catalog asset in the new environment.
    if arm_twin_id and not args.create_environment:
        arm = cw.twin(twin_id=arm_twin_id, environment_id=environment_id)
    else:
        arm = cw.twin(args.arm_asset, environment_id=environment_id)

    arm.edit_position(x=0.35, y=-0.30, z=0.80)
    arm.edit_rotation(yaw=0)
    print(f"Configured SO-101 arm in environment {environment_id}")

    for key, position, label in (
        (args.object_asset, (0.50, -0.40, 0.835), "object"),
        (args.target_asset, (0.62, -0.25, 0.804), "target"),
    ):
        if not key:
            continue
        prop = cw.twin(key, environment_id=environment_id)
        prop.edit_position(x=position[0], y=position[1], z=position[2])
        print(f"Configured {label} asset {key}")

    print("Scene configuration complete. Open the environment in Cyberwave and press SIMULATE.")
    cw.disconnect()


if __name__ == "__main__":
    main()
