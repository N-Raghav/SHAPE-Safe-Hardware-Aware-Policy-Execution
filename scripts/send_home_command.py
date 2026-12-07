"""Send one explicit SO-101 home target to an existing Cyberwave simulation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
HOME = {f"_{i}": 0.0 for i in range(1, 7)}  # radians, model zero configuration


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / ".local/resources.json")
    parser.add_argument("--wait", type=float, default=2.0,
                        help="Seconds between command retries / final wait")
    parser.add_argument("--retries", type=int, default=3,
                        help="Number of absolute home commands to send")
    args = parser.parse_args()
    if not os.getenv("CYBERWAVE_API_KEY"):
        parser.error("CYBERWAVE_API_KEY is required; run this in your authenticated terminal")
    if not 0 <= args.wait <= 10:
        parser.error("--wait must be between 0 and 10 seconds")
    if not 1 <= args.retries <= 5:
        parser.error("--retries must be between 1 and 5")
    config = json.loads(args.config.read_text())
    for key in ("workspace_id", "environment_id", "twin_id"):
        config[key] = os.getenv("CYBERWAVE_" + key.upper()) or config[key]

    from cyberwave import Cyberwave

    cw = Cyberwave(mode="simulation", workspace_id=config["workspace_id"],
                   environment_id=config["environment_id"])
    try:
        twin = cw.twins.get_raw(config["twin_id"])
        if str(twin.environment_uuid) != str(config["environment_id"]):
            raise RuntimeError("Configured twin is not in the configured environment")
        active = cw.environments.simulations.get_active(config["environment_id"])
        if active is None or active.status != "running":
            raise RuntimeError("No running simulation found; refusing to start one automatically")
        # Re-bind the SDK to the already-running MuJoCo runtime. The active-run
        # check above prevents this from silently starting a new cloud run.
        cw.affect("simulation", environment_id=config["environment_id"])
        arm = cw.twin(twin_id=config["twin_id"])
        names = arm.joints.list()
        if names and set(names) != set(HOME):
            raise RuntimeError(f"Unexpected controllable joints: {names}")
        for attempt in range(1, args.retries + 1):
            arm.joints.set(HOME, degrees=False, mode="absolute", timestamp=time.time())
            print(f"Sent home target attempt {attempt}/{args.retries} to simulation {active.simulation_id}")
            if attempt < args.retries:
                time.sleep(args.wait)
        print(f"Home target: {HOME}")
        print("The Cyberwave viewport should move toward the zero-angle model pose.")
        if args.wait:
            time.sleep(args.wait)
        return 0
    finally:
        cw.disconnect()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Home command refused: {type(exc).__name__}: {exc}")
        raise SystemExit(1) from None
