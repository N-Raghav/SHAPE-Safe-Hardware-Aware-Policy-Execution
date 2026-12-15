"""Run matched multi-joint residual-health cases and save one benchmark summary."""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def summarize(path: Path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    result = {"samples": len(rows), "alarms": {}}
    for family in ("effort", "velocity", "acceleration", "passive_force"):
        field = "effort_residual_ratio_{}" if family == "effort" else f"{family}_residual_ratio_{{}}"
        result[family] = {str(j): max(abs(float(row[field.format(j)])) for row in rows) for j in range(1, 7)}
    for j in range(1, 7):
        result["alarms"][str(j)] = sum(row[f"health_alarm_{j}"] == "True" for row in rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--multi-scale", type=float, default=2.0)
    parser.add_argument("--effort-noise", type=float, default=0.001)
    parser.add_argument("--velocity-noise", type=float, default=0.002)
    parser.add_argument("--acceleration-noise", type=float, default=0.2)
    parser.add_argument("--passive-noise", type=float, default=0.01)
    args = parser.parse_args()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = ROOT / "data/residual_benchmarks" / run_id
    output.mkdir(parents=True, exist_ok=False)
    cases = {
        "healthy": [],
        "force_loss": ["--actuator-force-scale", "0.4"],
        "friction_damping": ["--friction-scale", "4", "--damping-scale", "3"],
        "combined": ["--actuator-force-scale", "0.4", "--friction-scale", "4", "--damping-scale", "3"],
    }
    summary = {"scene": str(args.scene.resolve()), "seconds": args.seconds, "multi_scale": args.multi_scale, "cases": {}}
    common = [sys.executable, str(ROOT / "scripts/run_safe_execution.py"), "--scene", str(args.scene.resolve()), "--seconds", str(args.seconds), "--multi-joint", "--multi-scale", str(args.multi_scale), "--bypass-filter", "--effort-sensor-noise-sigma", str(args.effort_noise), "--velocity-residual-noise-sigma", str(args.velocity_noise), "--acceleration-residual-noise-sigma", str(args.acceleration_noise), "--passive-residual-noise-sigma", str(args.passive_noise)]
    for name, extra in cases.items():
        completed = subprocess.run(common + extra, cwd=ROOT, text=True, capture_output=True, check=True)
        match = re.search(r"Completed safe local execution: (.+)", completed.stdout)
        if not match:
            raise RuntimeError(f"Could not find output path for {name}: {completed.stdout}")
        telemetry = Path(match.group(1).strip()) / "telemetry.csv"
        summary["cases"][name] = {"telemetry": str(telemetry), **summarize(telemetry)}
        print(completed.stdout.strip().splitlines()[-3])
    (output / "benchmark.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved residual benchmark: {output / 'benchmark.json'}")


if __name__ == "__main__":
    main()
