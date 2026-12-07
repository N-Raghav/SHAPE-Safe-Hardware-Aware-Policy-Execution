"""Sweep joint friction while holding actuator output nominal in MuJoCo."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from datetime import datetime, timezone
import uuid

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_health_tracking import run_variant

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--amplitude", type=float, default=0.7)
    parser.add_argument("--frequency", type=float, default=0.5)
    args = parser.parse_args()
    scales = [1, 2, 4, 8, 16]
    results = []
    for scale in scales:
        _, metrics = run_variant(args.scene.resolve(), 1.0, args.seconds, args.amplitude, args.frequency, friction_scale=scale)
        results.append({"friction_scale": scale, "rmse_rad": metrics["tracking_rmse_rad"][1], "mae_rad": metrics["tracking_mae_rad"][1], "max_abs_error_rad": metrics["max_abs_error_rad"][1], "peak_effort_nm": metrics["peak_effort_nm"][1], "saturation_fraction": metrics["saturation_fraction"][1]})

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    output = ROOT / "data/friction_sweep" / run_id
    output.mkdir(parents=True, exist_ok=False)
    payload = {"scene": str(args.scene.resolve()), "trajectory": {"amplitude_rad": args.amplitude, "frequency_hz": args.frequency, "duration_s": args.seconds}, "results": results}
    (output / "metrics.json").write_text(json.dumps(payload, indent=2))

    x = np.array([r["friction_scale"] for r in results])
    rmse = np.rad2deg([r["rmse_rad"] for r in results])
    sat = np.array([r["saturation_fraction"] for r in results]) * 100
    fig, ax1 = plt.subplots(figsize=(9, 5.5))
    ax1.plot(x, rmse, "o-", label="Joint _2 RMSE")
    ax1.set_xlabel("Joint friction (% of nominal)")
    ax1.set_ylabel("Tracking RMSE (degrees)")
    ax1.set_xscale("log", base=2)
    ax2 = ax1.twinx()
    ax2.plot(x, sat, "s--", color="tab:red", label="Saturation")
    ax2.set_ylabel("Saturated samples (%)")
    ax1.set_title("Local friction degradation sweep")
    lines = ax1.lines + ax2.lines
    ax1.legend(lines, [line.get_label() for line in lines], loc="upper left")
    fig.tight_layout()
    fig.savefig(output / "friction_curve.png", dpi=160)
    plt.close(fig)
    print(f"Completed local friction sweep: {output}")
    for row in results:
        print(f"{row['friction_scale']}x: RMSE={row['rmse_rad']:.6f} rad, saturation={row['saturation_fraction']:.3f}")


if __name__ == "__main__":
    main()
