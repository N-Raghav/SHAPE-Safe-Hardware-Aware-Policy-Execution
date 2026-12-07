"""Sweep local actuator force limits and estimate a first health signal."""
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
    if not 0 < args.seconds <= 60 or not 0 < args.amplitude <= 0.8 or not 0 < args.frequency <= 1:
        parser.error("Use seconds 0–60, amplitude 0–0.8 rad, frequency 0–1 Hz")

    scales = np.arange(1.0, 0.19, -0.1).round(2).tolist()
    results = []
    for scale in scales:
        _, metrics = run_variant(args.scene.resolve(), scale, args.seconds, args.amplitude, args.frequency)
        results.append({
            "force_scale": scale,
            "joint": "_2",
            "rmse_rad": metrics["tracking_rmse_rad"][1],
            "mae_rad": metrics["tracking_mae_rad"][1],
            "max_abs_error_rad": metrics["max_abs_error_rad"][1],
            "peak_effort_nm": metrics["peak_effort_nm"][1],
            "saturation_fraction": metrics["saturation_fraction"][1],
        })

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    output = ROOT / "data/degradation_sweep" / run_id
    output.mkdir(parents=True, exist_ok=False)
    payload = {"scene": str(args.scene.resolve()), "trajectory": {"amplitude_rad": args.amplitude, "frequency_hz": args.frequency, "duration_s": args.seconds}, "results": results}
    (output / "metrics.json").write_text(json.dumps(payload, indent=2))

    x = np.array([r["force_scale"] for r in results]) * 100
    rmse = np.rad2deg([r["rmse_rad"] for r in results])
    sat = np.array([r["saturation_fraction"] for r in results]) * 100
    fig, ax1 = plt.subplots(figsize=(9, 5.5))
    ax1.plot(x, rmse, "o-", label="Joint _2 RMSE")
    ax1.set_xlabel("Available actuator force (% of nominal)")
    ax1.set_ylabel("Tracking RMSE (degrees)")
    ax1.invert_xaxis()
    ax2 = ax1.twinx()
    ax2.plot(x, sat, "s--", color="tab:red", label="Saturation")
    ax2.set_ylabel("Saturated samples (%)")
    ax1.set_title("Local actuator capability sweep")
    lines = ax1.lines + ax2.lines
    ax1.legend(lines, [line.get_label() for line in lines], loc="upper left")
    fig.tight_layout()
    fig.savefig(output / "health_curve.png", dpi=160)
    plt.close(fig)

    print(f"Completed local degradation sweep: {output}")
    for row in results:
        print(f"{row['force_scale']:.0%}: RMSE={row['rmse_rad']:.6f} rad, saturation={row['saturation_fraction']:.3f}")


if __name__ == "__main__":
    main()
