"""Long-horizon SHAPE campaigns: one arm, many pick-and-places back to back.

Covers the "over time" half of the Day 1 problem statement:
  * thermal: servo temperature carries over between episodes (with an idle gap that cools
    it analytically), so heat builds up across a shift; the STS3215-style cut-off makes a
    joint go limp if it gets too hot;
  * wear: degradation can grow every cycle (e.g. bearing friction rising), and SHAPE's
    per-episode health index is trended to predict when it will cross a failure threshold
    (remaining useful life, RUL).

  python scripts/shape_campaign.py --scenario cooling_loss --episodes 40
  python scripts/shape_campaign.py --scenario elbow_wear --episodes 40
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shape_benchmark import DEFAULT_MODEL, ROOT, SHORT, run_episode  # noqa: E402
from so101_task import Faults, JointFault  # noqa: E402
from thermal import ThermalParams  # noqa: E402


def scenario_faults(name, k):
    """Faults for cycle k (0-based) of a scenario."""
    if name == "healthy":
        return Faults()
    if name == "cooling_loss":          # elbow and shoulder heat path degraded (blocked airflow)
        return Faults((JointFault(1, cooling_scale=3.0), JointFault(2, cooling_scale=3.0)))
    if name == "elbow_wear":            # bearing wear: friction and damping grow every cycle
        return Faults((JointFault(2, friction_scale=1.0 + 0.25 * k, damping_scale=1.0 + 0.08 * k),))
    if name == "wear_and_heat":         # both, on the shoulder
        return Faults((JointFault(1, friction_scale=1.0 + 0.2 * k, damping_scale=1.0 + 0.06 * k, cooling_scale=2.5),))
    raise ValueError(name)


SCENARIOS = ("healthy", "cooling_loss", "elbow_wear", "wear_and_heat")
FAULTED = {"healthy": [], "cooling_loss": [1, 2], "elbow_wear": [2], "wear_and_heat": [1]}


def cool(temp, gap_s, p=ThermalParams()):
    tau = p.r_th * p.c_th
    return p.t_amb + (np.asarray(temp) - p.t_amb) * np.exp(-gap_s / tau)


def run_campaign(args_tuple):
    scenario, mode, episodes, task, gap_s, config, policy_ov = args_tuple
    temp = None
    rows = []
    for k in range(episodes):
        res = run_episode((str(DEFAULT_MODEL), config, "clean", mode, k, False,
                           {"faults": scenario_faults(scenario, k), "thermal": True, "t0": temp, **policy_ov}, task))
        temp = cool(res["final_temp"], gap_s)
        rows.append({"cycle": k, "scenario": scenario, "mode": mode, **{key: res[key] for key in (
            "success", "aborted_by_fallback", "duration_s", "max_temp", "thermal_trips", "thermal_trip_pct",
            "mean_loss", "min_capability", "worst_track_rad", "worst_over_limit_pct", "fallback_reason",
            "wear_resistance_nm", "chunk_decisions")}, "true_resistance_nm": true_resistance(scenario, k)})
    return rows


NOMINAL_F, NOMINAL_B = 0.052, 0.6   # SO101.xml frictionloss / damping for the arm joints


def true_resistance(scenario, k):
    """Ground-truth extra resistive torque at 1 rad/s on the worst joint (for scoring RUL)."""
    worst = 0.0
    for f in scenario_faults(scenario, k).joints:
        worst = max(worst, (f.friction_scale - 1) * NOMINAL_F + (f.damping_scale - 1) * NOMINAL_B)
    return worst


def wear_index(row, joints):
    """SHAPE's identified extra resistance at 1 rad/s (Nm) on the scenario's worst joint."""
    js = joints or list(range(5))
    return float(np.max([row["wear_resistance_nm"][j] for j in js]))


def predict_crossing(cycles, wear, threshold):
    """Linear trend over all cycles so far -> predicted cycle where wear reaches threshold."""
    if len(cycles) < 4:
        return None
    slope, icpt = np.polyfit(np.asarray(cycles, float), np.asarray(wear, float), 1)
    if slope <= 1e-6:
        return None
    return float((threshold - icpt) / slope)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=SCENARIOS)
    p.add_argument("--modes", nargs="+", default=["bypass", "aware"])
    p.add_argument("--episodes", type=int, default=40)
    p.add_argument("--task", default="standard", choices=["standard", "wide", "round_trip"])
    p.add_argument("--gap", type=float, default=2.0, help="idle seconds between episodes")
    p.add_argument("--eol", type=float, default=1.2, help="extra resistance (Nm at 1 rad/s) treated as end of life")
    p.add_argument("--config", type=Path, default=ROOT / "configs/safety_limits_calibrated.yaml")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--policy", choices=["expert", "act"], default="expert")
    p.add_argument("--act-ckpt", type=Path, help="policy checkpoint (default: models/act_state/act_state.pkl)")
    p.add_argument("--out", type=Path, default=ROOT / "results/shape_campaign")
    p.add_argument("--llm-backend", choices=["rules", "openai"], default="rules",
                   help="llm mode: rule-based reasoner or an OpenAI-compatible endpoint (SHAPE_LLM_* env vars)")
    a = p.parse_args()
    policy_ov = {} if a.policy == "expert" else {"policy": "act", **({"act_ckpt": str(a.act_ckpt)} if a.act_ckpt else {})}
    if a.llm_backend == "openai":
        policy_ov["llm_backend"] = "openai"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = a.out / f"{stamp}_{a.policy}_{os.getpid()}"     # unique even when two runs start in the same second
    out.mkdir(parents=True)
    jobs = [(s, m, a.episodes, a.task, a.gap, str(a.config), policy_ov) for s in a.scenarios for m in a.modes]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        results = list(pool.map(run_campaign, jobs))
    rows = [r for rs in results for r in rs]
    (out / "cycles.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    summary = {}
    for s in a.scenarios:
        for m in a.modes:
            g = [r for r in rows if r["scenario"] == s and r["mode"] == m]
            joints = FAULTED[s]
            wear = [wear_index(r, joints) for r in g]
            truth = [r["true_resistance_nm"] for r in g]
            actual = next((r["cycle"] for r, w in zip(g, truth) if w >= a.eol), None)   # true end of life
            preds = {}
            if actual is not None:
                for at in (actual // 2, (3 * actual) // 4):
                    if at >= 4:
                        pc = predict_crossing([r["cycle"] for r in g[:at + 1]], wear[:at + 1], a.eol)
                        preds[f"at_cycle_{at}"] = None if pc is None else round(pc, 1)
            id_err = [abs(w - t) for w, t in zip(wear, truth) if t > 0.1]
            first_fail = next((r["cycle"] for r in g if not r["success"]), None)
            summary[f"{s}/{m}"] = {
                "success_rate": float(np.mean([r["success"] for r in g])),
                "first_failure_cycle": first_fail,
                "safe_stops": int(sum(r["aborted_by_fallback"] for r in g)),
                "thermal_trips": int(sum(r["thermal_trips"] for r in g)),
                "peak_temp_c": {SHORT[j]: round(max(r["max_temp"][j] for r in g), 1) for j in range(6)},
                "time_over_torque_limit_pct": round(float(np.mean([r["worst_over_limit_pct"] for r in g])), 2),
                "wear_est_first_last_nm": [round(wear[0], 3), round(wear[-1], 3)],
                "wear_true_last_nm": round(truth[-1], 3),
                "wear_id_mean_abs_err_nm": round(float(np.mean(id_err)), 3) if id_err else None,
                "true_end_of_life_cycle": actual,
                "predicted_end_of_life": preds,
                "mean_duration_s": round(float(np.mean([r["duration_s"] for r in g])), 2),
                "chunk_decisions": {k: int(sum(r["chunk_decisions"][k] for r in g)) for k in ("execute", "retime", "reject")},
            }
    (out / "summary.json").write_text(json.dumps({"episodes": a.episodes, "task": a.task, "gap_s": a.gap, "policy": a.policy,
                                                  "eol_nm": a.eol, "cells": summary,
                                                  "wall_s": round(time.time() - t0, 1)}, indent=2))
    for k, v in summary.items():
        print(f"{k:24s} succ={v['success_rate']:.2f} first_fail={v['first_failure_cycle']} trips={v['thermal_trips']} "
              f"stops={v['safe_stops']} peakT={v['peak_temp_c']} wear={v['wear_est_first_last_nm']} (true {v['wear_true_last_nm']}, "
              f"err {v['wear_id_mean_abs_err_nm']}) EOL true={v['true_end_of_life_cycle']} pred={v['predicted_end_of_life']} chunks={v['chunk_decisions']}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
