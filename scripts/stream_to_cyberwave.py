"""Stream a SHAPE benchmark episode, in real time, to the Cyberwave twin via the local bridge.

Runs the exact benchmark code path (same task, faults, SHAPE layer) and POSTs every
policy tick to run_cyberwave_bridge.py, which publishes it to the twin over MQTT.

  # terminal 1
  export CYBERWAVE_API_KEY=...
  .venv/bin/python scripts/run_cyberwave_bridge.py
  # terminal 2: same fault, without then with SHAPE
  .venv/bin/python scripts/stream_to_cyberwave.py --condition global_wear --task wide --mode bypass
  .venv/bin/python scripts/stream_to_cyberwave.py --condition global_wear --task wide --mode aware

--dry-run prints the payloads instead of sending them (no bridge needed).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shape_benchmark import CONDITIONS, DEFAULT_MODEL, ROOT, SHORT, TICK_STEPS, run_episode  # noqa: E402


class Streamer:
    def __init__(self, url, send, realtime, every, dry_run):
        self.url, self.send, self.realtime, self.every, self.dry = url, send, realtime, every, dry_run
        self.n = self.sent = self.errors = 0
        self.t0 = None
        self.counts = {"execute": 0, "retime": 0, "reject": 0, "fallback": 0}

    def __call__(self, m, d, r, raw, cmd, status, monitor, fault_on, t, allowance=None):
        self.counts[status] += 1
        self.n += 1
        if self.t0 is None:
            self.t0 = time.monotonic()
        if self.realtime:  # pace to simulated time so the twin moves at real speed
            lag = t - (time.monotonic() - self.t0)
            if lag > 0:
                time.sleep(lag)
        if (self.n - 1) % self.every:
            return
        positions = (cmd if self.send == "command" else d.qpos[r.qid]).tolist()
        payload = {
            "timestamp": time.time(),
            "source": "shape_benchmark",
            "positions": positions,
            "velocities": d.qvel[r.vid].tolist(),
            "efforts": d.actuator_force[r.act].tolist(),
            "shape": {
                "decision": status,
                "safety_clamp_active": status != "execute",
                "fault_active": bool(fault_on),
                "capability": {SHORT[j]: round(float(monitor.capability[j]), 3) for j in range(6)},
                "alarm": [SHORT[j] for j in range(6) if monitor.alarm[j]],
                "fallback": monitor.fallback_reason,
                "tracking_error_rad": round(float(np.abs(cmd - d.qpos[r.qid])[:5].max()), 4),
                "torque_limit_frac": None if allowance is None else {SHORT[j]: round(float(allowance[j]), 3) for j in range(6)},
                "stats": dict(self.counts),
            },
        }
        if self.dry:
            if self.sent < 3 or self.n % 100 == 0:
                print(json.dumps(payload))
            self.sent += 1
            return
        req = urllib.request.Request(self.url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            urllib.request.urlopen(req, timeout=0.5).close()
            self.sent += 1
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            self.errors += 1
            if self.errors == 1:
                print(f"warning: could not reach the bridge at {self.url} (is run_cyberwave_bridge.py running?)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--condition", default="global_wear", choices=list(CONDITIONS))
    p.add_argument("--task", default="wide", choices=["standard", "wide", "round_trip"])
    p.add_argument("--mode", default="aware", choices=["bypass", "static", "adaptive", "aware"])
    p.add_argument("--episode", type=int, default=3)
    p.add_argument("--config", type=Path, default=ROOT / "configs/safety_limits_calibrated.yaml")
    p.add_argument("--url", default="http://127.0.0.1:8765/action")
    p.add_argument("--send", choices=["measured", "command"], default="measured",
                   help="measured: the twin mirrors what the arm did; command: what it was told")
    p.add_argument("--every", type=int, default=1, help="send every Nth policy tick (1 = ~28.6 Hz)")
    p.add_argument("--no-realtime", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    s = Streamer(a.url, a.send, not a.no_realtime, a.every, a.dry_run)
    print(f"Streaming {a.condition}/{a.task}/{a.mode} episode {a.episode} at {1 / (TICK_STEPS * 0.005) / a.every:.1f} Hz ...")
    res = run_episode((str(DEFAULT_MODEL), str(a.config), a.condition, a.mode, a.episode, False, {"on_tick": s}, a.task))
    outcome = "SUCCESS" if res["success"] else "SAFE STOP" if res["aborted_by_fallback"] else "FAILED"
    print(f"{outcome} in {res['duration_s']:.1f} s | worst tracking error {res['worst_track_rad']:.2f} rad | "
          f"sent {s.sent}, errors {s.errors} | gate {s.counts}")


if __name__ == "__main__":
    main()
