"""Read existing metadata and optionally listen; never start a sim or command motion."""
from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
from pathlib import Path
import queue
import time
import uuid
from datetime import datetime, timezone
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[1]


def clean(value):
    """Keep local reports free of credential fields and the current API key."""
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(k): ("[redacted]" if any(s in str(k).lower() for s in
                ("token", "password", "secret", "api_key", "authorization"))
                else clean(v)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, str):
        secret = os.getenv("CYBERWAVE_API_KEY")
        return value.replace(secret, "[redacted]") if secret else value
    return value


def inspect_call(call):
    try:
        return {"ok": True, "value": clean(call())}
    except Exception as exc:
        # Do not serialize exception bodies, request headers, or signed URLs.
        return {"ok": False, "error_type": type(exc).__name__,
                "status": getattr(exc, "status", getattr(exc, "status_code", None))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / ".local/resources.json")
    parser.add_argument("--listen-seconds", type=float, default=0,
                        help="Passive MQTT capture duration (0–60 seconds).")
    args = parser.parse_args()
    if not math.isfinite(args.listen_seconds) or not 0 <= args.listen_seconds <= 60:
        parser.error("--listen-seconds must be between 0 and 60")
    if version("cyberwave") != "0.7.6":
        parser.error("This diagnostic was audited for cyberwave==0.7.6; review a changed SDK first.")
    if not os.getenv("CYBERWAVE_API_KEY"):
        parser.error("CYBERWAVE_API_KEY is unavailable. Run in your authenticated terminal; do not paste it into chat.")
    config = json.loads(args.config.read_text()) if args.config.exists() else {}
    for key in ("workspace_id", "environment_id", "twin_id"):
        config[key] = os.getenv("CYBERWAVE_" + key.upper()) or config.get(key)
        if not config[key]:
            parser.error(f"Missing {key}: configure an existing resource, not a new one.")
        try:
            uuid.UUID(config[key])
        except (ValueError, TypeError):
            parser.error(f"{key} must be an existing resource UUID")

    from cyberwave import Cyberwave

    # Avoid upstream exception logs dumping request/response data.
    logging.getLogger("cyberwave").setLevel(logging.CRITICAL)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    output = ROOT / "data/diagnostics" / run_id
    output.mkdir(parents=True, exist_ok=False)
    report = {"sdk_version": version("cyberwave"), "run_id": run_id,
              "purpose": "Read-only metadata and passive feedback; no actuator experiment",
              "checks": {}, "feedback_messages": 0}
    cw = Cyberwave(mode="playground", environment_id=config["environment_id"],
                   workspace_id=config["workspace_id"])
    topic = None
    try:
        twin = cw.twins.get_raw(config["twin_id"])
        if str(twin.environment_uuid) != config["environment_id"]:
            raise ValueError("Existing twin is not in the configured environment")
        report["checks"]["twin"] = {"ok": True, "value": clean(twin)}
        checks = {
            "asset": lambda: cw.assets.get(twin.asset_uuid),
            "calibration": lambda: cw.twins.get_calibration(config["twin_id"]),
            "environment_schema": lambda: cw.environments.get_universal_schema_json(config["environment_id"]),
            "mujoco_preflight": lambda: cw.environments.simulations.preflight(config["environment_id"], backend="mujoco"),
            "active_simulations": lambda: [sim.raw for sim in cw.environments.simulations.list(config["environment_id"])],
        }
        for name, call in checks.items():
            result = inspect_call(call)
            report["checks"][name] = result
            print(name + ": " + ("read successfully" if result["ok"] else result["error_type"]))

        if args.listen_seconds:
            messages = queue.SimpleQueue()

            def receive(payload):
                messages.put({"received_monotonic_ns": time.monotonic_ns(),
                              "received_wall_ns": time.time_ns(),
                              "payload": copy.deepcopy(payload)})

            topic = f"{cw.config.topic_prefix or ''}cyberwave/joint/{config['twin_id']}/update"
            cw.mqtt.connect()
            if not cw.mqtt.connected:
                raise ConnectionError("MQTT did not connect")
            cw.mqtt.subscribe(topic, receive, subscriber_key="research-passive-audit")
            subscribe_deadline = time.monotonic() + 10
            while not cw.mqtt.is_subscribed(topic):
                if time.monotonic() >= subscribe_deadline:
                    raise TimeoutError("MQTT subscription was not acknowledged")
                time.sleep(0.05)
            report["mqtt_connected_and_subscribed"] = True
            print(f"Listening passively for {args.listen_seconds:g}s; no commands will be sent.")
            deadline = time.monotonic() + args.listen_seconds
            with (output / "joint_messages.jsonl").open("x") as stream:
                while time.monotonic() < deadline:
                    try:
                        row = messages.get(timeout=min(0.25, max(0.001, deadline - time.monotonic())))
                    except queue.Empty:
                        continue
                    stream.write(json.dumps(clean(row), allow_nan=False) + "\n")
                    stream.flush()
                    report["feedback_messages"] += 1
        report["status"] = "completed"
    except KeyboardInterrupt:
        report["status"] = "interrupted"
    except Exception as exc:
        report["status"] = "failed"
        report["error_type"] = type(exc).__name__
        print("Diagnostic failed: " + type(exc).__name__)
    finally:
        try:
            if topic:
                cw.mqtt.unsubscribe(topic, subscriber_key="research-passive-audit")
        finally:
            cw.disconnect()
            with (output / "metadata.json").open("x") as stream:
                json.dump(clean(report), stream, indent=2, allow_nan=False)
        print(f"Local report: {output}")
        print(f"Inbound messages: {report['feedback_messages']} (not yet validated as physical feedback)")
    return 1 if report["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
