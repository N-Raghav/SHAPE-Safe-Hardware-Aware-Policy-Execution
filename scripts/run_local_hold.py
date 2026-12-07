"""Local SO-101 hold test; optionally mirror simulated state to Cyberwave."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import threading
import time
import uuid
from datetime import datetime, timezone

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def connect_mirror(client):
    transport = client.mqtt
    transport.connect()
    if not transport.connected:
        raise ConnectionError("MQTT did not connect; local mirrored run not started")
    return transport


def publish_snapshot(transport, twin_id, snapshot, run_id):
    if not transport.connected:
        raise ConnectionError("MQTT disconnected; mirroring stopped")
    topic = f"{transport.topic_prefix}cyberwave/joint/{twin_id}/update"
    accepted = transport.publish(topic, {
        "positions": snapshot[0], "velocities": snapshot[1], "efforts": snapshot[2],
        "timestamp": snapshot[3], "source_type": "sim",
        "source_subtype": "local_mujoco_hold", "session_id": run_id,
    })
    if not accepted:
        raise ConnectionError("MQTT refused the state publication")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--mirror", action="store_true", help="Publish actual simulated state, never hardware commands")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or not 0 < args.seconds <= 60:
        parser.error("Duration must be greater than 0 and at most 60 seconds")
    if args.mirror and not os.getenv("CYBERWAVE_API_KEY"):
        parser.error("Run --mirror in your authenticated terminal")
    scene = args.scene.resolve()
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    if (model.nq, model.nv, model.nu, model.njnt) != (6, 6, 6, 6):
        raise ValueError("Expected only the six-joint SO-101")
    config = json.loads((ROOT / ".local/resources.json").read_text())
    prefix = config["twin_id"].replace("-", "") + "__"
    names = [f"_{i}" for i in range(1, 7)]
    joints = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, prefix+n) for n in names]
    if min(joints) < 0:
        raise ValueError("Scene joint names do not match the configured existing twin")
    qids = model.jnt_qposadr[joints]
    vids = model.jnt_dofadr[joints]
    actuators = []
    for j in joints:
        matches = [i for i in range(model.nu) if model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT and model.actuator_trnid[i, 0] == j]
        if len(matches) != 1:
            raise ValueError("Expected one direct actuator per joint")
        a = matches[0]
        if (not model.actuator_forcelimited[a] or not model.actuator_ctrllimited[a]
                or not np.allclose(model.actuator_gear[a], [1, 0, 0, 0, 0, 0])
                or model.actuator_gainprm[a, 0] <= 0
                or not np.isclose(model.actuator_biasprm[a, 1], -model.actuator_gainprm[a, 0])):
            raise ValueError("Expected bounded unit-gear position actuators")
        actuators.append(a)
    target = data.qpos[qids].copy()
    for index, (j, a) in enumerate(zip(joints, actuators)):
        if not model.jnt_limited[j] or not model.jnt_range[j, 0] < target[index] < model.jnt_range[j, 1]:
            raise ValueError("Initial position must be inside verified model limits")
        if not model.actuator_ctrlrange[a, 0] <= target[index] <= model.actuator_ctrlrange[a, 1]:
            raise ValueError("Initial control target out of range")
        data.ctrl[a] = target[index]
    mujoco.mj_forward(model, data)
    if data.ncon:
        raise ValueError("Initial configuration contains contacts; inspect before running")

    client = None
    if args.mirror:
        from cyberwave import Cyberwave
        client = Cyberwave(mode="playground", workspace_id=config["workspace_id"], environment_id=config["environment_id"])
        try:
            twin = client.twins.get_raw(config["twin_id"])
            if str(twin.environment_uuid) != config["environment_id"]:
                raise ValueError("Twin/environment mismatch")
            if client.environments.simulations.list(config["environment_id"]):
                raise ValueError("A cloud simulation is active; refusing competing state producers")
            transport = connect_mirror(client)
            print("MQTT connected. Starting local physics with simulated-state mirroring.")
        except Exception:
            client.disconnect()
            raise

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    output = ROOT / "data/local_hold" / run_id
    output.mkdir(parents=True, exist_ok=False)
    pending = queue.Queue(maxsize=1)
    stop = threading.Event()
    mirror_stats = {"locally_accepted_messages": 0, "error_type": None}

    def publish():
        while not stop.is_set():
            try:
                snapshot = pending.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                publish_snapshot(transport, config["twin_id"], snapshot, run_id)
                mirror_stats["locally_accepted_messages"] += 1
            except Exception as exc:
                mirror_stats["error_type"] = type(exc).__name__
                return

    worker = threading.Thread(target=publish, daemon=True) if client else None
    if worker:
        worker.start()
    rows = []
    start = time.monotonic()
    next_publish = 0.0
    status = "completed"
    try:
        with (output / "samples.csv").open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["simulation_time", "reception_monotonic_ns", "wall_time_ns", "joint_id", "target_rad", "position_rad", "velocity_rad_s", "actuator_torque_nm", "tracking_error_rad", "contacts"])
            for _ in range(math.ceil(args.seconds / model.opt.timestep)):
                if mirror_stats["error_type"]:
                    raise ConnectionError("Mirroring failed; inspect the saved summary")
                mujoco.mj_step(model, data)
                # Refresh forces at the integrated state so all logged fields share a time.
                mujoco.mj_forward(model, data)
                q = data.qpos[qids].copy()
                v = data.qvel[vids].copy()
                effort = data.qfrc_actuator[vids].copy()
                if not np.all(np.isfinite(np.r_[q, v, effort])) or any(w.number for w in data.warning):
                    raise RuntimeError("Nonfinite state or MuJoCo warning")
                if data.ncon or np.any(q < model.jnt_range[joints, 0]) or np.any(q > model.jnt_range[joints, 1]):
                    raise RuntimeError("Contact or joint-limit crossing; inspect model before continuing")
                mono, wall = time.monotonic_ns(), time.time_ns()
                for i, name in enumerate(names):
                    writer.writerow([data.time, mono, wall, name, target[i], q[i], v[i], effort[i], target[i]-q[i], data.ncon])
                rows.append([data.time, *q, *effort])
                if client and data.time >= next_publish:
                    next_publish += 0.05
                    snapshot = (dict(zip(names, q.tolist())), dict(zip(names, v.tolist())), dict(zip(names, effort.tolist())), wall/1e9)
                    if pending.full():
                        try: pending.get_nowait()
                        except queue.Empty: pass
                    pending.put_nowait(snapshot)
                if client:
                    time.sleep(max(0, start + data.time - time.monotonic()))
    except KeyboardInterrupt:
        status = "interrupted"
    except Exception as exc:
        status = "failed: " + type(exc).__name__
        print(str(exc))
    finally:
        stop.set()
        if worker:
            worker.join(timeout=3)
        if client:
            client.disconnect()

    if mirror_stats["error_type"] and status == "completed":
        status = "failed: mirror " + mirror_stats["error_type"]
    summary = {"status": status, "purpose": "Simulated fixed-target hold; not hardware characterization", "mujoco_version": mujoco.__version__,
               "xml_sha256": hashlib.sha256(scene.read_bytes()).hexdigest(), "scene": str(scene),
               "physics_timestep": float(model.opt.timestep), "requested_seconds": args.seconds,
               "simulated_seconds": float(data.time), "initial_target_rad": target.tolist(),
               "sample_frames": len(rows), "mirror": mirror_stats, "browser_rendering_verified": False}
    if rows:
        values = np.asarray(rows)
        summary["final_position_rad"] = values[-1, 1:7].tolist()
        summary["max_abs_tracking_error_rad"] = np.max(np.abs(values[:, 1:7]-target), axis=0).tolist()
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
        for i, name in enumerate(names):
            axes[0].plot(values[:, 0], np.rad2deg(values[:, i+1]), label=f"Joint {name}")
            axes[1].plot(values[:, 0], values[:, i+7], label=f"Joint {name}")
        axes[0].axhline(0, color="black", linestyle="--", label="held target (all joints)")
        axes[0].set_ylabel("Simulated angle (degrees)")
        axes[0].legend(ncol=4)
        axes[1].set_ylabel("Simulated actuator torque (N m)")
        axes[1].set_xlabel("Simulation time (s)")
        fig.suptitle("Local MuJoCo hold test — model response, not physical measurements")
        fig.tight_layout()
        fig.savefig(output / "hold.png", dpi=160)
        plt.close(fig)
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{status}: {data.time:.3f}s simulated; results: {output}")
    print("Browser rendering remains unverified; publish calls are not delivery acknowledgements.")
    return 0 if status == "completed" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Run stopped: {type(exc).__name__}. If this occurred before 'MQTT connected', the mirrored physics run did not start.")
        raise SystemExit(1) from None
