"""Export the existing Cyberwave scene and inspect it locally, without motion."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import shutil
import stat
import uuid
import zipfile
from datetime import datetime, timezone
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[1]


def unpack_scene(archive: bytes, destination: Path):
    """Extract only ordinary files/directories inside a new destination."""
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        members = bundle.infolist()
        if len(members) > 20000 or sum(m.file_size for m in members) > 2_000_000_000:
            raise ValueError("Scene archive exceeds the diagnostic extraction limit")
        root = destination.resolve()
        seen = set()
        for item in members:
            target = (root / item.filename).resolve()
            if not target.is_relative_to(root) or target in seen:
                raise ValueError("Archive has an unsafe or duplicate path")
            seen.add(target)
            if stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError("Archive contains a symlink")
        destination.mkdir(parents=True, exist_ok=False)
        for item in members:
            target = destination / item.filename
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(item) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)


def inspect_model(xml: Path):
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(xml))
    # Compile only: no mj_step, actuator commands, or state publishing.
    report = {"mujoco_version": mujoco.__version__, "physics_stepped": False,
              "timestep": float(model.opt.timestep), "nq": model.nq,
              "nv": model.nv, "nu": model.nu, "joints": [], "actuators": []}
    for i in range(model.njnt):
        report["joints"].append({
            "name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i),
            "type": int(model.jnt_type[i]), "limited": bool(model.jnt_limited[i]),
            "range": model.jnt_range[i].tolist(), "qpos_address": int(model.jnt_qposadr[i]),
            "dof_address": int(model.jnt_dofadr[i]),
        })
    for i in range(model.nu):
        report["actuators"].append({
            "name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i),
            "transmission_type": int(model.actuator_trntype[i]),
            "transmission_ids": model.actuator_trnid[i].tolist(),
            "control_limited": bool(model.actuator_ctrllimited[i]),
            "control_range": model.actuator_ctrlrange[i].tolist(),
            "force_limited": bool(model.actuator_forcelimited[i]),
            "force_range": model.actuator_forcerange[i].tolist(),
            "gain_parameters": model.actuator_gainprm[i].tolist(),
            "bias_parameters": model.actuator_biasprm[i].tolist(),
            "gear": model.actuator_gear[i].tolist(),
        })
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / ".local/resources.json")
    args = parser.parse_args()
    if not os.getenv("CYBERWAVE_API_KEY"):
        parser.error("Run in your authenticated terminal with CYBERWAVE_API_KEY set; do not paste the key into chat.")
    if version("cyberwave") != "0.7.6":
        parser.error("Review this export script against the changed Cyberwave SDK first.")
    # Check local dependency before requesting an export.
    version("mujoco")
    config = json.loads(args.config.read_text())
    for key in ("workspace_id", "environment_id", "twin_id"):
        config[key] = os.getenv("CYBERWAVE_" + key.upper()) or config[key]
        uuid.UUID(config[key])
    from cyberwave import Cyberwave

    logging.getLogger("cyberwave").setLevel(logging.CRITICAL)
    client = Cyberwave(mode="playground", environment_id=config["environment_id"],
                       workspace_id=config["workspace_id"])
    try:
        twin = client.twins.get_raw(config["twin_id"])
        if str(twin.environment_uuid) != config["environment_id"]:
            raise ValueError("Twin does not belong to the configured environment")
        print("Exporting existing environment; no cloud simulation will be started.")
        archive = client.environments.export_mujoco_scene(config["environment_id"], timeout=120)
    finally:
        client.disconnect()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    output = ROOT / "data/scenes" / run_id
    output.mkdir(parents=True, exist_ok=False)
    with (output / "scene.zip").open("xb") as stream:
        stream.write(archive)
    unpack_scene(archive, output / "scene")
    xmls = list((output / "scene").rglob("mujoco_scene.xml"))
    if len(xmls) != 1:
        raise ValueError(f"Expected one mujoco_scene.xml; inspect saved export at {output}")
    print(f"Saved scene: {xmls[0]}")
    report = inspect_model(xmls[0])
    report["archive_sha256"] = hashlib.sha256(archive).hexdigest()
    report["sdk_version"] = version("cyberwave")
    with (output / "model_inspection.json").open("x") as stream:
        json.dump(report, stream, indent=2)
    print(f"Compiled locally: {len(report['joints'])} joints, {report['nu']} actuators")
    print(f"Inspection report: {output / 'model_inspection.json'}")
    print("No simulation steps, motion commands, or browser state updates were sent.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # SDK exception bodies can include private URLs; do not print them.
        print(f"Export/inspection stopped: {type(exc).__name__}. Any saved export is retained under data/scenes.")
        raise SystemExit(1) from None
