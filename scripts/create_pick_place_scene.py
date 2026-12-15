"""Create an augmented SO-101 scene with a movable block and drop target."""
from __future__ import annotations

import argparse
from pathlib import Path


TASK_OBJECT = '''
    <body name="shape_pick_object" pos="0.02 -0.27 0.035">
      <freejoint name="shape_pick_object_free" />
      <geom name="shape_pick_object_geom" type="box" size="0.025 0.025 0.035" mass="0.08" rgba="0.85 0.15 0.08 1" friction="0.8 0.02 0.01" />
    </body>
    <body name="shape_drop_target" pos="0.12 -0.27 0.002">
      <geom name="shape_drop_target_geom" type="cylinder" size="0.055 0.002" contype="0" conaffinity="0" rgba="0.1 0.8 0.2 0.55" />
    </body>
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    text = args.scene.resolve().read_text()
    if "shape_pick_object" in text:
        raise RuntimeError("Input scene already contains SHAPE pick-place bodies")
    marker = "  </worldbody>"
    if marker not in text:
        raise RuntimeError("Could not locate worldbody in MuJoCo XML")
    args.output.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.output.resolve().write_text(text.replace(marker, TASK_OBJECT + marker, 1))
    print(f"Created pick-place scene: {args.output.resolve()}")


if __name__ == "__main__":
    main()
