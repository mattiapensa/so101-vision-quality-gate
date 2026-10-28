"""Replay saved SII grasp waypoints in the MuJoCo workcell.

Run from the sii_lab1 directory, with grasp_waypoints.json and teach_grasp.py present:
    python replay_grasp.py --condition B --color red
"""
import argparse
import json
import time
from pathlib import Path

import mujoco
import mujoco.viewer

from sii_baseline.scene import load_scene, reset_trial
from teach_grasp import STAGES, execute_waypoints


def main():
    parser = argparse.ArgumentParser(description="Replay calibrated grasp trajectory")
    parser.add_argument("--condition", choices=("A", "B"), default="B")
    parser.add_argument("--color", choices=("red", "green", "blue"), default="red")
    parser.add_argument("--waypoints", type=Path, default=Path(__file__).resolve().parent / "grasp_waypoints.json")
    args = parser.parse_args()

    if not args.waypoints.is_file():
        parser.error(f"Waypoint file not found: {args.waypoints}")

    payload = json.loads(args.waypoints.read_text(encoding="utf-8"))
    if payload.get("format") != 1:
        parser.error("Unsupported waypoint JSON format (expected format: 1).")
    poses = payload.get("poses", {})
    missing = [stage for stage in STAGES if stage not in poses]
    if missing:
        parser.error(f"Missing poses: {', '.join(missing)}")

    model, data = load_scene()
    actual_actuators = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)]
    if payload.get("actuators") != actual_actuators:
        parser.error("The saved actuator order differs from the current MuJoCo model; do not replay until verified.")

    print("Resetting:", reset_trial(model, data, color=args.color, condition=args.condition))
    initial_height = float(data.body("inspection_cube").xpos[2])
    print(f"Replaying {len(STAGES)} stored poses from: {args.waypoints}")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        execute_waypoints(model, data, poses, viewer)
        if viewer.is_running():
            final_height = float(data.body("inspection_cube").xpos[2])
            print(f"Cube center Z: before {initial_height:.3f} m, after {final_height:.3f} m")
            print("Viewer remains open. Inspect gripping, slipping, and collisions. Close the window to exit.")
        while viewer.is_running():
            begin = time.monotonic()
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(max(0.0, float(model.opt.timestep) - (time.monotonic() - begin)))


if __name__ == "__main__":
    main()
