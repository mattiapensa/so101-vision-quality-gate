"""Inspect SII Scenario B in MuJoCo before writing robot trajectories.

Examples:
  python run_sii_scene.py --condition A --color green
  python run_sii_scene.py --condition B --color red
  python run_sii_scene.py --condition A --color blue --snapshot camera.png
  python run_sii_scene.py --condition B --no-viewer
"""
import argparse
from pathlib import Path
import time

import mujoco
from sii_baseline.scene import load_scene, reset_trial, describe_scene


def save_camera_frame(model, data, target):
    # OpenGL backend can be set before Python starts, e.g. MUJOCO_GL=egl on
    # Linux/NVIDIA systems. WSLg typically works with the default backend.
    from PIL import Image
    with mujoco.Renderer(model, height=480, width=640) as renderer:
        renderer.update_scene(data, camera="inspection_camera")
        Image.fromarray(renderer.render()).save(target)
    print(f"Inspection-camera screenshot saved: {target}")


def main():
    parser = argparse.ArgumentParser(description="Scenario B scene smoke test")
    parser.add_argument("--color", choices=("red", "green", "blue"), default="red")
    parser.add_argument("--condition", choices=("A", "B"), default="B")
    parser.add_argument("--snapshot", type=Path, help="Save a 640x480 fixed-camera image")
    parser.add_argument("--no-viewer", action="store_true", help="Validate initial scene without GUI")
    args = parser.parse_args()

    model, data = load_scene()
    print("Trial:", reset_trial(model, data, color=args.color, condition=args.condition))
    print("Robot actuators:", model.nu)
    print("Scene coordinates (m):")
    for name, pos in describe_scene(model, data).items():
        print(f"  {name:20s} {pos}")
    print("Camera:", model.camera("inspection_camera").id)

    if args.snapshot:
        save_camera_frame(model, data, args.snapshot)
    if args.no_viewer:
        print("Scene initialized successfully (static check; no grasp tested).")
        return
    import mujoco.viewer
    print("Viewer open: verify cube on floor, camera post and both bins.")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        # Hold the initial arm configuration via position actuators.
        # Simulation advances only when the viewer is running.
        while viewer.is_running():
            start = time.monotonic()
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(max(0.0, model.opt.timestep - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
