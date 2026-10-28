"""Calibrate OK / REWORK placement after a proven SII grasp + reorientation.

Usage (WSL, from sii_lab1):
    python teach_sorting.py --condition B --color red

Requires teach_grasp.py, grasp_waypoints.json, inspection_waypoints.json.
Writes sorting_waypoints.json.  Does NOT modify either input waypoint file.
No HSV / computer vision is used here: this is manual trajectory teaching.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import time
from pathlib import Path

import glfw
import mujoco
import mujoco.viewer
import numpy as np

from sii_baseline.scene import load_scene, reset_trial
from teach_grasp import STAGES as GRASP_STAGES, execute_waypoints, joint_positions, limits

ROOT = Path(__file__).resolve().parent
BRANCHES = ("OK", "REWORK")
STEP_NAMES = ("PRE_PLACE", "PLACE", "RELEASE", "RETREAT", "RETURN_HOME")
DURATIONS = {"PRE_PLACE": 3.0, "PLACE": 2.5, "RELEASE": 2.0,
             "RETREAT": 2.5, "RETURN_HOME": 3.0}


def stage_names(branch):
    return tuple(f"{step}_{branch}" for step in STEP_NAMES)


def actuator_names(model):
    return [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            for i in range(model.nu)]


def validate_pose(name, vals, model):
    if not isinstance(vals, list) or len(vals) != model.nu:
        raise ValueError(f"{name}: expected {model.nu} actuator values")
    for i, x in enumerate(vals):
        if not isinstance(x, (int, float)) or not math.isfinite(x):
            raise ValueError(f"{name}: invalid value at actuator {i + 1}")
        lo, hi = limits(model, i)
        if not lo - 1e-6 <= x <= hi + 1e-6:
            raise ValueError(f"{name}: actuator {i + 1} target {x} out of [{lo}, {hi}]")
    return vals


def load_poses(path, model, expected_names, required_stages):
    if not path.is_file():
        raise FileNotFoundError(f"Missing required file: {path}")
    obj = json.loads(path.read_text(encoding="utf-8"))
    if obj.get("format") != 1 or obj.get("actuators") != expected_names:
        raise ValueError(f"{path.name}: unsupported format or incompatible actuator order")
    poses = obj.get("poses")
    if not isinstance(poses, dict):
        raise ValueError(f"{path.name}: missing poses")
    for name in required_stages:
        if name not in poses:
            raise ValueError(f"{path.name}: missing pose {name}")
        validate_pose(name, poses[name], model)
    return poses


def load_sorting(path, model, names):
    if not path.exists():
        return {}
    obj = json.loads(path.read_text(encoding="utf-8"))
    if obj.get("format") != 1 or obj.get("actuators") != names:
        raise ValueError(f"{path.name}: incompatible format / actuator order")
    poses = obj.get("poses", {})
    if not isinstance(poses, dict):
        raise ValueError("sorting poses must be a dictionary")
    allowed = set(stage_names("OK") + stage_names("REWORK"))
    if not set(poses).issubset(allowed):
        raise ValueError("Unexpected stage(s) in sorting file")
    for branch in BRANCHES:
        stages = stage_names(branch)
        present = [stage in poses for stage in stages]
        if present != [True] * sum(present) + [False] * (len(present) - sum(present)):
            raise ValueError(f"{branch} stages must be stored in order (no gaps)")
    for name, values in poses.items():
        validate_pose(name, values, model)
    return poses


def save_sorting(path, names, poses):
    obj = {"format": 1, "actuators": names,
           "poses": poses,
           "notes": "Both branches start after grasp LIFT + REORIENT. Teaching only: no HSV classification."}
    # Replace atomically to avoid losing calibrated stages if the viewer exits unexpectedly.
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def drive_to(model, data, pose, viewer, duration=2.5):
    """Smooth command interpolation WITH dynamics: contacts are not teleported."""
    target = np.asarray(pose, dtype=float)
    start = data.ctrl.copy()
    dt = float(model.opt.timestep)
    n = max(1, round(duration / dt))
    for k in range(n):
        if not viewer.is_running():
            return False
        alpha = (k + 1) / n
        smooth = alpha * alpha * (3 - 2 * alpha)
        data.ctrl[:] = start + (target - start) * smooth
        mujoco.mj_step(model, data)
        if k % 10 == 0:
            viewer.sync()
        time.sleep(dt)
    data.ctrl[:] = target
    viewer.sync()
    return True


def wait_and_hold(model, data, viewer, duration=0.4):
    dt = float(model.opt.timestep)
    for k in range(max(1, round(duration / dt))):
        if not viewer.is_running():
            return
        mujoco.mj_step(model, data)
        if k % 10 == 0:
            viewer.sync()
        time.sleep(dt)


def print_cube_position(model, data, branch):
    mujoco.mj_forward(model, data)
    cube = np.asarray(data.body("inspection_cube").xpos).copy()
    dest = np.asarray(data.body("ok_bin" if branch == "OK" else "rework_bin").xpos).copy()
    delta = cube - dest
    print(f"Cube xyz (m): {cube.round(4).tolist()}; relative to {branch} bin: {delta.round(4).tolist()}")
    print("Verify visually that the cube was RELEASED INSIDE the bin and remains there. No success inferred from coordinates.")


def main():
    parser = argparse.ArgumentParser(description="Teach OK and REWORK placement from REORIENT")
    parser.add_argument("--condition", choices=("A", "B"), default="B")
    parser.add_argument("--color", choices=("red", "green", "blue"), default="red")
    parser.add_argument("--branch", choices=BRANCHES, default="OK")
    parser.add_argument("--grasp", type=Path, default=ROOT / "grasp_waypoints.json")
    parser.add_argument("--inspection", type=Path, default=ROOT / "inspection_waypoints.json")
    parser.add_argument("--output", type=Path, default=ROOT / "sorting_waypoints.json")
    args = parser.parse_args()

    model, data = load_scene()
    names = actuator_names(model)
    if model.nu != 6:
        parser.error(f"Expected 6 SO-ARM101 actuators, found {model.nu}")
    grasp = load_poses(args.grasp, model, names, GRASP_STAGES)
    inspection = load_poses(args.inspection, model, names, ("REORIENT",))
    stored = load_sorting(args.output, model, names)

    events = queue.SimpleQueue()
    selected = 0
    step = 0.035
    branch = args.branch
    target = None

    def on_key(key):
        events.put(key)  # No MuJoCo mutations in GLFW callback thread.

    def stage_count(which):
        return sum(name in stored for name in stage_names(which))

    def report_next():
        names_for_branch = stage_names(branch)
        n = stage_count(branch)
        if n == len(STEP_NAMES):
            print(f"{branch}: complete ({n}/{len(STEP_NAMES)}). P to replay, O/W to switch branch.")
        else:
            print(f"{branch}: next to record = {names_for_branch[n]} ({n + 1}/{len(STEP_NAMES)})")

    def return_to_branch_end(include_saved):
        print(f"\nResetting cube and replaying grasp + REORIENT ({args.condition}, {args.color})...", flush=True)
        reset_trial(model, data, color=args.color, condition=args.condition)
        execute_waypoints(model, data, grasp, viewer)
        if not viewer.is_running():
            return None
        if not drive_to(model, data, inspection["REORIENT"], viewer, duration=2.5):
            return None
        if include_saved:
            for label, duration in zip(stage_names(branch), DURATIONS.values()):
                if label not in stored:
                    break
                print(f"Replaying {label}")
                if not drive_to(model, data, stored[label], viewer, duration=duration):
                    return None
            if stage_count(branch) >= 3:
                wait_and_hold(model, data, viewer, duration=0.5)
        print("Current branch:", branch)
        report_next()
        return data.ctrl.copy()

    print("\nSII SORTING WAYPOINT TEACHING — MuJoCo")
    print("GRASP and REORIENT files are read-only in this script.")
    print("K = OK branch; W = REWORK branch (both replay from grasp + REORIENT)")
    print("1..6 = select joint; UP/DOWN = change target; [/] = smaller/larger adjustment")
    print("ENTER = save next stage; BACKSPACE = undo last saved stage of this branch")
    print("R = reset and return to last saved stage; P = replay current branch")
    print("H = safely drive toward saved HOME after RELEASE and RETREAT (open gripper)")
    print("CLOSE VIEWER = exit. Sorting stages:")
    print(" -> ".join(STEP_NAMES))
    print("PRE_PLACE = above bin; PLACE = lower safely into bin; RELEASE = open gripper;")
    print("RETREAT = withdraw without hitting bin; RETURN_HOME = safe return with gripper open.")
    print("Viewer needs keyboard focus. Open gripper direction must be verified visually!")
    for i, name in enumerate(names):
        print(f"  {i + 1}: {name}  limits={limits(model, i)}")

    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        target = return_to_branch_end(include_saved=True)
        if target is None:
            return
        last_status = time.monotonic()
        while viewer.is_running():
            start = time.monotonic()
            while not events.empty():
                key = events.get_nowait()
                if glfw.KEY_1 <= key <= glfw.KEY_6:
                    selected = key - glfw.KEY_1
                    print(f"Selected {selected + 1}: {names[selected]} target={target[selected]:+.5f}")
                elif key in (glfw.KEY_UP, glfw.KEY_DOWN):
                    delta = step if key == glfw.KEY_UP else -step
                    lo, hi = limits(model, selected)
                    target[selected] = float(np.clip(target[selected] + delta, lo, hi))
                    print(f"{names[selected]} target={target[selected]:+.5f}")
                elif key in (glfw.KEY_LEFT_BRACKET, glfw.KEY_RIGHT_BRACKET):
                    step = max(0.005, step / 2) if key == glfw.KEY_LEFT_BRACKET else min(0.15, step * 2)
                    print(f"Adjustment step: {step:.4f} rad")
                elif key in (glfw.KEY_K, glfw.KEY_W):
                    branch = "OK" if key == glfw.KEY_K else "REWORK"
                    print(f"Switching to {branch} branch. Replaying grasp and inspection...")
                    target = return_to_branch_end(include_saved=True)
                    if target is None:
                        return
                elif key == glfw.KEY_ENTER:
                    count = stage_count(branch)
                    stages = stage_names(branch)
                    if count >= len(stages):
                        print(f"{branch} complete; use P to test or Backspace to edit last pose.")
                        continue
                    # Capture MEASURED joint states, as in teach_grasp.py.
                    measured = joint_positions(model, data).round(6).tolist()
                    lag = float(np.max(np.abs(np.asarray(measured) - target)))
                    if lag > 0.08:
                        print(f"WARNING: joints still differ from targets by up to {lag:.3f} rad. Wait for settling, then press ENTER again.")
                        continue
                    name = stages[count]
                    validate_pose(name, measured, model)
                    stored[name] = measured
                    save_sorting(args.output, names, stored)
                    print(f"Saved {name} to {args.output.name}: {measured}")
                    report_next()
                    if name in ("RELEASE_OK", "RELEASE_REWORK", "RETURN_HOME_OK", "RETURN_HOME_REWORK"):
                        print_cube_position(model, data, branch)
                elif key == glfw.KEY_H:
                    # Only enable HOME when the cube has already been released
                    # and a collision-safe RETREAT pose has been calibrated.
                    release_name = f"RELEASE_{branch}"
                    retreat_name = f"RETREAT_{branch}"
                    if release_name not in stored or retreat_name not in stored:
                        print("H unavailable: save RELEASE and RETREAT first. Do not move HOME with the cube held.")
                        continue
                    home = np.asarray(grasp["HOME"], dtype=float).copy()
                    # Preserve the gripper opening from RELEASE instead of using
                    # the gripper command saved in the original grasp HOME.
                    home[5] = float(stored[release_name][5])
                    print("Returning via RETREAT to saved HOME (gripper open). Check collision clearance.")
                    if not drive_to(model, data, stored[retreat_name], viewer, duration=2.0):
                        return
                    if not drive_to(model, data, home, viewer, duration=3.0):
                        return
                    target = home.copy()
                    print(f"Reached HOME target for {branch}. Wait for settling, then press ENTER to save RETURN_HOME_{branch}.")
                elif key == glfw.KEY_BACKSPACE:
                    count = stage_count(branch)
                    if count == 0:
                        print(f"No saved {branch} stages to undo.")
                        continue
                    last = stage_names(branch)[count - 1]
                    del stored[last]
                    save_sorting(args.output, names, stored)
                    print(f"Removed {last}; restoring previous saved waypoint by replay...")
                    target = return_to_branch_end(include_saved=True)
                    if target is None:
                        return
                elif key == glfw.KEY_R:
                    target = return_to_branch_end(include_saved=True)
                    if target is None:
                        return
                elif key == glfw.KEY_P:
                    target = return_to_branch_end(include_saved=True)
                    if target is None:
                        return
                    if stage_count(branch) == len(STEP_NAMES):
                        print_cube_position(model, data, branch)
            data.ctrl[:] = target
            mujoco.mj_step(model, data)
            viewer.sync()
            if time.monotonic() - last_status >= 10:
                print(f"Branch {branch}; saved {stage_count(branch)}/{len(STEP_NAMES)}. ", end="")
                report_next()
                last_status = time.monotonic()
            time.sleep(max(0.0, float(model.opt.timestep) - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
