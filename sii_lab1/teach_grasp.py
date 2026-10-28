import argparse
import json
import queue
import time
from pathlib import Path

import glfw
import mujoco
import mujoco.viewer
import numpy as np

from sii_baseline.scene import load_scene, reset_trial

WAYPOINT_FILE = Path(__file__).resolve().parent / "grasp_waypoints.json"
STAGES = ("HOME", "PRE_GRASP", "GRASP", "CLOSE", "LIFT")
DURATIONS = {"HOME": 1.6, "PRE_GRASP": 2.5, "GRASP": 2.0, "CLOSE": 1.5, "LIFT": 2.5}


def joint_positions(model, data):
    out = []
    for i in range(model.nu):
        jid = int(model.actuator_trnid[i, 0])
        qadr = int(model.jnt_qposadr[jid])
        out.append(float(data.qpos[qadr]))
    return np.asarray(out)


def limits(model, i):
    if model.actuator_ctrllimited[i]:
        return tuple(model.actuator_ctrlrange[i])
    jid = int(model.actuator_trnid[i, 0])
    if model.jnt_limited[jid]:
        return tuple(model.jnt_range[jid])
    return (-3.14, 3.14)


def execute_waypoints(model, data, poses, viewer):
    # Reset cube and robot to the same starting conditions before replay.
    start = data.ctrl.copy()
    for name in STAGES:
        goal = np.asarray(poses[name], dtype=float)
        if len(goal) != model.nu:
            raise ValueError(f"Waypoint {name} has {len(goal)} values, expected {model.nu}")
        for i in range(model.nu):
            low, high = limits(model, i)
            if not low <= goal[i] <= high:
                raise ValueError(f"Waypoint {name} exceeds actuator {i} limits")
        duration = DURATIONS[name]
        n = max(1, round(duration / model.opt.timestep))
        print(f"Replaying {name} ({duration:.1f} s)", flush=True)
        for k in range(n):
            if not viewer.is_running():
                return
            alpha = (k + 1) / n
            s = alpha * alpha * (3 - 2 * alpha)
            data.ctrl[:] = start + (goal - start) * s
            mujoco.mj_step(model, data)
            if k % 10 == 0:
                viewer.sync()
            time.sleep(float(model.opt.timestep))
        start = goal.copy()
    viewer.sync()
    print("Replay complete. Check whether cube was actually lifted; no success is assumed.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--color", default="red", choices=("red", "green", "blue"))
    parser.add_argument("--condition", default="B", choices=("A", "B"))
    args = parser.parse_args()
    model, data = load_scene()
    reset_trial(model, data, color=args.color, condition=args.condition)
    target = data.ctrl.copy()
    poses = {}
    selected = 0
    step = 0.035  # radians (~2 degrees)
    events = queue.SimpleQueue()
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)]

    def on_key(key):
        events.put(key)  # key_callback runs in viewer thread; no MuJoCo writes here.

    print("\nSII GRASP WAYPOINT TEACHING (SIMULATION ONLY)")
    print("Focus the MuJoCo window. Keys:")
    print("  1..6 = select actuator; UP / DOWN = change target")
    print("  [ / ] = smaller/larger step; ENTER = record next waypoint")
    print("  P = replay five recorded waypoints; R = reset simulation")
    print("  Esc / close window = exit\n")
    print("ACTUATORS:")
    for i, name in enumerate(names):
        print(f"  {i+1}: {name}; control range {limits(model,i)}")
    print("Note: gripper open/close direction must be confirmed visually.")
    print("Order:", " -> ".join(STAGES))
    print("The tool records measured joint positions, not simulated success.\n")

    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        last_report = -1.0
        while viewer.is_running():
            began = time.monotonic()
            while not events.empty():
                key = events.get_nowait()
                if glfw.KEY_1 <= key <= glfw.KEY_6:
                    selected = key - glfw.KEY_1
                    print(f"Selected {selected+1}: {names[selected]} = {target[selected]:+.3f} rad")
                elif key in (glfw.KEY_UP, glfw.KEY_DOWN):
                    delta = step if key == glfw.KEY_UP else -step
                    low, high = limits(model, selected)
                    target[selected] = float(np.clip(target[selected] + delta, low, high))
                    print(f"Target {names[selected]}: {target[selected]:+.3f} rad")
                elif key in (glfw.KEY_LEFT_BRACKET, glfw.KEY_RIGHT_BRACKET):
                    step = max(0.005, step / 2) if key == glfw.KEY_LEFT_BRACKET else min(0.15, step * 2)
                    print(f"Joint adjustment: {step:.4f} rad")
                elif key == glfw.KEY_ENTER:
                    idx = len(poses)
                    if idx >= len(STAGES):
                        print("All waypoints already saved. Press P to replay or R to start again.")
                        continue
                    name = STAGES[idx]
                    # Record measured positions; allow the current control target to settle first.
                    poses[name] = joint_positions(model, data).round(6).tolist()
                    print(f"Saved {name} ({idx+1}/{len(STAGES)}): {poses[name]}")
                    if len(poses) == len(STAGES):
                        WAYPOINT_FILE.write_text(json.dumps({"format": 1, "actuators": names, "poses": poses}, indent=2))
                        print(f"Saved {WAYPOINT_FILE}. Press P to replay.")
                    else:
                        print(f"Next: {STAGES[idx+1]}")
                elif key == glfw.KEY_R:
                    reset_trial(model, data, color=args.color, condition=args.condition)
                    target = data.ctrl.copy()
                    poses = {}
                    print("Scene reset; recorded waypoints cleared (JSON file, if any, retained).")
                elif key == glfw.KEY_P:
                    if len(poses) != len(STAGES):
                        print("Record all 5 waypoints with ENTER first.")
                    else:
                        reset_trial(model, data, color=args.color, condition=args.condition)
                        target = data.ctrl.copy()
                        execute_waypoints(model, data, poses, viewer)
                        target = data.ctrl.copy()
            data.ctrl[:] = target
            mujoco.mj_step(model, data)
            viewer.sync()
            if data.time - last_report >= 4.0:
                mujoco.mj_forward(model, data)
                tip = data.site("gripperframe").xpos
                cube = data.body("inspection_cube").xpos
                print("Tip xyz:", tip.round(3).tolist(), "Cube xyz:", cube.round(3).tolist())
                last_report = data.time
            time.sleep(max(0.0, float(model.opt.timestep) - (time.monotonic() - began)))


if __name__ == "__main__":
    main()
