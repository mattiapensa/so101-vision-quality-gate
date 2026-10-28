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
from teach_grasp import STAGES, execute_waypoints, joint_positions, limits

ROOT = Path(__file__).resolve().parent
DEFAULT_GRASP = ROOT / 'grasp_waypoints.json'
DEFAULT_OUTPUT = ROOT / 'inspection_waypoints.json'


def validate_grasp(path, model):
    raw = json.loads(path.read_text(encoding='utf-8'))
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
             for i in range(model.nu)]
    if raw.get('format') != 1 or raw.get('actuators') != names:
        raise ValueError('Incompatible grasp JSON format or actuator order; nothing executed.')
    poses = raw.get('poses', {})
    for stage in STAGES:
        vals = poses.get(stage)
        if not isinstance(vals, list) or len(vals) != model.nu:
            raise ValueError(f'Missing or invalid grasp pose: {stage}')
        for i, val in enumerate(vals):
            lo, hi = limits(model, i)
            if not np.isfinite(val) or not lo <= val <= hi:
                raise ValueError(f'Invalid actuator target in {stage}: {names[i]}={val}')
    return poses, names


def drive_to(model, data, goal, viewer, duration=2.0):
    """Smoothly interpolate actuator targets; simulate physical contacts."""
    start = data.ctrl.copy()
    goal = np.asarray(goal, dtype=float)
    n = max(1, round(duration / float(model.opt.timestep)))
    for k in range(n):
        if not viewer.is_running():
            return
        alpha = (k + 1) / n
        smooth = alpha * alpha * (3.0 - 2.0 * alpha)
        data.ctrl[:] = start + smooth * (goal - start)
        mujoco.mj_step(model, data)
        if k % 10 == 0:
            viewer.sync()
        time.sleep(float(model.opt.timestep))
    viewer.sync()


def main():
    parser = argparse.ArgumentParser(description='Teach REORIENT after calibrated grasp + LIFT')
    parser.add_argument('--condition', choices=('A', 'B'), default='B')
    parser.add_argument('--color', choices=('red', 'green', 'blue'), default='red')
    parser.add_argument('--grasp', type=Path, default=DEFAULT_GRASP)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if not args.grasp.is_file():
        parser.error(f'Cannot find saved grasp waypoints: {args.grasp}')

    model, data = load_scene()
    poses, names = validate_grasp(args.grasp, model)
    events = queue.SimpleQueue()
    saved = None
    selected = 4  # wrist_roll; adjust wrist_flex as necessary
    step = 0.035
    target = None

    def on_key(key):
        events.put(key)

    print('\nREORIENTATION CALIBRATION (MuJoCo only)')
    print('The five GRASP poses will replay first. Preserve the grasp!')
    print('1..6 = select actuator; UP/DOWN = adjust; [/] = smaller/larger step')
    print('ENTER = save REORIENT; BACKSPACE = discard saved REORIENT')
    print('P = replay GRASP then REORIENT; R = reset + replay GRASP')
    print('Close viewer to exit. Use the viewer camera selector to inspect inspection_camera.')
    for i, name in enumerate(names):
        print(f'  {i+1}: {name} ({limits(model, i)})')

    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        def return_to_lift():
            reset_trial(model, data, color=args.color, condition=args.condition)
            print('\nReplaying existing grasp through LIFT...', flush=True)
            execute_waypoints(model, data, poses, viewer)
            if not viewer.is_running():
                return None
            # Keep actual actuator targets, not a hard-coded pose.
            return data.ctrl.copy()

        target = return_to_lift()
        if target is None:
            return
        print('\nAt LIFT. Use 5 (wrist_roll) and, if necessary, 4 (wrist_flex).')
        print('Aim to show the previously downward-facing coloured face in inspection_camera.')
        print('Do not open the gripper. Press ENTER when the cube is held and the face is visible.\n')

        last_log = time.monotonic()
        while viewer.is_running():
            begin = time.monotonic()
            while not events.empty():
                key = events.get_nowait()
                if glfw.KEY_1 <= key <= glfw.KEY_6:
                    selected = key - glfw.KEY_1
                    print(f'Selected {selected+1}: {names[selected]}, target={target[selected]:+.4f}')
                elif key in (glfw.KEY_UP, glfw.KEY_DOWN):
                    delta = step if key == glfw.KEY_UP else -step
                    low, high = limits(model, selected)
                    target[selected] = float(np.clip(target[selected] + delta, low, high))
                    print(f'{names[selected]} target: {target[selected]:+.4f} rad')
                elif key in (glfw.KEY_LEFT_BRACKET, glfw.KEY_RIGHT_BRACKET):
                    step = max(0.005, step / 2) if key == glfw.KEY_LEFT_BRACKET else min(0.15, step * 2)
                    print(f'Step: {step:.4f} rad')
                elif key == glfw.KEY_ENTER:
                    measured = joint_positions(model, data).round(6).tolist()
                    saved = measured
                    payload = {
                        'format': 1,
                        'actuators': names,
                        'poses': {'REORIENT': saved},
                        'notes': 'After LIFT; manually verified face visibility required',
                    }
                    args.output.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
                    print(f'Saved REORIENT to {args.output}: {measured}')
                elif key == glfw.KEY_BACKSPACE:
                    saved = None
                    if args.output.exists():
                        # Only the reorientation file; NEVER touch grasp waypoints.
                        args.output.unlink()
                    print('Deleted saved REORIENT only. Grasp waypoints unchanged.')
                elif key == glfw.KEY_R:
                    print('Reset scene; returning to LIFT (keeps saved REORIENT on disk).')
                    target = return_to_lift()
                    if target is None:
                        return
                elif key == glfw.KEY_P:
                    if saved is None and args.output.is_file():
                        stored = json.loads(args.output.read_text(encoding='utf-8'))
                        if stored.get('actuators') == names:
                            saved = stored.get('poses', {}).get('REORIENT')
                    if saved is None:
                        print('No REORIENT pose saved yet. Adjust wrist and press ENTER first.')
                        continue
                    target = return_to_lift()
                    if target is None:
                        return
                    print('Replaying REORIENT...')
                    drive_to(model, data, saved, viewer)
                    target = data.ctrl.copy()
                    print('Replay finished; inspect the cube in the fixed camera.')
            data.ctrl[:] = target
            mujoco.mj_step(model, data)
            viewer.sync()
            if time.monotonic() - last_log >= 5:
                xyz = data.body('inspection_cube').xpos
                print('Cube center xyz:', np.round(xyz, 3).tolist())
                last_log = time.monotonic()
            time.sleep(max(0.0, float(model.opt.timestep) - (time.monotonic() - begin)))


if __name__ == '__main__':
    main()
