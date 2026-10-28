"""SII Scenario B: vision-driven baseline (floor check, optional reorientation, sorting).

Examples (vision decides):
    python run_baseline.py --condition A --color red
    python run_baseline.py --condition B --color green --save-frames frames
Examples (manual decision, original behaviour, vision only logged):
    python run_baseline.py --condition B --color red --decision red

Flow (vision mode, see color_detection/inspection_logic.py):
    camera frame of the cube on the floor -> color visible?
      yes -> grasp, lift, sort directly (no reorientation)
      no  -> grasp, lift, REORIENT, camera frame -> color visible?
               yes -> sort
               no  -> sort to REWORK, status "unresolved_to_rework" (never accepted)

IMPORTANT: --color configures the physical cube in MuJoCo (ground truth) and is
           NEVER given to the classifier. --decision is an optional manual
           override for testing.

Requires the already-calibrated grasp_waypoints.json, inspection_waypoints.json,
sorting_waypoints.json, the existing teach_grasp.py / teach_sorting.py and the
sibling folder ../color_detection (color_detector, frame_source, inspection_logic).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

ROOT = Path(__file__).resolve().parent
COLOR_DIR = ROOT.parent / "color_detection"
sys.path.insert(0, str(COLOR_DIR))
from color_detector import load_config  # noqa: E402
from frame_source import SimCamera  # noqa: E402
from inspection_logic import run_cycle  # noqa: E402

from sii_baseline.scene import load_scene, reset_trial
from teach_grasp import STAGES as GRASP_STAGES, execute_waypoints
from teach_sorting import (
    DURATIONS as SORT_DURATIONS,
    actuator_names,
    drive_to,
    load_poses,
    load_sorting,
    stage_names,
    validate_pose,
    wait_and_hold,
)


def decide_destination(decision: str) -> str:
    """Test-only decision adapter; replace with vision result later."""
    decision = decision.lower()
    if decision == "red":
        return "OK"
    if decision in ("green", "blue"):
        return "REWORK"
    raise ValueError(f"Unrecognized decision {decision!r}; refusing to sort")


def get_cube_position(data):
    return np.asarray(data.body("inspection_cube").xpos, dtype=float).copy()


def evaluate_placement(model, data, branch: str):
    """Geometric check on the final cube CENTER, not proof of flawless deposition.

    The bin interior is determined by its existing inner wall coordinates. The
    cube must have its center within the opening and near the bin's vertical
    volume. Allows tilting, but does not guarantee full-cube containment.
    """
    mujoco.mj_forward(model, data)
    center = get_cube_position(data)
    body = data.body("ok_bin" if branch == "OK" else "rework_bin")
    bin_center = np.asarray(body.xpos, dtype=float)
    dx, dy, dz = center - bin_center

    # Current SII bins: wall centers at +/-0.061 m, half thickness 0.004 m,
    # giving inner walls at +/-0.057 m. Read the geometry to avoid hardcoding
    # the opening dimensions and height.
    name_prefix = "ok" if branch == "OK" else "rework"
    xp = model.geom(f"{name_prefix}_bin_wall_xp")
    xm = model.geom(f"{name_prefix}_bin_wall_xm")
    yp = model.geom(f"{name_prefix}_bin_wall_yp")
    ym = model.geom(f"{name_prefix}_bin_wall_ym")
    base = model.geom(f"{name_prefix}_bin_base")
    x_max = float(xp.pos[0] - xp.size[0])
    x_min = float(xm.pos[0] + xm.size[0])
    y_max = float(yp.pos[1] - yp.size[1])
    y_min = float(ym.pos[1] + ym.size[1])
    floor_top = float(base.pos[2] + base.size[2])
    wall_top = float(xp.pos[2] + xp.size[2])
    cube_half = float(model.geom("cube_body").size[2])

    # Center inside footprint, roughly near floor and under wall top + height.
    inside_xy = x_min <= dx <= x_max and y_min <= dy <= y_max
    plausible_z = floor_top - 0.005 <= dz - cube_half <= wall_top + 0.01
    success = inside_xy and plausible_z
    return {
        "position_m": np.round(center, 4).tolist(),
        "relative_to_bin_m": np.round(center - bin_center, 4).tolist(),
        "center_inside_bin_footprint": bool(inside_xy),
        "near_bin_vertical_range": bool(plausible_z),
        "plausibly_in_bin": bool(success),
    }


def run_sequence(args):
    model, data = load_scene()
    names = actuator_names(model)
    if model.nu != 6:
        raise ValueError(f"Expected 6 actuators, found {model.nu}")
    if names[-1] != "gripper":
        raise ValueError(f"Expected gripper as the last actuator, found {names[-1]}")

    grasp = load_poses(args.grasp, model, names, GRASP_STAGES)
    inspection = load_poses(args.inspection, model, names, ("REORIENT",))
    sorting = load_sorting(args.sorting, model, names)
    manual_branch = decide_destination(args.decision) if args.decision else None
    # With vision the branch is unknown in advance: both must be available.
    for branch in ((manual_branch,) if manual_branch else ("OK", "REWORK")):
        missing = [name for name in stage_names(branch) if name not in sorting]
        if missing:
            raise ValueError(f"Missing {branch} sorting waypoints: {', '.join(missing)}")

    config = load_config(args.config)
    metadata = reset_trial(model, data, color=args.color, condition=args.condition)
    initial_z = float(get_cube_position(data)[2])
    mode = f"MANUAL DECISION={args.decision} -> {manual_branch}" if manual_branch else "VISION"
    print(f"SCENARIO B BASELINE — {metadata} | {mode}")
    if manual_branch:
        print("CAUTION: --decision supplied manually; vision is run and logged only.")
    print("Press Esc/close viewer to interrupt; observe collisions carefully.")

    record = {
        "mode": "manual_decision" if manual_branch else "vision",
        "cube_ground_truth": args.color,
        "condition": args.condition,
        "test_decision": args.decision,
        "initial_cube_center_z_m": round(initial_z, 4),
        "phases": [],
    }
    started = time.monotonic()

    def save_frame(stage, frame):
        if args.save_frames is None:
            return
        from PIL import Image
        args.save_frames.mkdir(parents=True, exist_ok=True)
        path = args.save_frames / f"{args.condition}_{args.color}_{stage}.png"
        Image.fromarray(frame).save(path)
        print(f"Saved camera frame: {path}", flush=True)

    # Renderer created before the viewer (separate offscreen context).
    with SimCamera(model, data) as camera, mujoco.viewer.launch_passive(model, data) as viewer:
        def step_to(label, pose, duration):
            print(f"Executing {label} ({duration:.1f}s)", flush=True)
            ok = drive_to(model, data, pose, viewer, duration=duration)
            if ok:
                record["phases"].append(label)
            return ok

        # --- Robot actions used by inspection_logic.run_cycle (motion unchanged) ---
        def grasp_and_lift():
            # Reuse exactly the already verified HOME -> LIFT motion controller.
            print("Replaying saved grasp: HOME -> LIFT...", flush=True)
            execute_waypoints(model, data, grasp, viewer)
            if not viewer.is_running():
                record["status"] = "interrupted_during_grasp"
                return False
            record["phases"].extend(GRASP_STAGES)
            wait_and_hold(model, data, viewer, duration=0.4)
            lift_z = float(get_cube_position(data)[2])
            record["cube_center_z_after_lift_m"] = round(lift_z, 4)
            if lift_z < initial_z + args.min_lift:
                print("WARNING: cube did not rise enough. Aborting.")
                record["status"] = "grasp_or_lift_failed"
                return False
            return True

        def reorient():
            if not step_to("REORIENT", inspection["REORIENT"], 2.5):
                record["status"] = "interrupted_during_reorientation"
                return False
            wait_and_hold(model, data, viewer, duration=0.5)
            return True

        def sort(branch):
            print(f"[DECISION] -> {branch}", flush=True)
            # Avoid the calibrated RETREAT returning the gripper to the closed
            # setting: preserve the opening measured at RELEASE for both stages.
            opening_command = None
            for label in stage_names(branch):
                stage = label.removesuffix("_" + branch)
                pose = np.asarray(sorting[label], dtype=float).copy()
                if stage == "RELEASE":
                    opening_command = float(pose[-1])
                if stage in ("RETREAT", "RETURN_HOME") and opening_command is not None:
                    if abs(float(pose[-1]) - opening_command) > 0.01:
                        print(f"NOTE: using RELEASE gripper opening for {label}, avoiding re-closing")
                    pose[-1] = opening_command
                validate_pose(label, pose.tolist(), model)
                if not step_to(label, pose, SORT_DURATIONS[stage]):
                    record["status"] = "interrupted_during_sorting"
                    return False
                if stage == "RELEASE":
                    wait_and_hold(model, data, viewer, duration=1.0)
            return True

        # Waiting pose: the floor frame is taken with the arm in HOME (the real cycle
        # start/end pose), not in the all-zero reset pose that shadows the cube.
        if not step_to("HOME_WAIT", grasp["HOME"], 1.6):
            record["status"] = "interrupted_before_inspection"
            return record
        wait_and_hold(model, data, viewer, duration=0.4)

        actions = {"grasp_and_lift": grasp_and_lift, "reorient": reorient, "sort": sort}
        vision = run_cycle(camera.get_frame, actions, config,
                           manual_branch=manual_branch, on_frame=save_frame)
        record["vision"] = vision
        record["branch"] = vision["branch"]
        for stage in ("floor", "inspection"):
            if vision[stage] is not None:
                r = vision[stage]
                print(f"[VISION {stage}] color={r['color']} status={r['status']} "
                      f"ratios={r['ratios']} cube_px={r['cube_pixels']}", flush=True)

        if vision["status"] in ("sorted", "unresolved_to_rework"):
            if vision["status"] == "unresolved_to_rework":
                print("UNRESOLVED INSPECTION: no valid color evidence; cube sent to REWORK "
                      "(fail-safe, not a vision decision).", flush=True)
            print("Allowing cube to settle in bin...", flush=True)
            wait_and_hold(model, data, viewer, duration=args.settle)
            placement = evaluate_placement(model, data, vision["branch"])
            record["placement_check"] = placement
            if vision["status"] == "unresolved_to_rework":
                record["status"] = "unresolved_to_rework"
            else:
                record["status"] = ("completed_bin_position_plausible" if placement["plausibly_in_bin"]
                                    else "completed_bin_position_unconfirmed")
        # Other statuses (grasp/reorient/sort stopped) were already set by the actions.

        record["elapsed_wall_time_s"] = round(time.monotonic() - started, 2)
        record["elapsed_sim_time_s"] = round(float(data.time), 2)
        print("\nSUMMARY:\n" + json.dumps(record, indent=2, ensure_ascii=False))

        if args.output:
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"Saved trial log to {output}")

        if not args.close_on_finish and viewer.is_running():
            print("Viewer remains open for visual inspection. Close it to finish.")
            while viewer.is_running():
                begin = time.monotonic()
                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(max(0, float(model.opt.timestep) - (time.monotonic() - begin)))
    return record


def main():
    parser = argparse.ArgumentParser(description="SII baseline: HSV vision decides the bin (or --decision override)")
    parser.add_argument("--condition", choices=("A", "B"), default="B")
    parser.add_argument("--color", choices=("red", "green", "blue"), default="red",
                        help="Simulation ground truth only; never given to the classifier")
    parser.add_argument("--decision", choices=("red", "green", "blue"), default=None,
                        help="Optional manual override (testing); vision is still logged")
    parser.add_argument("--config", type=Path, default=COLOR_DIR / "config.json",
                        help="Color detector configuration")
    parser.add_argument("--save-frames", type=Path, default=None,
                        help="Folder where camera frames used by vision are saved")
    parser.add_argument("--grasp", type=Path, default=ROOT / "grasp_waypoints.json")
    parser.add_argument("--inspection", type=Path, default=ROOT / "inspection_waypoints.json")
    parser.add_argument("--sorting", type=Path, default=ROOT / "sorting_waypoints.json")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON summary path")
    parser.add_argument("--min-lift", type=float, default=0.015,
                        help="Minimum rise in cube center Z (metres) to attempt reorientation")
    parser.add_argument("--settle", type=float, default=1.0, help="Hold duration after sorting (seconds)")
    parser.add_argument("--close-on-finish", action="store_true", help="Close viewer at end of replay")
    args = parser.parse_args()
    if not math.isfinite(args.min_lift) or args.min_lift < 0:
        parser.error("--min-lift must be nonnegative and finite")
    if not math.isfinite(args.settle) or args.settle < 0:
        parser.error("--settle must be nonnegative and finite")
    run_sequence(args)


if __name__ == "__main__":
    main()
