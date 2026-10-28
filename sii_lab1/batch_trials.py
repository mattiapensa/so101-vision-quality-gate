"""Batch trials of the vision baseline (headless) with logs and metrics.

Runs run_baseline.run_sequence many times WITHOUT the 3D viewer and without
real-time waiting, varying the cube start pose (report section 10.3), and
saves per-trial results and aggregate metrics (report section 10).
run_baseline.py and the other project files are NOT modified.

Usage (from the sii_lab1 folder, environment active):
    python batch_trials.py --quick          # nominal pose only: 6 trials
    python batch_trials.py                  # nominal + offsets + yaw: 66 trials
    python batch_trials.py --offsets-mm 10 20 --yaw-deg 10

Output: results/<date_time>/trials.csv and results/<date_time>/summary.json

The ground-truth color (--color of the trial) is used ONLY to evaluate the
result after the decision, never to make it.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import math
import time
from datetime import datetime
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

# --- Headless mode: fake viewer and no real-time sleeps (this process only) ---
class _FakeViewer:
    def is_running(self):
        return True

    def sync(self):
        pass


@contextlib.contextmanager
def _fake_launch_passive(*_args, **_kwargs):
    yield _FakeViewer()


mujoco.viewer.launch_passive = _fake_launch_passive
time.sleep = lambda *_args, **_kwargs: None

import run_baseline as rb  # noqa: E402  (imported after the headless patches)
from sii_baseline import scene as sc  # noqa: E402

ROOT = Path(__file__).resolve().parent
COLORS = ("red", "green", "blue")
CONDITIONS = ("A", "B")


def expected_bin(color):
    return "OK" if color == "red" else "REWORK"


def make_reset_with_pose(dx_m, dy_m, yaw_deg):
    """reset_trial + displacement/rotation of the cube start pose."""
    original = sc.reset_trial

    def reset(model, data, *, color="red", condition="B"):
        meta = original(model, data, color=color, condition=condition)
        j = model.joint("cube_freejoint")
        a = int(model.jnt_qposadr[j.id])
        data.qpos[a] += dx_m
        data.qpos[a + 1] += dy_m
        if yaw_deg:
            half = math.radians(yaw_deg) / 2
            q_yaw = np.array([math.cos(half), 0, 0, math.sin(half)])
            q_new = np.zeros(4)
            mujoco.mju_mulQuat(q_new, q_yaw, data.qpos[a + 3:a + 7].copy())
            data.qpos[a + 3:a + 7] = q_new
        mujoco.mj_forward(model, data)
        meta.update({"offset_x_mm": round(dx_m * 1000, 1),
                     "offset_y_mm": round(dy_m * 1000, 1), "yaw_deg": yaw_deg})
        return meta

    return reset


def pose_list(offsets_mm, yaws_deg, quick):
    poses = [(0.0, 0.0, 0.0)]
    if quick:
        return poses
    for d in offsets_mm:
        for s in (+1, -1):
            poses.append((s * d, 0.0, 0.0))   # along x
            poses.append((0.0, s * d, 0.0))   # along y
    for y in yaws_deg:
        for s in (+1, -1):
            poses.append((0.0, 0.0, s * y))
    return poses


def run_one(condition, color, pose, config_path, frames_dir):
    dx_mm, dy_mm, yaw = pose
    rb.reset_trial = make_reset_with_pose(dx_mm / 1000, dy_mm / 1000, yaw)
    args = argparse.Namespace(
        condition=condition, color=color, decision=None, config=config_path,
        save_frames=frames_dir, grasp=ROOT / "grasp_waypoints.json",
        inspection=ROOT / "inspection_waypoints.json",
        sorting=ROOT / "sorting_waypoints.json", output=None,
        min_lift=0.015, settle=1.0, close_on_finish=True)
    with contextlib.redirect_stdout(io.StringIO()):
        record = rb.run_sequence(args)

    v = record["vision"]
    stage = v["decided_at"] if v["decided_at"] in ("floor", "inspection") else None
    decision = None
    if stage is not None:
        decision = {"OK": "OK", "NOK": "REWORK"}.get(v[stage]["status"])
    exp = expected_bin(color)
    placement = record.get("placement_check", {})
    return {
        "condition": condition,
        "face": "up" if condition == "A" else "down",
        "color_truth": color,
        "offset_x_mm": dx_mm, "offset_y_mm": dy_mm, "yaw_deg": yaw,
        "expected_bin": exp,
        "vision_decision": decision or "",
        "decided_at": v["decided_at"] or "",
        "floor_status": v["floor"]["status"] if v["floor"] else "",
        "inspection_status": v["inspection"]["status"] if v["inspection"] else "",
        "cycle_status": record.get("status", ""),
        "grasp_ok": record.get("status") not in ("grasp_or_lift_failed", "interrupted_during_grasp"),
        # no valid color -> sent to Rework without a vision decision (excluded from FAR/FRR)
        "unresolved": v["decided_at"] == "fallback",
        "sorted_bin": v["branch"] or "",
        "in_bin": bool(placement.get("plausibly_in_bin", False)),
        "sort_correct": v["branch"] == exp and bool(placement.get("plausibly_in_bin", False)),
        "sim_time_s": record.get("elapsed_sim_time_s", ""),
    }


def metrics(rows):
    """Report section 10 metrics on a list of trial rows."""
    n = len(rows)
    ta = sum(r["color_truth"] == "red" and r["vision_decision"] == "OK" for r in rows)
    fr = sum(r["color_truth"] == "red" and r["vision_decision"] == "REWORK" for r in rows)
    fa = sum(r["color_truth"] != "red" and r["vision_decision"] == "OK" for r in rows)
    tr = sum(r["color_truth"] != "red" and r["vision_decision"] == "REWORK" for r in rows)
    valid = ta + fr + fa + tr
    nok_trials = fa + tr
    times = [r["sim_time_s"] for r in rows if r["sort_correct"] and r["sim_time_s"] != ""]
    out = {
        "trials": n,
        "confusion": {"TA": ta, "FR": fr, "FA": fa, "TR": tr},
        "valid_classifications": valid,
        "no_decision": n - valid,
        "FAR": round(fa / nok_trials, 4) if nok_trials else None,
        "FRR": round(fr / (ta + fr), 4) if (ta + fr) else None,
        "accuracy_on_valid": round((ta + tr) / valid, 4) if valid else None,
        # unresolved = no valid color, cube sent to Rework by the fail-safe (not in FAR/FRR)
        "unresolved_to_rework": sum(r["unresolved"] for r in rows),
        "unresolved_rate": round(sum(r["unresolved"] for r in rows) / n, 4) if n else None,
        "unresolved_red_to_rework": sum(r["unresolved"] and r["color_truth"] == "red" for r in rows),
        "grasp_success_rate": round(sum(r["grasp_ok"] for r in rows) / n, 4) if n else None,
        "sorting_success_rate": round(sum(r["sort_correct"] for r in rows) / n, 4) if n else None,
        "mean_cycle_time_s_successful": round(sum(times) / len(times), 2) if times else None,
    }
    if fa == 0 and nok_trials:
        # 95% upper bound on FAR when no false accept was observed (3/N, capped at 1;
        # only informative for N >= ~30 NOK trials).
        out["FAR_upper_95_rule_of_three"] = round(min(1.0, 3 / nok_trials), 4)
    return out


def main():
    ap = argparse.ArgumentParser(description="Headless batch trials of the vision baseline")
    ap.add_argument("--quick", action="store_true", help="nominal pose only (6 trials)")
    ap.add_argument("--offsets-mm", type=float, nargs="*", default=[10, 20],
                    help="cube displacements along x and y, both signs (default 10 20)")
    ap.add_argument("--yaw-deg", type=float, nargs="*", default=[10],
                    help="cube yaw rotations, both signs (default 10)")
    ap.add_argument("--config", type=Path, default=rb.COLOR_DIR / "config.json")
    ap.add_argument("--save-frames", action="store_true", help="also save camera frames per trial")
    args = ap.parse_args()

    out_dir = ROOT / "results" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    poses = pose_list(args.offsets_mm, args.yaw_deg, args.quick)
    total = len(poses) * len(CONDITIONS) * len(COLORS)
    print(f"Running {total} trials ({len(poses)} poses x {len(CONDITIONS)} conditions x {len(COLORS)} colors)")
    print(f"Results folder: {out_dir}")

    rows, k, started = [], 0, time.monotonic()
    for pose in poses:
        for condition in CONDITIONS:
            for color in COLORS:
                k += 1
                frames = (out_dir / "frames" / f"{condition}_{color}_x{pose[0]:+g}_y{pose[1]:+g}_yaw{pose[2]:+g}"
                          if args.save_frames else None)
                try:
                    row = run_one(condition, color, pose, args.config, frames)
                except Exception as exc:  # keep the batch going, log the failure
                    row = {"condition": condition, "color_truth": color, "offset_x_mm": pose[0],
                           "offset_y_mm": pose[1], "yaw_deg": pose[2], "cycle_status": f"ERROR: {exc}"}
                rows.append(row)
                print(f"[{k}/{total}] {condition} {color:5s} dx={pose[0]:+5.0f} dy={pose[1]:+5.0f} "
                      f"yaw={pose[2]:+4.0f} -> decision={row.get('vision_decision') or '-':6s} "
                      f"status={row.get('cycle_status')}", flush=True)

    fields = sorted({key for r in rows for key in r}, key=lambda x: list(rows[0]).index(x)
                    if x in rows[0] else 99)
    with open(out_dir / "trials.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    ok_rows = [r for r in rows if "vision_decision" in r]
    nominal = [r for r in ok_rows if r["offset_x_mm"] == 0 and r["offset_y_mm"] == 0 and r["yaw_deg"] == 0]
    summary = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "config": str(args.config),
        "errors": len(rows) - len(ok_rows),
        "overall": metrics(ok_rows),
        "nominal_pose": metrics(nominal),
        "face_up_A": metrics([r for r in ok_rows if r["condition"] == "A"]),
        "face_down_B": metrics([r for r in ok_rows if r["condition"] == "B"]),
        "per_pose": {
            f"dx={p[0]:+g}mm dy={p[1]:+g}mm yaw={p[2]:+g}deg": metrics(
                [r for r in ok_rows if (r["offset_x_mm"], r["offset_y_mm"], r["yaw_deg"]) == p])
            for p in poses},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    o = summary["overall"]
    print(f"\nDone in {time.monotonic() - started:.0f} s. Overall: FAR={o['FAR']} FRR={o['FRR']} "
          f"unresolved={o['unresolved_rate']} grasp={o['grasp_success_rate']} "
          f"sorting={o['sorting_success_rate']}")
    print(f"Saved {out_dir / 'trials.csv'} and {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
