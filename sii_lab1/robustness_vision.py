"""Robustness test of the color detection ONLY (no grasp/sort evaluation).

The simulation is brought ONCE into 12 situations (4 situations x 3 colors):
    floor_up      cube on the floor, colored face up        -> expected: the color
    floor_down    cube on the floor, colored face down      -> expected: no color
    insp_visible  cube in the gripper, face shown to camera -> expected: the color
    insp_hidden   cube in the gripper, face turned away     -> expected: no color
Then only the APPEARANCE is changed (scene: light, face shade, cube white,
small cube pose on the floor; sensor: noise, exposure, white balance, blur),
a camera frame is rendered and detect() is called.

Modes:
    sweep   one factor at a time, 9 levels from nominal to "stress" values
    random  all factors together, random inside the "realistic" ranges
            (S6 table color is NOT varied in random mode: nominal = neutral grey
             measured with the stand camera; the sweep goes towards the old beige)

Usage (from the sii_lab1 folder, environment active):
    python robustness_vision.py                  # sweep (default)
    python robustness_vision.py --mode random --n 500 --seed 0
    python robustness_vision.py --mode both
    python robustness_vision.py --save-factor S6_table_warmth   # save ALL frames of one factor
    python robustness_vision.py --scene original                # old blue floor (test bench only)

Output: results_robustness/<date_time>/  sweep.csv, random.csv, summary.json,
        failures/*.png (frames of non-correct results, zone + mask drawn),
        images/<factor>/*.png (all frames of --save-factor, zone + mask drawn)

Nothing is written to the scene XML, the detector, the config or any other
project file: all variations are applied to the model/image IN MEMORY.
"""
from __future__ import annotations

import argparse
import colorsys
import contextlib
import csv
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import mujoco
import mujoco.viewer
import numpy as np

# --- Headless: fake viewer and no real-time sleeps (this process only) ---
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

ROOT = Path(__file__).resolve().parent
COLOR_DIR = ROOT.parent / "color_detection"
sys.path.insert(0, str(COLOR_DIR))
from color_detector import load_config, detect, isolate_cube  # noqa: E402

from sii_baseline.scene import SCENE_XML, reset_trial  # noqa: E402
from teach_grasp import STAGES as GRASP_STAGES, execute_waypoints  # noqa: E402
from teach_sorting import actuator_names, drive_to, load_poses, wait_and_hold  # noqa: E402

COLORS = ("red", "green", "blue")
SITUATIONS = {  # name: (condition, zone, face visible?, needs grasp+reorient?)
    "floor_up": ("A", "floor", True, False),
    "floor_down": ("B", "floor", False, False),
    "insp_visible": ("B", "inspection", True, True),
    "insp_hidden": ("A", "inspection", False, True),
}
WIDTH, HEIGHT, CAMERA = 640, 480, "inspection_camera"

# Factor: (nominal, realistic (lo, hi), stress (lo, hi), floor-only?, description)
FACTORS = {
    "S1_light_scale":   (1.0, (0.7, 1.3),   (0.4, 1.6),   False, "light intensity (x)"),
    "S2_light_tilt_deg": (0.0, (0.0, 20.0), (0.0, 45.0),  False, "light tilt from vertical (deg)"),
    "S3_face_value":    (1.0, (0.8, 1.2),   (0.6, 1.4),   False, "face color brightness (x)"),
    "S3_face_sat":      (1.0, (0.8, 1.0),   (0.6, 1.0),   False, "face color saturation (x)"),
    "S3_face_hue_deg":  (0.0, (-3.0, 3.0),  (-8.0, 8.0),  False, "face color hue shift (deg)"),
    "S4_white_gray":    (0.92, (0.85, 1.0), (0.70, 1.0),  False, "cube white level"),
    "S4_white_warm":    (0.0, (0.0, 0.08),  (0.0, 0.20),  False, "cube white warm tint (blue reduction)"),
    "S5_yaw_deg":       (0.0, (-10.0, 10.0), (-20.0, 20.0), True, "cube yaw on floor (deg)"),
    "S5_dx_mm":         (0.0, (-5.0, 5.0),  (-15.0, 15.0), True, "cube x offset on floor (mm)"),
    "S5_dy_mm":         (0.0, (-5.0, 5.0),  (-15.0, 15.0), True, "cube y offset on floor (mm)"),
    "S6_table_warmth":  (0.0, (0.0, 0.0),   (0.0, 1.0),   False,
                         "table color: 0 = neutral grey (stand camera, nominal), 1 = old beige (phone photos)"),
    "I1_noise_sigma":   (0.0, (2.0, 5.0),   (0.0, 12.0),  False, "sensor noise sigma (0-255 levels)"),
    "I2_exposure":      (1.0, (0.8, 1.2),   (0.5, 1.5),   False, "exposure gain (x)"),
    "I3_white_balance": (0.0, (-0.08, 0.08), (-0.2, 0.2), False, "white balance (+ warm / - cool)"),
    "I4_blur_px":       (0.0, (0.0, 0.7),   (0.0, 2.0),   False, "blur sigma (px)"),
}
N_LEVELS = 9
TABLE_WARM = np.array([0.67, 0.61, 0.51, 1.0])  # old beige table rgba (before 05/11/2026)
TABLE_PATCH = (0.80, 0.98, 0.03, 0.31)          # y0, y1, x0, x1 (fractions): plain table area


def nominal_params():
    p = {name: f[0] for name, f in FACTORS.items()}
    p["S2_light_azimuth_deg"] = 0.0
    return p


# ---------------------------------------------------------------- scene setup
SCENES = {  # --scene option: which scene XML to load (files are only read)
    "current": SCENE_XML,                                       # lab table (wood)
    "original": SCENE_XML.parent / "sii_scene_original.xml",    # blue checker floor
}


class Scene:
    def __init__(self, scene="current"):
        self.model = mujoco.MjModel.from_xml_path(str(SCENES[scene]))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.names = actuator_names(m)
        self.grasp = load_poses(ROOT / "grasp_waypoints.json", m, self.names, GRASP_STAGES)
        self.reorient = load_poses(ROOT / "inspection_waypoints.json", m, self.names, ("REORIENT",))["REORIENT"]
        self.face_id = m.geom("inspection_face").id
        self.body_id = m.geom("cube_body").id
        j = m.joint("cube_freejoint")
        self.cube_qadr = int(m.jnt_qposadr[j.id])
        # nominal appearance, restored before every render
        self.light_diffuse0 = m.light_diffuse.copy()
        self.light_dir0 = m.light_dir.copy()
        self.head_diffuse0 = m.vis.headlight.diffuse.copy()
        self.head_ambient0 = m.vis.headlight.ambient.copy()
        self.body_rgba0 = m.geom_rgba[self.body_id].copy()
        self.table_mat = m.material("groundplane").id
        self.table_rgba0 = m.mat_rgba[self.table_mat].copy()
        self.renderer = mujoco.Renderer(m, height=HEIGHT, width=WIDTH)
        self.states = {}  # (situation, color) -> (qpos, face_rgba)

    def prepare(self):
        """Bring the simulation once into each of the 12 situations; store states."""
        viewer = _FakeViewer()
        for sit, (cond, _zone, _visible, moves) in SITUATIONS.items():
            for color in COLORS:
                reset_trial(self.model, self.data, color=color, condition=cond)
                if not moves:
                    # floor situations: arm in HOME (real waiting pose), not all-zero reset
                    drive_to(self.model, self.data, self.grasp["HOME"], viewer, duration=1.6)
                    wait_and_hold(self.model, self.data, viewer, duration=0.4)
                if moves:
                    execute_waypoints(self.model, self.data, self.grasp, viewer)
                    wait_and_hold(self.model, self.data, viewer, duration=0.4)
                    drive_to(self.model, self.data, self.reorient, viewer, duration=2.5)
                    wait_and_hold(self.model, self.data, viewer, duration=0.5)
                self.states[(sit, color)] = (self.data.qpos.copy(),
                                             self.model.geom_rgba[self.face_id].copy())

    def render(self, sit, color, p):
        m, d = self.model, self.data
        qpos, face_rgba = self.states[(sit, color)]
        d.qpos[:] = qpos
        a = self.cube_qadr
        if SITUATIONS[sit][1] == "floor":  # S5: small cube pose change on the floor
            d.qpos[a] += p["S5_dx_mm"] / 1000
            d.qpos[a + 1] += p["S5_dy_mm"] / 1000
            if p["S5_yaw_deg"]:
                half = math.radians(p["S5_yaw_deg"]) / 2
                q = np.zeros(4)
                mujoco.mju_mulQuat(q, np.array([math.cos(half), 0, 0, math.sin(half)]),
                                   qpos[a + 3:a + 7].copy())
                d.qpos[a + 3:a + 7] = q
        mujoco.mj_forward(m, d)

        # S1 light intensity, S2 light tilt
        k = p["S1_light_scale"]
        m.light_diffuse[:] = np.clip(self.light_diffuse0 * k, 0, 1)
        m.vis.headlight.diffuse[:] = np.clip(self.head_diffuse0 * k, 0, 1)
        m.vis.headlight.ambient[:] = np.clip(self.head_ambient0 * k, 0, 1)
        t, az = math.radians(p["S2_light_tilt_deg"]), math.radians(p["S2_light_azimuth_deg"])
        m.light_dir[:] = self.light_dir0
        if p["S2_light_tilt_deg"]:
            m.light_dir[0] = (math.sin(t) * math.cos(az), math.sin(t) * math.sin(az), -math.cos(t))

        # S3 face color shade (HSV), S4 cube white
        h, s, v = colorsys.rgb_to_hsv(*face_rgba[:3])
        h = (h + p["S3_face_hue_deg"] / 360.0) % 1.0
        s = min(1.0, s * p["S3_face_sat"])
        v = min(1.0, v * p["S3_face_value"])
        m.geom_rgba[self.face_id] = (*colorsys.hsv_to_rgb(h, s, v), face_rgba[3])
        g, w = p["S4_white_gray"], p["S4_white_warm"]
        m.geom_rgba[self.body_id] = (g, g * (1 - w / 3), g * (1 - w), self.body_rgba0[3])
        # S6 table color: interpolate current neutral table -> old beige
        t6 = p["S6_table_warmth"]
        m.mat_rgba[self.table_mat] = np.clip(self.table_rgba0 + t6 * (TABLE_WARM - self.table_rgba0), 0, 1)

        self.renderer.update_scene(d, camera=CAMERA)
        frame = self.renderer.render().copy()
        # restore nominal model appearance
        m.light_diffuse[:] = self.light_diffuse0
        m.light_dir[:] = self.light_dir0
        m.vis.headlight.diffuse[:] = self.head_diffuse0
        m.vis.headlight.ambient[:] = self.head_ambient0
        m.geom_rgba[self.face_id] = face_rgba
        m.geom_rgba[self.body_id] = self.body_rgba0
        m.mat_rgba[self.table_mat] = self.table_rgba0
        return frame


def apply_sensor(frame, p, rng):
    """I2 exposure, I3 white balance, I4 blur, I1 noise. RGB in, RGB out."""
    img = frame.astype(np.float32) * p["I2_exposure"]
    wb = p["I3_white_balance"]
    img[..., 0] *= 1 + wb   # R
    img[..., 2] *= 1 - wb   # B
    if p["I4_blur_px"] > 0:
        img = cv2.GaussianBlur(img, (0, 0), p["I4_blur_px"])
    if p["I1_noise_sigma"] > 0:
        img += rng.normal(0, p["I1_noise_sigma"], img.shape).astype(np.float32)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------- judgement
def judge(sit, color, result):
    """correct / undecided / wrong, plus the error type for wrong results."""
    visible = SITUATIONS[sit][2]
    got = result["color"]
    if visible:
        if got == color:
            return "correct", ""
        if got is None:
            return "undecided", result["status"]
        true_ok, got_ok = color == "red", got == "red"
        if not true_ok and got_ok:
            return "wrong", "FALSE_ACCEPT"
        if true_ok and not got_ok:
            return "wrong", "FALSE_REJECT"
        return "wrong", "NOK_COLOR_SWAP"     # green <-> blue: same bin, still wrong
    if got is None:
        return "correct", ""
    if got == "red" and color != "red":
        return "wrong", "PHANTOM_FALSE_ACCEPT"  # hidden NOK face, 'sees' red
    return "wrong", "PHANTOM_COLOR"             # hidden face, 'sees' a color


def table_saturation(frame):
    """Median HSV saturation (OpenCV 0-255) of a plain table patch of the frame."""
    h, w = frame.shape[:2]
    y0, y1, x0, x1 = TABLE_PATCH
    patch = frame[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    return int(np.median(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)[..., 1]))


def save_failure(path, frame, sit, cfg, result, label):
    zone = SITUATIONS[sit][1]
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = cfg["zones"][zone]["roi"]
    vis = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    cv2.rectangle(vis, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), (0, 255, 255), 1)
    mask = isolate_cube(frame, zone, cfg)
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cs, -1, (255, 0, 255), 1)
    cv2.putText(vis, label, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, f"got={result['color']} {result['status']} px={result['cube_pixels']}",
                (5, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), vis)


def run_case(scene, cfg, sit, color, p, rng):
    frame = apply_sensor(scene.render(sit, color, p), p, rng)
    zone = SITUATIONS[sit][1]
    result = detect(frame, zone, cfg)
    result["table_S"] = table_saturation(frame)
    outcome, error = judge(sit, color, result)
    return frame, result, outcome, error


def row_of(mode, sit, color, p, result, outcome, error, factor="", level=""):
    row = {"mode": mode, "factor": factor, "level": level, "situation": sit, "color": color,
           "outcome": outcome, "error": error, "got_color": result["color"] or "",
           "status": result["status"], "cube_pixels": result["cube_pixels"],
           "table_S": result.get("table_S", ""),
           **{f"ratio_{k}": round(v, 3) for k, v in result["ratios"].items()}}
    row.update({k: round(v, 4) for k, v in p.items()})
    return row


# --------------------------------------------------------------------- modes
def sweep_levels(name):
    nominal, _real, (lo, hi), _floor, _d = FACTORS[name]
    return [float(x) for x in np.linspace(lo, hi, N_LEVELS)], nominal


def run_sweep(scene, cfg, out_dir, rng, fail_budget, save_factor=None):
    rows, summary = [], {}
    for name, (nominal, real, stress, floor_only, desc) in FACTORS.items():
        levels, _ = sweep_levels(name)
        per_level = []
        for lv in levels:
            p = nominal_params()
            p[name] = lv
            counts = {"correct": 0, "undecided": 0, "wrong": 0}
            errors, table_s = {}, []
            for sit in SITUATIONS:
                if floor_only and SITUATIONS[sit][1] != "floor":
                    continue
                for color in COLORS:
                    frame, res, outcome, err = run_case(scene, cfg, sit, color, p, rng)
                    counts[outcome] += 1
                    table_s.append(res["table_S"])
                    if name == save_factor:
                        img_dir = out_dir / "images" / name
                        img_dir.mkdir(parents=True, exist_ok=True)
                        save_failure(img_dir / f"{lv:+.3f}_{sit}_{color}.png", frame, sit, cfg, res,
                                     f"{name}={lv:.3f} {sit} {color}: {outcome} {err} tableS={res['table_S']}")
                    if err:
                        errors[err] = errors.get(err, 0) + 1
                    rows.append(row_of("sweep", sit, color, p, res, outcome, err, name, round(lv, 4)))
                    if outcome != "correct" and fail_budget[0] > 0:
                        fail_budget[0] -= 1
                        save_failure(out_dir / "failures" / f"sweep_{name}_{lv:+.3f}_{sit}_{color}.png",
                                     frame, sit, cfg, res, f"{name}={lv:.3f} {sit} {color}: {outcome} {err}")
            in_real = real[0] - 1e-9 <= lv <= real[1] + 1e-9
            per_level.append({"level": round(lv, 4), "in_realistic_range": in_real, **counts,
                              "errors": errors, "table_S_median": int(np.median(table_s))})
        bad = [x for x in per_level if x["undecided"] or x["wrong"]]
        summary[name] = {
            "description": desc, "nominal": nominal, "realistic": real, "stress": stress,
            "all_correct": not bad,
            "problems_inside_realistic_range": any(x["in_realistic_range"] for x in bad),
            "levels_with_problems": [x["level"] for x in bad],
            "per_level": per_level,
        }
        print(f"  {name:20s} {'OK at all levels' if not bad else 'problems at ' + str([x['level'] for x in bad])}",
              flush=True)
    return rows, summary


def run_random(scene, cfg, out_dir, rng, n, fail_budget):
    rows = []
    combos = [(s, c) for s in SITUATIONS for c in COLORS]
    for i in range(n):
        sit, color = combos[i % len(combos)]  # balanced over the 12 situations
        p = nominal_params()
        for name, (nominal, (lo, hi), _stress, floor_only, _d) in FACTORS.items():
            if floor_only and SITUATIONS[sit][1] != "floor":
                continue
            p[name] = float(rng.uniform(lo, hi))
        p["S2_light_azimuth_deg"] = float(rng.uniform(0, 360))
        frame, res, outcome, err = run_case(scene, cfg, sit, color, p, rng)
        rows.append(row_of("random", sit, color, p, res, outcome, err))
        if outcome != "correct" and fail_budget[0] > 0:
            fail_budget[0] -= 1
            save_failure(out_dir / "failures" / f"random_{i:04d}_{sit}_{color}.png",
                         frame, sit, cfg, res, f"#{i} {sit} {color}: {outcome} {err}")
    return rows, random_summary(rows)


def random_summary(rows):
    n = len(rows)
    out = {"samples": n}
    for key in ("correct", "undecided", "wrong"):
        out[key] = sum(r["outcome"] == key for r in rows)
    errs = {}
    for r in rows:
        if r["error"]:
            errs[r["error"]] = errs.get(r["error"], 0) + 1
    out["errors"] = errs
    # vision metrics on cubes whose face was visible (decision expected)
    vis = [r for r in rows if SITUATIONS[r["situation"]][2]]
    nok = [r for r in vis if r["color"] != "red"]
    ok = [r for r in vis if r["color"] == "red"]
    fa = sum(r["error"] == "FALSE_ACCEPT" for r in nok)
    fr = sum(r["error"] == "FALSE_REJECT" for r in ok)
    out["FAR"] = round(fa / len(nok), 4) if nok else None
    out["FRR"] = round(fr / len(ok), 4) if ok else None
    out["undecided_rate_visible_face"] = round(sum(r["outcome"] == "undecided" for r in vis) / len(vis), 4) if vis else None
    hid = [r for r in rows if not SITUATIONS[r["situation"]][2]]
    out["phantom_rate_hidden_face"] = round(sum(r["outcome"] == "wrong" for r in hid) / len(hid), 4) if hid else None
    if fa == 0 and nok:
        out["FAR_upper_95_rule_of_three"] = round(min(1.0, 3 / len(nok)), 4)
    out["per_situation"] = {
        s: {k: sum(r["outcome"] == k for r in rows if r["situation"] == s)
            for k in ("correct", "undecided", "wrong")} for s in SITUATIONS}
    return out


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="Robustness test of the color detection (vision only)")
    ap.add_argument("--mode", choices=("sweep", "random", "both"), default="sweep")
    ap.add_argument("--n", type=int, default=500, help="samples in random mode")
    ap.add_argument("--seed", type=int, default=0, help="random seed (same seed = same series)")
    ap.add_argument("--config", type=Path, default=COLOR_DIR / "config.json")
    ap.add_argument("--max-failure-images", type=int, default=60)
    ap.add_argument("--scene", choices=list(SCENES), default="current",
                    help="current = lab table (default), original = old blue floor")
    ap.add_argument("--save-factor", choices=list(FACTORS), default=None,
                    help="sweep: save ALL frames of this factor in images/<factor>/")
    args = ap.parse_args()

    cfg = load_config(args.config)
    # Independent random streams: the random series for a given seed is the same
    # whether or not the sweep runs before it (fix 26/10).
    rng_check, rng_sweep, rng_random = (np.random.default_rng(s)
                                        for s in np.random.SeedSequence(args.seed).spawn(3))
    out_dir = ROOT / "results_robustness" / datetime.now().strftime("%Y%m%d_%H%M%S")
    (out_dir / "failures").mkdir(parents=True, exist_ok=True)
    print(f"Results folder: {out_dir}  (scene: {args.scene})")

    started = time.monotonic()
    scene = Scene(args.scene)
    print("Preparing the 12 situations (grasp + reorient where needed)...", flush=True)
    with contextlib.redirect_stdout(open(out_dir / "prepare_log.txt", "w")):
        scene.prepare()

    # sanity check: nominal appearance must be all correct, otherwise stop
    nominal_ok = True
    for sit in SITUATIONS:
        for color in COLORS:
            _f, res, outcome, err = run_case(scene, cfg, sit, color, nominal_params(), rng_check)
            if outcome != "correct":
                nominal_ok = False
                print(f"  NOMINAL NOT CORRECT: {sit} {color} -> {res['color']} {res['status']} {err}")
    print(f"Nominal check (12 situations): {'all correct' if nominal_ok else 'FAILED'}", flush=True)

    summary = {"date": datetime.now().isoformat(timespec="seconds"), "config": str(args.config),
               "seed": args.seed, "scene": args.scene, "nominal_all_correct": nominal_ok,
               "factors": {k: {"nominal": v[0], "realistic": v[1], "stress": v[2],
                               "floor_only": v[3], "description": v[4]} for k, v in FACTORS.items()}}
    fail_budget = [args.max_failure_images]
    if args.mode in ("sweep", "both"):
        print("Sweep (one factor at a time, stress range):", flush=True)
        rows, summary["sweep"] = run_sweep(scene, cfg, out_dir, rng_sweep, fail_budget, args.save_factor)
        write_csv(out_dir / "sweep.csv", rows)
    if args.mode in ("random", "both"):
        print(f"Random ({args.n} samples, all factors inside realistic ranges, seed {args.seed}):", flush=True)
        rows, summary["random"] = run_random(scene, cfg, out_dir, rng_random, args.n, fail_budget)
        write_csv(out_dir / "random.csv", rows)
        r = summary["random"]
        print(f"  correct={r['correct']} undecided={r['undecided']} wrong={r['wrong']} "
              f"FAR={r['FAR']} FRR={r['FRR']} errors={r['errors']}", flush=True)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    scene.renderer.close()
    print(f"Done in {time.monotonic() - started:.0f} s. Saved in {out_dir}")


if __name__ == "__main__":
    main()
