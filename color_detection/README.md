# Color detection — SII Lab 1, Scenario B

Decides the cube color from the camera image only (red = OK, green/blue = NOK).
The ground-truth color set in the simulation (`--color`) is never used by the decision.

## Use it in your project (plug and play)

1. Copy the whole `color_detection/` folder into your project. Do not edit the files inside: everything tunable is in `config.json`.
   **Where:** Python finds it automatically only if it is in the **same folder as the script you run** (`python my_script.py`). If your script is in a subfolder (e.g. `project/sim/run.py` and the package in `project/color_detection/`), add these lines at the top of the script, before the import:
   ```python
   import sys
   from pathlib import Path
   sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # folder that CONTAINS color_detection/
   ```
   (`parents[1]` = one level up from the script; `parents[2]` = two levels up, and so on.) Without this you get `ModuleNotFoundError: No module named 'color_detection'`.
2. Install: `pip install numpy opencv-python` (MuJoCo only if you use `SimCamera`).
3. Check it works: `python color_detection/tests/test_package.py` (run in this repository: it copies the folder alone into an empty project and imports it from there).

```python
from color_detection import QualityGate

gate = QualityGate()                    # loads color_detection/config.json (simulation)
# real cell: config.json + the session zones drawn with setup_zones.py
import os, color_detection
gate = QualityGate(overrides_path=os.path.join(os.path.dirname(color_detection.__file__), "config_real.json"))
# (a plain "color_detection/config_real.json" works only if you run from the folder that contains color_detection/)

r = gate.check_floor(rgb)               # cube on the table, before the grasp
r = gate.check_inspection(rgb)          # cube shown to the camera after reorientation

r["decision"]       # "OK" | "REWORK" | "UNKNOWN"
r["face_visible"]   # True if one valid face color was seen
r["color"]          # "red" | "green" | "blue" | None
r["status"]         # detector status, for logs: OK, NOK, INSUFFICIENT_EVIDENCE, AMBIGUOUS, CUBE_NOT_ISOLATED
r["fallback"]       # True if REWORK only because nothing valid was seen at the final inspection
```

| Result | Floor check | Inspection check |
|---|---|---|
| red face | `OK` | `OK` |
| green / blue face | `REWORK` | `REWORK` |
| no valid color (face hidden, unclear, cube not isolated) | `UNKNOWN` → reorient and inspect | `REWORK` (never accept what was not confirmed). With `final=False` → `UNKNOWN` (e.g. RL that may try another reorientation) |

**Images:** H × W × 3 uint8, **RGB** (MuJoCo renderer is RGB). Frames read with OpenCV (`cv2.imread`, `VideoCapture`) are BGR: pass `bgr=True`.

**Baseline (your own robot code):**
```python
r = gate.check_floor(camera.get_frame())
if r["decision"] == "UNKNOWN":          # face not visible from above
    grasp_and_lift(); reorient()
    r = gate.check_inspection(camera.get_frame())
else:
    grasp_and_lift()
place_in_bin(r["decision"])             # "OK" or "REWORK"
```
Or let the package run the whole sequence with your motions:
```python
log = gate.run_cycle(camera.get_frame, {
    "grasp_and_lift": my_grasp,          # each returns True to continue, False to stop
    "reorient": my_reorient,
    "sort": my_place,                    # my_place(branch), branch = "OK" | "REWORK"
})
```

**RL:** the policy moves the robot, the gate judges the image. E.g. inspection reward when `gate.check_inspection(frame, final=False)["face_visible"]` is True; final sorting decision from `check_floor` / `check_inspection` (the report keeps the OK/NOK decision in the vision pipeline, not in the policy).

**Cameras** (both give RGB frames with `get_frame()`):
```python
from color_detection import SimCamera, RealCamera, list_cameras
camera = SimCamera(model, data, camera="inspection_camera")   # MuJoCo, 640x480
camera = RealCamera(1)            # USB stand camera, 1920x1080 (Windows/macOS/Linux); list_cameras() to find the index
```

## Real cell: session setup (every lab session)

The search zones of `config.json` fit the simulated camera only. In the lab the zones are drawn on the live image at the start of each session, after placing robot, bins, dark mat and camera:

```
python color_detection/setup_zones.py --camera 1
```

| Key | Scene | What happens |
|---|---|---|
| `f` | **empty** dark mat | draw the floor zone (ENTER). It must lie entirely on the mat and contain every position the cube can have. Warning if > 2 % of it looks white (table, objects) |
| `c` | real cube on the mat, in the zone | measures the cube in the image and sets the floor-zone parameters |
| `i` | robot in inspection pose holding the cube | draw the inspection zone around the cube; the cube is measured on the same image |
| `w` | — | writes `config_real.json` (previous one kept as `.bak`) and a session record in `sessions/<date_time>/` (clean frame, frame with zones, effective full config) |
| `q` | — | quit (twice if unsaved) |

The live result of both zones is shown on the video while you work.

`config_real.json` contains **only the values that differ from `config.json`** (zones + `open_kernel_rel` + `max_cube_frac`); colors and thresholds stay in `config.json` (one place only). The two parameters are derived from the measured cube so the detector behaves as in simulation whatever the size of the drawn zone: `max_cube_frac` = 2 × cube area / zone area, `open_kernel_rel` = 6 % of the cube side. Until the cube is measured, fallback values are used (shown in red).

Redo the setup whenever camera, mat or robot inspection pose move. Not covered by the zones: cube position in millimetres (needs camera calibration), inspection poses that change at every cycle (zone would need joint angles), HSV re-tuning on the real filaments.

**What you must check in your setup**
- **Search zones** (`config.json → zones`, fractions of the image) are tuned for our scene: camera `inspection_camera`, nominal cube position, our `REORIENT` pose. If your camera, cube position or reorientation pose differ, re-tune them (`tests/test_detector.py --debug` draws zone and cube mask).
- Real camera: zones and HSV ranges must be tuned on real frames; a **dark matte mat** under the cube is required (see `../STATUS.md`).

## Camera calibration (for the cube position in RL)

Not needed by the baseline (cube always placed on the same mark). Needed to convert pixels into millimetres in the robot frame. Step-by-step lab procedure: `../LAB_CHECKLIST.md`.

| Tool | What | When | Output |
|---|---|---|---|
| `calibration/calibrate_lens.py` | lens (focal length, centre, distortion) from 15–20 views of a printed checkerboard; live coverage/tilt guidance; `--from-folder` recomputes from saved views | once per camera | `calibration/camera_lens.json`, views in `calibration/lens_views/` |
| `calibration/calibrate_camera_pose.py` | camera position from one view of the board flat on the table + tape measure of two board corners from the robot base (distance checked) | every time the camera moves | `calibration/camera_pose.json` (`T_robot_camera`), frame in `calibration/pose_views/` |

`calibrate_camera_pose.pixel_to_plane(u, v, K, dist, T_robot_camera, z_mm)` converts a pixel to (x, y) mm on a horizontal plane (`z_mm = 0` table, `25` top face of the cube). Tested on synthetic images with a known lens and camera (`tests/test_calibration.py`): with the estimated lens the error is ~0.2 mm; the real error is dominated by the tape measurements (±2 mm → ~±2 mm).

## Files
- `quality_gate.py` — `QualityGate`: the entry point described above; `merge_config()` applies `config_real.json` on top of `config.json`.
- `setup_zones.py` — session setup of the real cell (draw zones, measure cube, write `config_real.json`).
- `calibration/` — camera calibration tools (lens, camera position) and their results.
- `__init__.py` — makes the folder an importable package.
- `color_detector.py` — `detect(rgb, zone, config)`: isolates the cube (white body, inside a search zone), checks its size, then classifies the color in the inner part of the cube. Returns color + status (`OK` / `NOK` / `INSUFFICIENT_EVIDENCE` / `AMBIGUOUS` / `CUBE_NOT_ISOLATED`).
- `inspection_logic.py` — decision sequence, independent of MuJoCo: floor check → (reorient → inspection check) → sort. If there is still no valid color, the cube goes to **Rework** (status `unresolved_to_rework`, never accepted, counted apart from FAR/FRR).
- `frame_source.py` — image sources with the same `get_frame()` (RGB): `SimCamera` (MuJoCo, 640×480, `inspection_camera`), `RealCamera` (USB camera through OpenCV, right backend per OS), `list_cameras()`.
- `config.json` — all thresholds and search zones (simulation values). Never modified by the scripts.
- `config_real.json` — written by `setup_zones.py`: only the real-cell differences (zones). `sessions/` — one record per setup.
- `live_test.py` — live test with a real USB camera: draw the search zone with the mouse, see the result on the video, save raw frames (`s`). `python color_detection/live_test.py --camera 1` (`--list` to find the camera).
- `tests/` — `python color_detection/tests/test_detector.py [--debug]` (30 checks: synthetic + sim frames 640×480 + screenshots ~1370×1045); `python color_detection/tests/test_package.py` (13 checks: the folder copied alone into an empty project, imported as a package, no MuJoCo needed); `python color_detection/tests/test_setup_zones.py` (19 checks on the real camera frames of 10/11: white check, cube measurement, detection with drawn zones, overrides); `python color_detection/tests/test_calibration.py` (27 checks on synthetic images with a known lens and camera pose: lens recovered, held-out views, camera position, pixel → mm, mistakes refused).

## Usage in this repository
Integrated in `../sii_lab1/run_baseline.py` (vision decides; `--decision` = optional manual override):
```
python run_baseline.py --condition A --color red --save-frames frames
python run_baseline.py --condition B --color green --save-frames frames
```
Requirements: `mujoco numpy opencv-python pillow`. Input images must be **RGB** (not BGR).

## Known limits
- **Search zones** of `config.json` are valid only for the simulated camera, nominal cube start position and fixed `REORIENT` pose. Real cell: drawn every session with `setup_zones.py`.
- Cleaning step scales with zone size (`open_kernel_rel`); verified at two resolutions.
- Relies on the **white border** around the colored face (sim: 20 mm color on 25 mm face). The real cube must keep a white border.
- Unresolved inspection → cube sorted to Rework (agreed with the group).
- Two protections against the cube merging with white things around it: (1) **size check** — isolated region larger than `max_cube_frac` of the zone → `CUBE_NOT_ISOLATED`, no decision; (2) **interior only** — colors are counted after shrinking the cube mask (`interior_erode_rel` × cube size), so thin background slivers at the edge do not count.
- Isolation relies on the cube being the only large white thing in the zone: the light lab table looks "white", so a **dark matte mat** is used (allowed by the professor) and the search zone must lie entirely on it.

## To do
- Cube pose estimation (x, y, yaw) from the silhouette for RL (professor's requirement, see `../STATUS.md`).
- Physical cell: real camera frame source + config tuned on real images (dark mat, HSV ranges on the real filaments).
