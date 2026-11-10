# Color detection — SII Lab 1, Scenario B

Decides the cube color from the camera image only (red = OK, green/blue = NOK).
The ground-truth color set in the simulation (`--color`) is never used by the decision.

## Files
- `color_detector.py` — `detect(rgb, zone, config)`: isolates the cube (white body, inside a search zone), checks its size, then classifies the color in the inner part of the cube. Returns color + status (`OK` / `NOK` / `INSUFFICIENT_EVIDENCE` / `AMBIGUOUS` / `CUBE_NOT_ISOLATED`).
- `inspection_logic.py` — decision sequence, independent of MuJoCo: floor check → (reorient → inspection check) → sort. If there is still no valid color, the cube goes to **Rework** (status `unresolved_to_rework`, never accepted, counted apart from FAR/FRR).
- `frame_source.py` — image source. `SimCamera` (MuJoCo, 640×480, `inspection_camera`). `RealSenseCamera` not written yet.
- `config.json` — all thresholds and search zones (simulation values).
- `live_test.py` — live test with a real USB camera: draw the search zone with the mouse, see the result on the video, save raw frames (`s`). `python color_detection/live_test.py --camera 1` (`--list` to find the camera).
- `tests/` — `python color_detection/tests/test_detector.py [--debug]` (30 checks: synthetic + sim frames 640×480 + screenshots ~1370×1045).

## Usage
Integrated in `../sii_lab1/run_baseline.py` (vision decides; `--decision` = optional manual override):
```
python run_baseline.py --condition A --color red --save-frames frames
python run_baseline.py --condition B --color green --save-frames frames
```
Requirements: `mujoco numpy opencv-python pillow`. Input images must be **RGB** (not BGR).

## Known limits
- **Fixed search zones** (`config.json → zones`): valid only for the current camera pose, nominal cube start position and fixed `REORIENT` pose. If any of these change, re-tune the zones.
- Cleaning step scales with zone size (`open_kernel_rel`); verified at two resolutions.
- Relies on the **white border** around the colored face (sim: 20 mm color on 25 mm face). The real cube must keep a white border.
- Unresolved inspection → cube sorted to Rework (agreed with the group).
- Two protections against the cube merging with white things around it: (1) **size check** — isolated region larger than `max_cube_frac` of the zone → `CUBE_NOT_ISOLATED`, no decision; (2) **interior only** — colors are counted after shrinking the cube mask (`interior_erode_rel` × cube size), so thin background slivers at the edge do not count.
- Isolation still relies on the cube being the only large white thing in the zone. A light table (the real lab one) can look "white": next step is an isolation that does not depend on white (background subtraction / D415 depth).

## To do
- **Before RL: geometric search zone** — compute the zone each frame by projecting the known 3D cube position (gripper from joint angles; fixture nominal ± tolerance) with the camera parameters. Needed because cube pose varies in Phase 2.
- Physical cell: `RealSenseCamera.get_frame()` (RGB) + `config_real.json` tuned on real images (light wood table: check white threshold; dark mat as fallback).
- Batch trials and metrics (FAR, FRR, unresolved rate).
