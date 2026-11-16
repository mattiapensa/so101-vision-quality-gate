# Project status and decisions

Last update: 16/11/2026 evening (calibration tools + lab checklist for 17/11). Read this first when resuming work.

## Where we are

- Vision pipeline (`color_detection/`): fixed search zone → isolate the white cube body (silhouette) → count color inside it → OK / NOK / undecided. Undecided after inspection → Rework.
- Simulation updated on 05/11 to match the lab:
  - robot colors as the real arm (orange arm, pink-red base, **red gripper body** = worst case for the real red bracket on top of the gripper, not modelled);
  - table **neutral light grey**, as the stand camera sees it (HSV S 0–4, V 170–190).
- With the realistic table, the white cube is **not separable from the table**: every batch trial ends `CUBE_NOT_ISOLATED` → Rework (no false accepts, but no decisions).
- On the blue test floor, the red gripper never caused a false OK (500 random cases). In inspection, under strong light, the orange arm can merge with the cube → undecided → Rework (safe).

## Decisions

| Topic | Decision |
|---|---|
| Camera | Innomaker on the stand (already mounted, same geometry as the sim). No depth needed for now. |
| Table contrast | **Allowed by the professor (10/11): a dark mat on the table.** Must be black or dark grey, **matte**; never red, green or blue (e.g. no green cutting mat). |
| Cube silhouette (white body) | **Stays the main method**: with the mat it works again. Not removed. |
| Search zone vs mat | **The search zone must lie entirely inside the mat** (if it touches the light table, the table is taken as the white object → `CUBE_NOT_ISOLATED`). Mat larger than the area where the cube can be, fixed to the table. Plain color preferred (no light drawings). |
| "Search zone computed from known cube position" (discussed 05/11) | **Dropped for the cube on the table**: it assumed the position was known. Still possibly useful for the inspection pose (cube in the gripper, position from joint angles). |

## First test with the real camera (10/11)

Stand camera (Innomaker 1080p) connected to the laptop, `color_detection/live_test.py`, test objects: white box (same filament as the future cube) + fully colored toy cubes, on a black mat. Raw frames in `color_detection/tests/live/` (index in its README).

- On the mat the white silhouette is found correctly; red → OK, blue → NOK, two colors → AMBIGUOUS, colored cubes **outside** the white object are ignored.
- Without the mat → `CUBE_NOT_ISOLATED` (fail-safe), as expected.
- Green hue of the toy cube H ≈ 84–90, outside the config range 40–85 → green not recognized (→ Rework, safe but wrong reason). Red measured H 167–172, blue H 101–109. **Fixed on 16/11, see below.**
- Rough scale from the iPhone 12 (146.7 mm) next to the mat: **≈ 0.46 mm/px** → cube ≈ 54 px, colored face ≈ 43 px. To be confirmed with the checkerboard.
- Camera **not yet in its final position**: these frames are for developing/testing detection, not for camera-to-robot calibration.

## color_detection as a package for the team (16/11)

Teammates improved the baseline and work on RL with their own code. The vision is now a self-contained folder they copy as is:

- `from color_detection import QualityGate` → `check_floor(img)`, `check_inspection(img)` return `OK` / `REWORK` / `UNKNOWN` (rules agreed with the group inside); `run_cycle(...)` runs the whole sequence with their robot motions. Details and examples: `color_detection/README.md`.
- Works without MuJoCo; tested by copying the folder alone into an empty project (`tests/test_package.py`).
- Our `sii_lab1/run_baseline.py` is unchanged and still works; it is **not** meant to replace the teammates' baseline.
- `RealCamera` (USB camera, right OpenCV backend on Windows **and macOS**; `live_test.py` used a Windows-only backend before).

## Session setup of the search zones (16/11)

The floor zone of `config.json` was fixed (tuned on the simulated camera) → fragile if the real camera moves. Now, at every lab session: `python color_detection/setup_zones.py --camera 1` → draw floor zone on the empty mat (automatic check that it contains no white), measure the real cube, draw the inspection zone with the robot in inspection pose, save.

- Writes `color_detection/config_real.json` with **only the differences** from `config.json` (zones + 2 parameters derived from the measured cube size). Decision (16/11): differences file on top of `config.json`, so thresholds stay in one place and simulation is untouched; colors can be added there later if the real filaments need different HSV ranges.
- Session record in `color_detection/sessions/<date_time>/` (frame, frame with zones, full effective config). Kept in the repo.
- Use in the real cell: `QualityGate(overrides_path="color_detection/config_real.json")`.
- Tested on the real frames of 10/11 (`tests/test_setup_zones.py`, 18/18). The interactive window itself is tested only with simulated key presses: **first real use on Monday in the lab**.
- Not solved by the zones: cube position in mm (camera calibration), inspection pose changing at every cycle (RL), HSV re-tuning.

## Color ranges (16/11)

Real cubes: white printed cubes (same filament as the box of 10/11) with colored paper/cardstock squares glued on one face; exact papers not chosen yet, the green of 10/11 may be used for tests.

- **Green widened 40–85 → 40–92** (in `config.json`, one set of colors for sim and real). Rationale: green↔blue confusion would not change the bin (both NOK → Rework); a gap 93–94 is kept before blue (95).
- **Red NOT changed** (170–179 + 0–8): it is the decision-critical color (a false red = false accept). Lowering it approaches pink/purple, raising it approaches the robot's orange arm (some pixels at H 5–8). Measure the final red material first.
- Check: sim robustness on the blue test floor before/after identical (1458 sweep + 500 random cases, 0 wrong, same outcomes); detector tests 30/30; real frames: green in the box now NOK (test added, fails with the old range). No other pixels of the scene fall in the new band 86–92 inside the floor zone.
- The real frames of 10/11 are now **tuning data**: the honest evaluation (FAR/FRR) needs new frames of the final cubes, not used for tuning.
- Advice for the papers: saturated, matte, uniform colors (cardstock rather than hand-colored paper); 20×20 mm centered, keep the 2.5 mm white border.

## Calibration tools for the cube position (16/11)

Baseline vs RL: in the **baseline** the motions are fixed, so the cube is always put on the same mark and the vision only gives the color. In **RL** the cube moves (±20 mm, small yaw) and the robot must know where it is → pixels must become millimetres in the robot frame.

- `calibration/calibrate_lens.py` (lens, once per camera) and `calibration/calibrate_camera_pose.py` (camera position, every time the camera moves; robot link from two corners measured with a tape). Ready for the lab; tested on synthetic images (`tests/test_calibration.py`, 27/27); interactive windows tested only with simulated key presses.
- Still to write (after asking the professor how the position is used in RL): cube x, y, yaw from the silhouette with these files.
- Raw calibration views are kept in the repo (recompute offline possible).

## New requirement (professor, 10/11)

During RL the robot must **know where the cube is**, not only its color.

- Estimate **x, y and yaw** of the cube on the table from the silhouette: pixel → table plane at known cube height (no depth needed). Yaw only in −45°…+45° (cube symmetry). Soft gripper fingers tolerate small errors.
- Range from the report: offsets ±10 / ±20 mm and small yaw (batch uses ±10°). The mat must cover at least this area (A4 recommended).
- Needs **camera calibration**: intrinsics + lens distortion (wide-angle lens) + camera pose relative to the robot base.
- Report (pick-up module) says: *State: fixed-camera RGB observations, joint positions, gripper state*; comparison table says *RGB/state-based observations*. Adding the estimated cube pose to the state is consistent with that.
- **Open question for the professor:** must the estimated cube pose be an explicit input of the RL policy, or is it enough that the policy learns to grasp the cube from the image? Possible middle ground: image + estimated pose.

## Next steps

1. Add the dark mat to the simulation (size/color as the real one) and re-run `batch_trials.py` and `robustness_vision.py`.
2. Implement cube pose estimation (x, y, yaw) from the silhouette; measure the error in simulation against the true pose.
3. Lab 17/11: follow `LAB_CHECKLIST.md` (stand fixed → lens → cube mark with the robot → mat → camera position → zones → colors if the papers exist → push).
4. Ask the teammates: one frame of their simulation (cube on the floor + in inspection) and how RL inspects (fixed or variable pose). Ask the professor: cube pose as explicit RL input or not.

## Working on two computers

Start of session: `git pull`. End of session: `git add -A` → `git commit -m "..."` → `git push`.
