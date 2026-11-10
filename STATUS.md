# Project status and decisions

Last update: 10/11/2026 (afternoon: first test with the real camera). Read this first when resuming work.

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
- **Green hue of the toy cube H ≈ 84–90, outside the config range 40–85** → green not recognized (→ Rework, safe but wrong reason). Red measured H 167–172, blue H 101–109. **HSV ranges must be re-tuned on the real cube filaments** (one frame per color when the printed cube exists); green can be widened to ~93 without touching blue.
- Rough scale from the iPhone 12 (146.7 mm) next to the mat: **≈ 0.46 mm/px** → cube ≈ 54 px, colored face ≈ 43 px. To be confirmed with the checkerboard.
- Camera **not yet in its final position**: these frames are for developing/testing detection, not for camera-to-robot calibration.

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
3. Lab (next access: Monday 16/11): checkerboard photos for camera calibration (print an A4 checkerboard, 15–20 poses), printed cube with one frame per color (HSV re-tuning), final camera position + reference on the table, photo with the robot in inspection pose.

## Working on two computers

Start of session: `git pull`. End of session: `git add -A` → `git commit -m "..."` → `git push`.
