# Lab checklist — camera setup and calibration

For the lab session with the stand camera on the **Windows laptop**. Total ≈ 1 h 15 min, robot needed only for ~5 min.
Every step says: command, time, what to check, what is saved, plan B. Do the steps **in this order** (later steps need the earlier ones).

## What to bring
- [ ] Checkerboard printed on A4 (9 × 6 inner corners, 25 mm squares), **glued flat on rigid cardboard**
- [ ] Ruler (to measure a printed square) and tape measure
- [ ] Black matte mat, adhesive tape (to mark stand, mat and cube position)
- [ ] White box + toy cubes (red/green/blue); printed white cube + colored papers **if available**

---

## 0. Start (5 min)
In the terminal, one command at a time:
```
cd "C:\NOVA FCT\2nd Year\SII"
conda activate sii
git pull
python color_detection/tests/test_detector.py
python color_detection/tests/test_package.py
python color_detection/tests/test_setup_zones.py
python color_detection/tests/test_calibration.py
python color_detection/live_test.py --list
```
- **Check:** `git pull` downloads the new files; the four tests end with `30/30`, `13/13`, `28/28`, `27/27`; the camera list shows the USB camera (usually index 1).
- **Measure one printed square with the ruler** (e.g. 24.8 mm). Use that value as `--square-mm` everywhere below. Write it here: ______ mm
- **Plan B:** a test fails → stop and send the output. Camera missing → reconnect USB, run `--list` again.

## 1. Stand (5 min, with the team)
- Put the stand where the team decides (similar to the simulation: opposite the robot, slightly to the side, sees the cube area and the inspection area).
- **Mark it on the table with tape** (base corners). Note the camera height: ______ cm
- **From now on the stand must not move.** If it moves: redo steps 5 and 6 (not 2).

## 2. Lens (10–15 min) — no robot, no cube needed
```
python color_detection/calibration/calibrate_lens.py --camera 1 --square-mm <measured>
```
- Hold the board **still and whole** in the image. `SPACE` saves a view. Take **15–20 views**: near and far, in the centre and **near every border and corner** (all coloured cells green), and **tilted** in different directions (counter `tilted ≥ 5`). `u` removes the last view.
- `c` computes. **Check:** error **< 0.5 px**, no warnings; `d` shows the corrected image: straight edges (table, board) must look straight, also near the borders.
- **Saved:** `color_detection/calibration/camera_lens.json` + views in `calibration/lens_views/<date_time>/`.
- **Plan B:** error > 0.5 px → remove blurred views with `u`, add more; can also be recomputed later from the saved views:
  `python color_detection/calibration/calibrate_lens.py --from-folder color_detection/calibration/lens_views/<date_time> --square-mm <measured>`

## 3. Robot slot A (2 min, needs a teammate) — where the cube goes
- Teammate moves the robot to the **grasp pose** of the baseline (gripper open, down, where it would grasp).
- Put the cube (or a toy cube) **between the open fingers**; mark the position on the table with an **L of tape**.
- Mark also the **robot base centre** and the **x direction** (base → cube point) with tape: needed in step 5.
- **Plan B:** robot not available → measure 28 cm in front of the base centre, on the robot's axis (simulation value); mark it as provisional.

## 4. Mat (2 min)
- Black mat centred on the cube mark, **cube area well inside** (cube may move ±2 cm in RL). Tape the mat corners.

## 5. Camera position (5–10 min) — board flat on the mat
```
python color_detection/calibration/calibrate_camera_pose.py --camera 1 --square-mm <measured>
```
- Board **flat** on the mat, near the cube mark, long side roughly along the robot x direction. `SPACE` computes.
- **Check:** error **< 1 px**; the yellow 5 cm grid runs along the board squares; the camera height printed ≈ the measured one.
- `w` saves. **Do not move the board yet.**
- With the tape measure, from the **robot base centre**: position of the **RED** corner and of the **BLUE** corner, in mm: **x** = forward (towards the cube), **y** = to the robot's **left** (negative to the right).
  RED: x ______ y ______   BLUE: x ______ y ______
```
python color_detection/calibration/calibrate_camera_pose.py --robot-origin-mm <RED x> <RED y> --robot-xend-mm <BLUE x> <BLUE y>
```
- **Check:** accepted (the RED–BLUE distance must match 8 squares, ±5 mm), it prints the camera position in the robot frame.
- **Saved:** `color_detection/calibration/camera_pose.json` + frame in `calibration/pose_views/`.
- **Plan B:** measurement refused → re-measure both corners. Robot frame unclear → save the pose anyway (`w`), add the measurements later with the second command.

## 6. Search zones (10 min) + Robot slot B (3 min)
```
python color_detection/setup_zones.py --camera 1
```
- `f` with the **mat empty**: draw the floor zone, fully on the mat, around the cube mark with ~2–3 cm margin. **Check:** no red warning about white.
- Put the cube (or the box with a colored cube inside) on the mark → `c` measures it. Live result should show the right color.
- **Robot slot B (teammate):** robot in **inspection pose** holding the cube → `i`, draw the inspection zone around the cube (not including the red bracket if possible).
- `w` saves. **Saved:** `color_detection/config_real.json` + `color_detection/sessions/<date_time>/`.
- **Plan B:** no real cube → measure the box with `c` (provisional; redo `c` when the cube exists). Robot busy → skip `i`, do it later.

## 7a. Colors — ONLY if the final cube + papers are available (10 min)
```
python color_detection/live_test.py --camera 1
```
- Draw the zone (`r`) around the cube mark. For **each color** (red, green, blue), cube with the paper face up: check the live result, press `s` to save 2–3 frames (different positions on the mark ±2 cm).
- Click on the colored face to read H S V: note **red** values (decision-critical): H ______ S ______
- These frames are for **checking** the colors. Frames for FAR/FRR are taken **later**, not used for tuning.

## 7b. Without the final cube
- Skip 7a. Optional: same frames with the toy cubes in the box (as on 10/11).

## 8. Save everything (2 min)
```
git add -A
git commit -m "Lab session: lens + camera pose calibration, session zones"
git push
```
- **Check:** `git status` → `nothing to commit`, `up to date with 'origin/main'`.

---

## After the session (at home, no lab needed)
- Cube position (x, y, yaw) from the silhouette, using `camera_lens.json` + `camera_pose.json` (to be written, after asking the professor how the position is used in RL).
- Color ranges: compare the red/green/blue of the papers with `config.json`.
