# SII Scenario B — baseline development

## Implemented in this package (Phase 1, awaiting MuJoCo/WSL runtime validation)

- `SO-ARM100/Simulation/SO101/sii_scene.xml` now includes `ok_bin`,
  `rework_bin`, collision geometry and `ok_drop_site` / `rework_drop_site`.
  Geometric bin centres: OK = (0.19, -0.22, 0); REWORK = (0.19, +0.22, 0) metres.
- `move_so101.py`, `inspect_so101.py` now point to `sii_scene.xml`.
- `sii_baseline/scene.py`: reproducible reset with 3 face colours and 2 orientations.
- `run_sii_scene.py`: headless structural/pose check, interactive viewer and
  inspection-camera screenshot.

## Run from the project root (WSL Ubuntu)

```bash
cd ~/projects/sii_lab1
python -m pip install mujoco numpy pillow
python run_sii_scene.py --condition A --color green
python run_sii_scene.py --condition B --color red
python run_sii_scene.py --condition A --color blue --snapshot camera_A_blue.png --no-viewer
```

If the viewer cannot open, test scene compilation first with:
`python run_sii_scene.py --condition B --no-viewer`.
If snapshots fail with an OpenGL error, check WSLg/OpenGL before modifying
robot physics or camera coordinates.

## What to verify on WSL before calibrating grasp waypoints

1. The XML compiles and camera `inspection_camera` resolves.
2. Both bins are separate from the pickup fixture and robot, with no
   initial interpenetration; evaluate collisions after the simulation advances.
3. In condition A the face colour is visible from the fixed camera; in
   condition B there should be insufficient coloured-face evidence.
4. Cube stays on fixture and does not fall when the simulation starts.
5. Whether both bins are reachable by the gripper, by manually moving it.

## Next coding phase (NOT implemented yet)

- Joint-space waypoints and smooth time-parameterized controls for HOME,
  PRE_GRASP, GRASP, LIFT, INSPECTION, OK/REWORK PLACE.
- Gripper force/contact/slip validation.
- Camera RGB -> HSV and minimum colour-area thresholds, independently
  calibrated from screenshots (avoid blindly selecting HSV constants).
- Supervisor with A/B branches, reinspection limits and recovery.
- Batch tests, log and metrics.

Do not use `ground_truth_color` as classifier input: it is exclusively for
setup and evaluation. Red=OK; green/blue=NOK; hidden/uncertain=inspect further.
