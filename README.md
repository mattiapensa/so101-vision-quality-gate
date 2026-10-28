# SO-101 Vision Quality Gate

A robotic quality-inspection cell: an **SO-101 arm** picks up a cube, a **fixed camera** checks the color of its marked face, and the arm sorts the cube into an **OK** or **REWORK** bin.
Developed in simulation (**MuJoCo**) with color detection in **OpenCV**, as a step towards the physical cell (SO-101 + Intel RealSense D415).

Course project — SII Lab 1, Scenario B — MERSIM, NOVA FCT.

## How to contribute (team workflow)

**Once — get the project on your computer** (Git installed, invitation to the repo accepted):

```
git clone https://github.com/mattiapensa/so101-vision-quality-gate.git
cd so101-vision-quality-gate
pip install -r requirements.txt
```

`clone` downloads the project **once**. After that you never download it again: you only sync the changes.

**Every time you work:**

```
git checkout main
git pull                                  # 1. get the latest changes of the team
git checkout -b yourname/short-topic      # 2. new branch for your change, e.g. joao/grasp-offsets
# ... edit, run, test ...
git status                                # 3. check what changed
git add <files>                           # 4. choose the files to save
git commit -m "What you changed and why"  # 5. save a snapshot (local)
git push -u origin yourname/short-topic   # 6. send your branch to GitHub
```

Then on GitHub open a **Pull Request** from your branch into `main` (GitHub shows a "Compare & pull request" button). A teammate reviews it, then it is merged. After the merge, everyone runs `git checkout main` and `git pull`.

**Team rules**
- Do not commit directly to `main`: always a branch + Pull Request.
- One branch = one topic (small and focused is easier to review).
- Pull before starting work, to avoid conflicts.
- Never commit generated outputs (`results/`, `frames/`, caches): `.gitignore` already excludes them.
- If you change thresholds in `config.json`, say in the Pull Request why and which tests you ran.

## The task

| Item | Specification |
|---|---|
| Cube | 25 mm, white, one 20 mm colored square on one face (2.5 mm white border) |
| Decision | **red = OK**, **green / blue = NOK → Rework** |
| Start | cube on a fixture, colored face up (condition A) or down (condition B) |
| Unresolved | no valid color after inspection → **Rework** (never accepted, logged separately) |

The decision uses **only the camera image**. The ground-truth color set in the simulation (`--color`) is used to build the scene and to score results, never to decide.

## How it works

```
camera frame, cube on the floor ──► color visible?
   yes ─► grasp, lift ─► sort (OK / REWORK)
   no  ─► grasp, lift ─► reorient face to camera ─► camera frame ─► color visible?
                                                       yes ─► sort
                                                       no  ─► REWORK (fail-safe)
```

Color detection (`color_detection/color_detector.py`):
1. **Isolate the cube** inside a fixed search zone by its white body (low saturation, high value), clean thin structures, keep the largest compact region, fill its convex hull.
2. **Size check**: a region much larger than one cube means the cube merged with the background → `CUBE_NOT_ISOLATED`, no decision.
3. **Classify** the color in HSV on the inner part of the cube only (red uses two hue ranges); a color must cover ≥ 10 % of the cube.
4. Status: `OK` / `NOK` / `INSUFFICIENT_EVIDENCE` / `AMBIGUOUS` / `CUBE_NOT_ISOLATED`.

All thresholds and zones are in `color_detection/config.json`.

## Repository structure

```
color_detection/            vision module (independent of MuJoCo)
  color_detector.py         detect(rgb, zone, config)
  inspection_logic.py       decision sequence (floor → reorient → inspection → sort)
  frame_source.py           camera sources (SimCamera; RealSense to do)
  config.json               thresholds and search zones
  tests/                    detector tests (synthetic + sim frames + screenshots)
sii_lab1/                   simulation, robot motion, experiments
  run_baseline.py           full cycle with vision (main entry point)
  run_baseline_original.py  original baseline (manual decision, no vision)
  batch_trials.py           headless batch trials + metrics (FAR, FRR, …)
  robustness_vision.py      robustness of the color detection to light/sensor/scene changes
  teach_*.py, replay_grasp.py, *_waypoints.json   waypoint teaching and replay
  sii_baseline/             scene reset (cube color / orientation)
  SO-ARM100/Simulation/SO101/   arm model, meshes, workcell scenes (sii_scene.xml)
```

## Setup

Tested with Python 3.13 (conda environment), mujoco 3.x, OpenCV 4/5.

```
pip install -r requirements.txt
```

The 3D viewer uses `mujoco.viewer.launch_passive`: on **macOS** run the viewer scripts with `mjpython` instead of `python`.

## Usage

From `sii_lab1/`:

```
python run_baseline.py --condition A --color red              # face up: decided on the floor
python run_baseline.py --condition B --color green            # face down: reorient + inspect
python run_baseline.py --condition B --color blue --save-frames frames
python batch_trials.py --quick                                # 6 headless trials
python batch_trials.py                                        # 66 trials (pose offsets + yaw)
python robustness_vision.py --mode both                       # robustness test (~15–20 min)
python robustness_vision.py --mode both --scene original      # same, on the original blue floor
```

Detector tests (from the repository root):

```
python color_detection/tests/test_detector.py          # 30 checks
python color_detection/tests/test_detector.py --debug  # also saves overlay images
```

Results are written to `sii_lab1/results/` and `sii_lab1/results_robustness/` (not tracked by git).

## Current status (simulation)

- Full vision-driven cycle working for conditions A and B, all three colors.
- Batch trials: no false accepts, no false rejects on decided trials.
- Robustness (500 random variations inside realistic ranges): no wrong decisions; undecided cases occur when the light table reads as "white" under cool white balance (the cube is then not isolated and no decision is taken).

## Known limits / next steps

- **Search zones are fixed** (valid for the current camera pose and cube positions). Before RL: compute the zone from the known 3D cube position and the camera model.
- Isolation relies on the white cube body: on a light table, background subtraction or depth (D415) is the next step.
- Physical cell: `RealSenseCamera` frame source and a config tuned on real images.

## Credits

Arm model and meshes from [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) by TheRobotStudio (license in `sii_lab1/SO-ARM100/LICENSE`).
