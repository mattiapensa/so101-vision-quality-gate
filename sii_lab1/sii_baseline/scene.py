"""MuJoCo scene initialization for SII Scenario B.

Condition A: painted face is UP (the fixed camera should see it).
Condition B: painted face is DOWN (active inspection required).
The true color is used only to configure and later evaluate a trial; it must
never be passed to the visual classifier at inference time.
"""
from pathlib import Path
import mujoco
import numpy as np

SCENE_XML = (Path(__file__).resolve().parents[1] / "SO-ARM100" / "Simulation"
             / "SO101" / "sii_scene.xml")
RGBA = {
    "red": (0.90, 0.08, 0.08, 1.0),
    "green": (0.08, 0.85, 0.13, 1.0),
    "blue": (0.08, 0.18, 0.95, 1.0),
}
CUBE_START_XYZ = (0.28, 0.0, 0.0125)


def load_scene():
    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data = mujoco.MjData(model)
    return model, data


def reset_trial(model, data, *, color="red", condition="B"):
    """Reset physics and configure the cube; A=up, B=down.

    No hard-coded MuJoCo qpos offsets: free joint address is queried by name.
    The actuators are initialized at their associated joint positions.
    """
    color = color.lower()
    condition = condition.upper()
    if color not in RGBA:
        raise ValueError(f"Unknown color {color!r}. Choose {tuple(RGBA)}")
    if condition not in ("A", "B"):
        raise ValueError("Condition must be A (face up) or B (face down)")
    mujoco.mj_resetData(model, data)
    j = model.joint("cube_freejoint")
    qadr = int(model.jnt_qposadr[j.id])  # scalar index of cube free joint
    data.qpos[qadr:qadr + 3] = CUBE_START_XYZ
    # Scalar-first quaternion: 180-degree rotation about the X axis for A.
    data.qpos[qadr + 3:qadr + 7] = (0, 1, 0, 0) if condition == "A" else (1, 0, 0, 0)
    # RGBA is a model parameter, not an observation used in classification.
    model.geom_rgba[model.geom("inspection_face").id] = RGBA[color]
    # Gripper/arm position-actuator targets = associated joint qpos.
    for i in range(model.nu):
        joint_id = int(model.actuator_trnid[i, 0])
        if joint_id >= 0:
            qposadr = int(model.jnt_qposadr[joint_id])
            target = float(data.qpos[qposadr])
            if model.actuator_ctrllimited[i]:
                target = np.clip(target, *model.actuator_ctrlrange[i])
            data.ctrl[i] = target
    mujoco.mj_forward(model, data)
    return {"ground_truth_color": color, "condition": condition}


def describe_scene(model, data):
    """Report world coordinates useful for choosing grasp/placement waypoints."""
    mujoco.mj_forward(model, data)
    bodies = ("inspection_cube", "ok_bin", "rework_bin",
              "inspection_target", "camera_post")
    return {name: data.body(name).xpos.copy().round(4).tolist() for name in bodies}
