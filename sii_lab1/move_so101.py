from pathlib import Path
import time

import mujoco
import mujoco.viewer
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = (
    BASE_DIR
    / "SO-ARM100"
    / "Simulation"
    / "SO101"
    / "sii_scene.xml"
)


model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)


# Reset simulation
mujoco.mj_resetData(model, data)

# If the model provides a predefined keyframe, use it
if model.nkey > 0:
    mujoco.mj_resetDataKeyframe(model, data, 0)


mujoco.mj_forward(model, data)


# Start from the current robot configuration
initial_ctrl = data.ctrl.copy()

# If actuator targets are all zero, initialize them
# using the current joint positions.
if np.allclose(initial_ctrl, 0):
    initial_ctrl = np.clip(
        data.qpos[:model.nu],
        model.actuator_ctrlrange[:, 0],
        model.actuator_ctrlrange[:, 1],
    )

data.ctrl[:] = initial_ctrl


print("Initial controls:", initial_ctrl)
print("Opening MuJoCo viewer...")


with mujoco.viewer.launch_passive(model, data) as viewer:

    start = time.time()

    while viewer.is_running():

        elapsed = time.time() - start

        # Start from the initial position
        data.ctrl[:] = initial_ctrl

        # Move only shoulder_pan
        data.ctrl[0] = initial_ctrl[0] + 0.30 * np.sin(elapsed * 0.8)

        # Make sure we never exceed actuator limits
        data.ctrl[0] = np.clip(
            data.ctrl[0],
            model.actuator_ctrlrange[0, 0],
            model.actuator_ctrlrange[0, 1],
        )

        mujoco.mj_step(model, data)

        viewer.sync()

        time.sleep(model.opt.timestep)