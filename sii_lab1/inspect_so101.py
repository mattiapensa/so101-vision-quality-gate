from pathlib import Path
import mujoco

MODEL_PATH = "SO-ARM100/Simulation/SO101/scene.xml"

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))

print("\n MODEL ")
print("nq:", model.nq)
print("nv:", model.nv)
print("nu:", model.nu)

print("\n JOINTS ")
for i in range(model.njnt):
    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        i
    )

    print(i, name)

print("\n ACTUATORS ")
for i in range(model.nu):
    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        i
    )

    print(
        i,
        name,
        "ctrlrange =",
        model.actuator_ctrlrange[i]
    )
