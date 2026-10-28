"""Image sources for the color detector.

Every source exposes the same method, get_frame(), returning an
H x W x 3 uint8 NumPy array in RGB order. The rest of the code (detector and
inspection logic) never knows where the frame comes from.

Available now:
  SimCamera  - MuJoCo renderer on a scene camera (simulation).
Planned:
  RealSenseCamera - Intel RealSense D415 (physical cell), same get_frame().
"""


class SimCamera:
    """Renders the view of a MuJoCo camera (default: inspection_camera).

    Same renderer and resolution as run_sii_scene.py --snapshot, but the frame
    is returned in memory instead of being written to a file.
    Note: MuJoCo's default offscreen buffer is 640x480; larger sizes require
    <visual><global offwidth=... offheight=.../> in the scene XML.
    """

    def __init__(self, model, data, camera="inspection_camera",
                 width=640, height=480):
        import mujoco  # imported here so this module loads without MuJoCo
        self.data = data
        self.camera = camera
        self.renderer = mujoco.Renderer(model, height=height, width=width)

    def get_frame(self):
        self.renderer.update_scene(self.data, camera=self.camera)
        return self.renderer.render().copy()  # RGB, uint8, H x W x 3

    def close(self):
        self.renderer.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
