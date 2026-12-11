"""Playable Lift benchmark with seeded specimen, resting face, yaw and XY."""
from so101.config import compose_run
from .cube_env import CubeEnv, pose_list, sample_pose


class LiftEnv(CubeEnv):
    task = "lift"

    def __init__(self, config=None):
        super().__init__(compose_run("lift_env") if config is None else config, ("right",), "lift the cube")

    @property
    def body(self):
        return self.cubes["red"].body

    @property
    def shape(self):
        return self.cubes["red"].shape

    def bounds(self):
        return self.cubes["red"].bounds()

    def contacts(self, cube=None):
        return super().contacts(self.cubes["red"] if cube is None else cube)

    def measure(self):
        height = float(self.bounds()[0][2])
        jaws, grasped = self.grasp(self.contacts())
        reason = None
        if grasped and height >= self.config.height_m:
            reason = "success"
        elif height < -self.station.layout.table_thickness_m:
            reason = "fall"
        return {"cube_pose": pose_list(self.body.entity.pose), "bottom_height_m": height,
                "contact_jaws": jaws, "grasped": grasped}, reason
