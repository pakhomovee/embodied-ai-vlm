"""Right-arm reversal of a stack: green starts on red and must end underneath it."""
import numpy as np
import sapien

from so101.config import compose_run
from .cube_env import sample_pose
from .stack_env import StackEnv


class SwapEnv(StackEnv):
    """Stack scoring from a stacked start. Success needs red grasped, then released and stable
    on green, with green on the table, so the original stack can never score."""
    task = "swap"

    def __init__(self, config=None):
        super().__init__(compose_run("swap_env") if config is None else config)
        self.prompt = "swap the stacked cubes so the red cube is on top"
        if self.config.stack_offset_m < 0 or self.config.stack_yaw_deg < 0:
            raise ValueError("Invalid stacked start")

    def placements(self, rng, zone, clearance):
        for attempt in range(1, 65):
            red, red_face, red_yaw = sample_pose(rng, zone, self.half)
            green, green_face, _ = sample_pose(rng, zone, self.half)
            # Give green the wanted yaw relative to red, keeping its sampled down face.
            relative = np.deg2rad(rng.uniform(-1, 1) * self.config.stack_yaw_deg)
            matrix = green.to_transformation_matrix()[:3, :3]
            axis = next(i for i in range(3) if abs(matrix[2, i]) < .5)
            present = np.arctan2(matrix[1, axis], matrix[0, axis])
            matrix = red.to_transformation_matrix()[:3, :3]
            axis = next(i for i in range(3) if abs(matrix[2, i]) < .5)
            turn = np.arctan2(matrix[1, axis], matrix[0, axis]) + relative - present
            rotation = sapien.Pose(q=[np.cos(turn / 2), 0, 0, np.sin(turn / 2)]) * sapien.Pose(q=green.q)
            angle = rng.uniform(-np.pi, np.pi)
            radius = self.config.stack_offset_m * np.sqrt(rng.uniform())
            centre = (red * sapien.Pose([0, 0, self.half[2]])).p + [
                radius * np.cos(angle), radius * np.sin(angle), 2 * self.half[2]]
            up = rotation.to_transformation_matrix()[:3, 2]
            pose = sapien.Pose(centre - up * self.half[2], rotation.q)
            yield attempt, {"red": (red, red_face, red_yaw),
                            "green": (pose, green_face, red_yaw + relative)}

    def _settle_start(self, zone, clearance):
        for _ in range(self.config.cube_settle_steps):
            self.world.scene.step()
        red, green = self.cubes["red"], self.cubes["green"]
        red_contacts, green_contacts = list(self.contacts(red)), list(self.contacts(green))
        low, high = red.bounds()
        return bool(np.all(low[:2] >= np.asarray(zone[0]) - 1e-6) and
                    np.all(high[:2] <= np.asarray(zone[1]) + 1e-6) and
                    self.supports(red_contacts, self.table_body) and
                    self.supports(green_contacts, red.body, red) and
                    self.released(red_contacts + green_contacts) and
                    all(np.linalg.norm(c.body.linear_velocity) <= .01 and
                        np.linalg.norm(c.body.angular_velocity) <= .2 for c in self.cubes.values()))
