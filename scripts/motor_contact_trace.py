"""Passive instrumentation for the unscored, full-length motor replay.

Arrays indexed by command, solver tick, cube, and contact partner use the
orders in 'cube_names' and 'partners'. Finger contacts on both hands are
kept. An impact between two cubes appears once in each cube's trace.
"""

import numpy as np


class ContactTrace:
    def __init__(self, env, length):
        self.scene = env.world.scene
        self.cubes = tuple(env.cubes.values())
        self.index = {obj.body: i for i, obj in enumerate(self.cubes)}
        self.partners = {env.table_body: 0, **{body: 1 for body in self.index}}
        names = ["table", "cube"]
        for side, drive in env.drives.items():
            for link in drive.arm.links:
                if link.name == "gripper_link":
                    self.partners[link] = len(names)
                    names.append(f"{side}_fixed")
                elif link.name == "moving_jaw_so101_v1_link":
                    self.partners[link] = len(names)
                    names.append(f"{side}_moving")
        names.append("other")
        self.other = len(names) - 1
        self.substeps = env.substeps
        n = (length, self.substeps, len(self.cubes), len(names))
        self.impulse = np.zeros(n, dtype=np.float32)
        self.depth = np.zeros(n, dtype=np.float32)
        self.quat = np.empty((length, len(self.cubes), 4), dtype=np.float32)
        self.velocity = np.empty((length, len(self.cubes), 3), dtype=np.float32)
        self.spin = np.empty_like(self.velocity)
        self.count = 0
        self.min_impulse = env.config.min_normal_impulse
        self.output = {
            "cube_names": np.array(list(env.cubes)),
            "partners": np.array(names),
            "normal_impulse_ns": self.impulse,
            "penetration_mm": self.depth,
            "cube_quat_wxyz": self.quat,
            "cube_linear_m_s": self.velocity,
            "cube_angular_rad_s": self.spin,
        }

    def tick(self, metrics, tick):
        if tick != self.count + 1:
            raise RuntimeError("Contact trace requires consecutive solver ticks")
        i, j = divmod(self.count, self.substeps)
        self.count += 1
        for contact in self.scene.get_contacts():
            a, b = contact.bodies
            if a not in self.index and b not in self.index:
                continue
            impulse = depth = 0.0
            for point in contact.points:
                force_step = abs(float(point.normal @ point.impulse))
                impulse += force_step
                if force_step > self.min_impulse:
                    depth = max(depth, -1000 * point.separation)
            for obj, other in ((a, b), (b, a)):
                if obj not in self.index:
                    continue
                index = (i, j, self.index[obj], self.partners.get(other, self.other))
                self.impulse[index] += impulse
                self.depth[index] = max(self.depth[index], depth)
        if j == self.substeps - 1:
            for k, cube in enumerate(self.cubes):
                self.quat[i, k] = cube.pose.q
                self.velocity[i, k] = cube.body.linear_velocity
                self.spin[i, k] = cube.body.angular_velocity
