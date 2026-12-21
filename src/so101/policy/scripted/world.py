"""What the scripted skills may know about the scene, from two sources.

``SimWorld`` reads simulator object state. The course allows that for data collection
and scoring only. ``CameraWorld`` uses only what the deployable policy receives (RGB
frames, joint state and the prompt) plus fixed station calibration from the configs:
the front camera's lens and mount, the arm mounts and the zone rectangles. It is the
deployable variant, and it runs unchanged on the course console.
"""
import numpy as np
import sapien

from so101.actuator.ta import joint_offsets_deg, root_offset_m
from so101.actuator.targets import JOINTS, JointTargets
from so101.config import compose_run
from so101.simulator.setup import station_from

from .kinematics import face_yaws
from .perception import CUBE, FrontCamera, detect

FULL_VIEW = 0.9   # fraction of the first clear view's top-face pixels needed to update an estimate
HELD_PCT = 6.0   # measured opening this far above the closed-on-air reading: the jaws stopped on a cube
# Held-cube centre in tool coordinates, beyond GRASP_OFFSET (metres). The squeeze pushes the
# cube against the fixed jaw, so it is a property of the jaw geometry, not of the grasp:
# 12 Stack grasps per profile, spread under 1 mm. The TA profile's fitted jaw geometry
# moves the fixed jaw by 7 mm along the jaw axis.
HELD_OFFSETS = {"nominal": np.array([0.0040, -0.0003, 0.0022]),
                "ta_fixed": np.array([0.0110, -0.0001, 0.0047])}


def held_offset_for(arm):
    """HELD_OFFSETS entry for an arm config: the fitted TA jaws, or the nominal ones."""
    ta = arm.get("ta", {})
    fitted = all("joint_delta_deg" in ta.get(side, {}) for side in ("left", "right"))
    return HELD_OFFSETS["ta_fixed" if fitted else "nominal"]


def mount_pose(layout, side):
    """Follower base pose on the station, as the simulator builds it."""
    centre = layout.mount_edge_margin_m + layout.mount_width_m / 2
    lateral = centre if side == "right" else layout.working_width_m - centre
    return sapien.Pose([layout.root_forward_m, lateral, layout.root_height_m])


def adapter():
    return JointTargets(**compose_run("training").targets)


class SimWorld:
    """Privileged simulator state: cube poses, grasp contacts and cube spin."""

    privileged = True

    def __init__(self, env):
        self.env = env
        self.zones = env.station.layout.zones
        self.destinations = getattr(env, "destinations", {})
        self.hold_angular = env.config.get("hold_angular_rad_s")
        self.limits = {side: env.drives[side].limits[:5] for side in env.arms}
        self.offsets = {side: env.drives[side].offset_deg for side in env.arms}
        self.held_offset = held_offset_for(env.station.arm)

    def observe(self, observation):
        pass

    def root(self, side):
        return getattr(self.env.world, side).root_pose

    def state(self, side):
        return np.asarray(self.env.drives[side].read(), dtype=float)

    def cubes(self):
        return list(self.env.cubes)

    def cube(self, role, refresh=False, top_height=None):
        """Centre (x, y, z) and the four face yaws."""
        pose = self.env.cubes[role].pose
        return pose.p.copy(), face_yaws(pose)

    def held_cube(self, role):
        return self.env.cubes[role].pose.p.copy()

    def expect(self, role, centre, yaws):
        pass

    def holding(self, side, role):
        metrics, _ = self.env.measure()
        if "objects" in metrics:  # Sort reports grasps per cube and arm
            return side in metrics["objects"][role]["held_by"]
        return bool(metrics["grasped"])

    def spin(self):
        metrics, _ = self.env.measure()
        return metrics.get("angular_rad_s")


class CameraWorld:
    """Deployable knowledge: front-camera detections, joint state and station calibration."""

    privileged = False

    def __init__(self, config, roles=("red", "green")):
        self.station = station_from(config.setup)
        self.camera = FrontCamera(self.station)
        self.zones = self.station.layout.zones
        self.destinations = dict(config.get("destinations", {}))
        self.hold_angular = None
        targets = adapter()
        self.limits = {side: np.column_stack([targets.lower[:5], targets.upper[:5]]).astype(float)
                       for side in ("left", "right")}
        # Fitted follower-to-URDF joint offsets (zero unless a profile such as setup=ta_fixed sets them).
        # The adapter range is the URDF range; in follower degrees the stops move by the offset.
        self.offsets = {side: joint_offsets_deg(self.station.arm, side) for side in ("left", "right")}
        self.limits = {side: self.limits[side] - self.offsets[side][:, None] for side in self.limits}
        ta = self.station.arm.get("ta", {})
        # Jaw reading when closed on air: 0 % nominally, the calibrated floor on the TA profile.
        self.jaw_floor = {side: float(ta.get(side, {}).get("lower_pct", 0.0)) for side in ("left", "right")}
        # Where a held cube sits between the jaws, in tool coordinates (see HELD_OFFSETS).
        self.held_offset = held_offset_for(self.station.arm)
        self.roles = list(roles)
        self.observation = None
        self.memory = {}
        self.full_view = {}   # top-face pixel count of the first clear view, per role and height
        self.names = JOINTS[:5]

    def observe(self, observation):
        self.observation = observation
        # Detect every cube once at the start, while the arms are parked out of view.
        for role in self.roles:
            if role not in self.memory:
                found = self._detect(role)
                if found is not None:
                    self.memory[role] = (np.r_[found.xy, CUBE / 2],
                                         [found.yaw + k * np.pi / 2 for k in range(4)])
                    self.full_view[(role, CUBE)] = found.top_pixels

    def _detect(self, role, top_height=CUBE, near=None, tolerance=0.03):
        images = self.observation["images"]
        found = detect(images["front"], self.camera, role, top_height=top_height)
        if found is None or found.top_pixels < 40:
            return None
        if near is not None and np.linalg.norm(found.xy - near[:2]) > tolerance:
            return None   # most likely the gripper hides the cube and we saw something else
        return found

    def root(self, side):
        pose = mount_pose(self.station.layout, side)
        return sapien.Pose(pose.p + root_offset_m(self.station.arm, side), pose.q)

    def state(self, side):
        return np.asarray(self.observation["state"][f"{side}_arm"], dtype=float)

    def cubes(self):
        return [role for role in self.roles if role in self.memory]

    def cube(self, role, refresh=False, top_height=CUBE):
        """Centre (x, y, z) and four face yaws, from the latest unoccluded detection.

        ``top_height`` is the expected height of the cube's top face (3 cm on the table,
        6 cm when stacked)."""
        if refresh or role not in self.memory:
            previous = self.memory.get(role)
            found = self._detect(role, top_height=top_height,
                                 near=None if previous is None else previous[0])
            # A partly hidden top face (the arm above it) biases the fit by several mm.
            # Keep the earlier estimate unless this view shows nearly the whole face again.
            full = self.full_view.setdefault((role, top_height), found.top_pixels if found else 0)
            if found is not None and previous is not None and found.top_pixels < FULL_VIEW * full:
                found = None
            if found is not None:
                centre = np.r_[found.xy, top_height - CUBE / 2]
                self.memory[role] = (centre, [found.yaw + k * np.pi / 2 for k in range(4)])
        if role not in self.memory:
            raise LookupError(f"cannot see the {role} cube")
        centre, yaws = self.memory[role]
        return centre.copy(), list(yaws)

    def expect(self, role, centre, yaws):
        """Record where a skill has just set a cube down, until the camera confirms it."""
        self.memory[role] = (np.asarray(centre, dtype=float), list(yaws))

    def held_cube(self, role):
        """None: the gripper hides a held cube, so the skills estimate it from kinematics."""
        return None

    def holding(self, side, role):
        # Closed on air the jaws read their floor (0 %, or the TA calibration). On a 3 cm cube about 13 % more.
        return float(self.state(side)[5]) > self.jaw_floor[side] + HELD_PCT

    def spin(self):
        return None
