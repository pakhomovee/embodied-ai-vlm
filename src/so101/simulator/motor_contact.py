"""Mechanical pad compliance and small edge bevels for the physical TA station."""

from itertools import product

import numpy as np
import sapien

from .fingers import FLEX_JOINT


class BeveledBox(sapien.physx.PhysxCollisionShapeConvexMesh):
    """A convex block with the same six face planes and nominal box bounds."""

    def __init__(self, box, edge_mm):
        self._half = box.half_size.copy()
        half = float(self._half[0]) * 1000
        if not 0 < edge_mm < half or not np.allclose(self._half, 0.015):
            raise ValueError("Expected a small bevel on a 30 mm cube")
        # Cook at millimeter scale to keep the corner facets distinct. Each
        # vertex is inset on two axes and on a face plane on the third.
        half = 15.0
        face = np.array([half, half - edge_mm, half - edge_mm])
        vertices = np.array(
            [np.roll(face, axis) * sign for axis in range(3)
             for sign in product((-1, 1), repeat=3)],
            dtype=np.float32,
        )
        super().__init__(vertices, [0.001] * 3, box.physical_material)
        self.local_pose = box.local_pose
        self.set_collision_groups(box.get_collision_groups())
        self.contact_offset = box.contact_offset

    @property
    def half_size(self):
        # The task's bounds and support checks still use the full 30 mm box.
        return self._half.copy()


def bevel_cube(scene, body, box, edge_mm):
    """Swap only the collision component during construction, before settling."""
    shape = BeveledBox(box, edge_mm)
    beveled = sapien.physx.PhysxRigidDynamicComponent()
    beveled.attach(shape)
    # Retain the full-box inertia approximation about the original local center.
    beveled.mass = body.mass
    beveled.inertia = body.inertia
    beveled.cmass_local_pose = body.cmass_local_pose
    entity = body.entity
    scene.remove_entity(entity)
    entity.remove_component(body)
    entity.add_component(beveled)
    scene.add_entity(entity)
    return beveled, shape


def configure_pad(drive, jaw, common):
    pad = next(j for j in drive.arm.get_active_joints() if j.name == FLEX_JOINT)
    pad.set_drive_properties(
        jaw["pad_stiffness_n_m"], jaw["pad_damping_ns_m"], force_limit=common["pad_force_limit_n"]
    )
    pad.set_drive_target(jaw["pad_unloaded_m"])
    drive.joints[5].set_armature([common["inertia"]])


class JawLimit:
    """Bounded estimate of grip overload from the motor's own PD demand.

    The shaft and sliding pad have separate physical coordinates. Read the
    encoder increment over a control period for the damping term. A blocked
    motor can sustain pressure even when its two links almost cancel in motion.
    This is an empirical model. The archive has no motor current measurements.
    """

    def __init__(self, drive, settings):
        self.joint = drive.joints[5]
        self.kp = self.joint.stiffness
        self.kd = self.joint.damping
        self.maximum = self.joint.force_limit
        self.limit = self.maximum
        self.stress = 0.0
        self.radians_per_pp = (drive.gripper_max - drive.gripper_min) * 0.01
        self.last = float(drive.read()[5])
        self.gain = -np.expm1(-1.0 / (30.0 * settings["time_s"]))
        self.settings = settings

    def update(self, target, measured):
        p = self.settings
        speed = (measured - self.last) * 30 * self.radians_per_pp
        self.last = measured
        torque = (target - measured) * self.radians_per_pp * self.kp - self.kd * speed
        fraction = abs(torque) / self.maximum
        threshold = p["threshold"]
        demand = np.clip((fraction - threshold) / (1 - threshold), 0, 1)
        self.stress += self.gain * (demand - self.stress) - (1 - demand) * p["recovery"] * self.stress
        # Unit demand over one time constant gives 1 - exp(-1).
        reduction = np.clip(0.5 + (self.stress - 0.63212056) / p["transition"], 0, 1)
        limit = self.maximum * (1 - reduction * (1 - p["retained"]))
        if limit != self.limit:
            self.joint.set_drive_properties(self.kp, self.kd, force_limit=limit)
            self.limit = limit
