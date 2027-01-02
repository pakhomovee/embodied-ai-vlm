"""Construct and verify a private PILOT scene. Never edits the calibrated files."""

from copy import deepcopy
from functools import lru_cache

import numpy as np
import sapien
from so101.simulator import home_copy
from so101.simulator.home_copy import PILOT, HomeCopy
from so101.simulator.home_copy_task import solid_contacts

from vision import CameraHome

home_copy.default_station = lru_cache(1)(home_copy.default_station)


def create(p, mode="deferred"):
    d = p.dynamics
    cfg = deepcopy(PILOT)
    cfg.update(d.material)
    cfg["cube_density"] = d.density
    cfg["marks_uv"] = (np.array(cfg["marks_uv"]) + p.appearance.registration).tolist()
    for name, factors in [("stiffness", d.k), ("damping", d.damping)]:
        cfg["servo"][name] = (np.array(cfg["servo"][name]) * factors).tolist()
    cfg["servo"]["delay_ticks"] = (np.array(cfg["servo"]["delay_ticks"]) + d.servo_ticks).tolist()
    b, yaws = p.blocks()
    q = np.array(p.layout.start)
    q[:5] = q[:5] * d.gain + d.offset
    visual = mode != "deferred"
    timed = mode == "native"
    args = (p, b) if visual else (b,)
    with solid_contacts():
        sim = (CameraHome if visual else HomeCopy)(
            *args,
            start=q,
            config=cfg,
            yaw_deg=yaws,
            visuals=visual,
            timed_phone=timed,
            timed_wrist=timed,
        )
    root = sim.arm.root_pose
    sim.arm.set_root_pose(sapien.Pose(root.p + np.array(d.base_delta) * 0.001, root.q))
    if timed:
        sim._phone_stream.reset(0, sim.render)
        sim._wrist_stream.reset(0, sim.render)
    return sim


def readback(sim, p):
    d = p.dynamics
    np.testing.assert_allclose(sim.servo.k, np.array(PILOT["servo"]["stiffness"]) * d.k)
    np.testing.assert_allclose(
        sim.servo.p["delay_ticks"], np.array(PILOT["servo"]["delay_ticks"]) + d.servo_ticks
    )

    def check(o, desired):
        for s in o.get_collision_shapes():
            m = s.physical_material
            v = [m.static_friction, m.dynamic_friction, m.restitution]
            np.testing.assert_allclose(v, desired, atol=1e-6)

    masses = []
    for c in sim.cubes:
        body = c.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        check(body, d.material["wood_contact"])
        masses.append(body.mass * 1000)
    np.testing.assert_allclose(masses, d.mass_g, rtol=0.02)
    for l in sim.arm.links:
        if l.name in ("gripper_link", "moving_jaw_so101_v1_link"):
            check(l, d.material["jaw_contact"])
    check(
        next(c for c in sim.scene.physx_system.rigid_static_components if c.entity.name == "laminate"),
        d.material["table_contact"],
    )
    for i, j in enumerate(sim.joints):
        np.testing.assert_allclose(
            [j.stiffness, j.damping], [sim.servo.k[i], sim.servo.p["damping"][i]], rtol=1e-6
        )
    return masses
