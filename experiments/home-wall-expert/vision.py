"""Randomized PILOT optics. Geometry never changes to simulate appearance.

The expert never reads images. For those episodes the same two timed streams can
defer pixel shading by retaining the complete visual poses at exposure. A separate
display-only scene is constructed on first read. Its poses cannot affect physics.
"""

from collections import deque

import cv2 as cv
import numpy as np
import sapien
from so101.simulator.home_copy import (
    HomeCopy,
    intrinsics,
    optical_pose,
    phone_pose,
    surfaces,
)

from params import rng

cv.setNumThreads(1)


def surface(e, tint, rough, spec):
    n = 0
    for comp in e.components:
        if not isinstance(comp, sapien.render.RenderBodyComponent):
            continue
        for sh in comp.render_shapes:
            for p in getattr(sh, "parts", [sh]):
                m = p.material
                if m is None:
                    continue
                m.base_color = [*tint, 1.0]
                m.roughness = rough
                m.specular = spec
                n += 1
    return n


def pigment(entity, b):
    old = entity.find_component_by_type(sapien.render.RenderBodyComponent)
    name = entity.name.split("_")[0]
    mesh = surfaces.block_mesh(name, 0.0145)
    material = mesh.material
    a = cv.imread(str(surfaces.ASSETS / (name + ".png")))[:, :, ::-1]
    a = cv.resize(a, (192, 192), interpolation=cv.INTER_AREA).astype(np.float32)
    y, x = np.mgrid[-1:1:192j, -1:1:192j]
    if b.grain == "fine":
        a *= (
            1
            + 0.05
            * np.sin((x * np.sin(b.angle) + y * np.cos(b.angle)) * 65 + 3 * np.sin(y * 5))[:, :, None]
        )
    elif b.grain == "end":
        a *= 1 + 0.07 * np.cos(np.hypot(x - 0.35, y + 0.12) * 44)[:, :, None]
    else:
        a[:] = a.mean(axis=(0, 1))
    for px, py, r in b.marks:
        cv.circle(a, (px, py), r, tuple((a.mean(axis=(0, 1)) * 0.55).tolist()), -1)
    img = np.empty((192, 192, 4), np.uint8)
    img[:, :, :3] = a.clip(0, 255)
    img[:, :, 3] = 255
    material.base_color_texture = sapien.render.RenderTexture2D(
        img, "R8G8B8A8Unorm", address_mode="mirror", srgb=True
    )
    material.base_color = [*b.pigment, 1.0]
    rotation = np.eye(4)
    for axis, turn in zip(np.eye(3), b.turns):
        rotation[:3, :3] = rotation[:3, :3] @ cv.Rodrigues(axis * float(turn) * np.pi / 2)[0]
    mesh.local_pose = sapien.Pose(rotation)
    body = sapien.render.RenderBodyComponent()
    body.attach(mesh)
    entity.remove_component(old)
    entity.add_component(body)


def direction(v, o):
    v = np.array(v) / np.linalg.norm(v)
    a = np.cross(v, o.axis)
    a /= np.linalg.norm(a)
    return cv.Rodrigues(a * np.radians(o.tilt))[0] @ v


class CameraHome(HomeCopy):
    def __init__(self, params, *args, **kwargs):
        self.params = params
        super().__init__(*args, **kwargs)

    def _cameras(self, data):
        super()._cameras(data)
        cfg = self.cfg
        o = self.params.appearance
        for name, b in [("phone", phone_pose(data, cfg["phone_K"])), ("wrist", self.wrist_mount)]:
            lens = getattr(o, name)
            delta = np.eye(4)
            delta[:3, :3] = cv.Rodrigues(np.radians(lens.rot))[0]
            delta[:3, 3] = lens.xyz
            p = b @ delta
            k = np.array(cfg[name + "_K"], float)
            k[0, 0] *= lens.zoom
            k[1, 1] *= lens.zoom
            cfg[name + "_K"] = k.tolist()
            cam = self.views[name]
            if name == "phone":
                cam.entity.pose = optical_pose(p)
            else:
                self.wrist_mount = p
                cam.local_pose = optical_pose(p)
                pixels = np.indices((480, 640), np.float32)[::-1].transpose(1, 2, 0).copy()
                self.warp = cv.undistortPoints(
                    pixels.reshape(-1, 1, 2), k, np.array(cfg["wrist_D"]), P=k
                ).reshape(480, 640, 2)
            intrinsics(cam, k, 0.01 if name == "phone" else 0.018)
            actual = cam.entity.pose if name == "phone" else cam.local_pose
            assert np.allclose([cam.fx, cam.fy], [k[0, 0], k[1, 1]])
            assert np.allclose(
                actual.to_transformation_matrix(),
                optical_pose(p).to_transformation_matrix(),
                atol=1.0e-5,
            )
        tint = np.array(
            [
                np.interp(o.kelvin, (2800, 6500, 8000), v)
                for v in [(1.0, 1.0, 0.87), (0.68, 1.0, 0.91), (0.42, 1.0, 1.0)]
            ]
        )
        self.scene.set_ambient_light(tint * np.array(cfg["ambient"]) * o.ambient)
        self.key.color = tint * np.array(cfg["key"]) * o.key
        self.key.shadow_half_size = o.shadow
        cfg["direction"] = direction(cfg["direction"], o).tolist()
        cfg["wrist_light"]["direction"] = direction(cfg["wrist_light"]["direction"], o).tolist()
        self.key.entity_pose = sapien.Pose(
            self.key.entity_pose.p, sapien.math.shortest_rotation([1, 0, 0], np.array(cfg["direction"]))
        )
        lights = [
            c
            for ent in self.scene.entities
            for c in ent.components
            if isinstance(c, sapien.render.RenderDirectionalLightComponent)
        ]
        fill = next(x for x in lights if x != self.key and x != self._unshadowed)
        fill.color = tint * o.fill
        table = next(e for e in self.scene.entities if e.name == "laminate")
        self.table_parts = surface(table, np.array(o.channels) * o.table, o.table_rough, o.table_spec)
        self.robot_parts = sum(
            surface(l.entity, o.robot, o.robot_rough, o.robot_spec) for l in self.arm.links
        )
        assert self.table_parts and self.robot_parts
        for e, desc in zip(self.cubes, o.blocks, strict=True):
            pigment(e, desc)
        # A flat registration cross at +36 mm toward the back of the table.
        # Same cross for every target, with no information about the wall.
        x, y = self.params.layout.copy
        mat = sapien.render.RenderMaterial(base_color=[0.93, 0.93, 0.93, 1.0], roughness=0.9)
        comp = sapien.render.RenderBodyComponent()
        for dz, half in enumerate(([0.002, 0.011, 0.00002], [0.011, 0.002, 0.00002])):
            mark = sapien.render.RenderShapeBox(half, mat)
            mark.local_pose = sapien.Pose([(x + 36) * 0.001, y * 0.001, 0.00010 + 0.00005 * dz])
            comp.attach(mark)
        table.add_component(comp)


def corrupt(rgb, o, name, noise_seed, tick):
    """Image effects drawn once. Each exposed frame has independent pixel noise."""
    d = getattr(o, name)
    a = cv.convertScaleAbs(rgb, alpha=o.brightness)
    if name == "phone":
        a = cv.resize(a, (640, 480), interpolation=cv.INTER_LINEAR)
    a = cv.resize(a, (192, 144), interpolation=cv.INTER_AREA)
    a = cv.GaussianBlur(a, (0, 0), d.blur)
    gain = np.float32(d.balance) * d.exposure
    f = a.astype(np.float32)
    f *= gain / (1 + np.maximum(gain - 1, 0) * (f / 255))
    f += (
        rng(noise_seed, 80 + (name == "wrist"), tick).standard_normal(a.shape, dtype=np.float32)
        * d.sigma
    )
    a = np.clip(np.rint(f), 0, 255).astype(np.uint8)
    ok, buf = cv.imencode(".jpg", a[:, :, ::-1], [cv.IMWRITE_JPEG_QUALITY, d.jpeg])
    assert ok
    return cv.imdecode(buf, cv.IMREAD_COLOR)[:, :, ::-1].copy()


class Views:
    def __init__(self, sim, params, seed, shadow_factory):
        self.p = params
        self.seed = seed
        self.factory = shadow_factory
        self.shadow = None
        self.eager = sim._phone_stream is not None
        self.latest = None
        self.poses = deque(maxlen=4)
        self.delay = tuple(round(240 * sim.cfg[n + "_lag_s"]) for n in ("phone", "wrist"))
        assert self.delay == (13, 13)
        self.capture(sim)

    def capture(self, sim):
        if not self.eager and sim.tick % 8 == 0:
            self.poses.append((sim.tick, sim.arm.get_qpos().copy(), [e.pose for e in sim.cubes]))

    def read(self, sim):
        tick = sim.tick
        expected = (tick - 13) // 8 * 8
        if expected < 0:
            raise RuntimeError("camera warming up")
        if self.latest is not None and self.latest[0] == expected:
            return self.latest[1].copy(), expected
        if self.eager:
            obs = sim.observe(hide_model=False)
            assert all(round(obs[n + "_t"] * 240) == expected for n in ("phone", "wrist"))
        else:
            if self.shadow is None:
                self.shadow = self.factory()
            _, q, poses = next(r for r in self.poses if r[0] == expected)
            # Only a display replica uses this transform upload.
            self.shadow.arm.set_qpos(q)
            for c, pose in zip(self.shadow.cubes, poses, strict=True):
                c.pose = pose
            obs = self.shadow.observe(hide_model=False)
        self.raw = tuple(obs[name] for name in ("phone", "wrist"))
        a = np.stack(
            [corrupt(obs[n], self.p.appearance, n, self.seed, expected) for n in ("phone", "wrist")]
        )
        self.latest = (expected, a)
        return a.copy(), expected
