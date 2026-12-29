"""Shared sampling, collision geometry and contact measurements for course cubes."""
from dataclasses import dataclass, replace
from itertools import product

import cv2
import numpy as np
import sapien

from .environment import TabletopEnv
from .objects import block_catalog, build_block


def sample_pose(rng, zone, half):
    # Choose the local down face, then rotate freely about world vertical.
    root_half = 0.5**0.5
    faces = {"-z": [1, 0, 0, 0], "+z": [0, 1, 0, 0],
             "+x": [root_half, 0, root_half, 0], "-x": [root_half, 0, -root_half, 0],
             "+y": [root_half, -root_half, 0, 0], "-y": [root_half, root_half, 0, 0]}
    face = str(rng.choice(list(faces)))
    yaw = rng.uniform(-np.pi, np.pi)
    turn = sapien.Pose(q=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    rotation = turn * sapien.Pose(q=faces[face])
    matrix = rotation.to_transformation_matrix()[:3, :3]
    extent = np.abs(matrix) @ half
    lower, upper = np.asarray(zone)
    xy = rng.uniform(lower + extent[:2], upper - extent[:2])
    center = np.r_[xy, extent[2]]
    return sapien.Pose(center - matrix[:, 2] * half[2], rotation.q), face, yaw


def sample_specimen(visual, catalogue, specimens, role, profile):
    key = str(visual.choice(specimens))
    block = catalogue[key]
    channel = {"red": 0, "green": 1}[role]
    if (block.shape != "box" or block.size_cm != (3, 3, 3) or
            block.color[channel] <= max(c for i, c in enumerate(block.color) if i != channel)):
        raise ValueError(f"{role} requires a matching 3 cm cube")
    if profile == "augmented":
        mark = visual.choice([b for b in catalogue.values() if b.shape == "box" and b.face_mask])
        color = np.clip(np.array(block.color) * visual.uniform(0.8, 1.15, 3), 0, 1)
        finish = visual.choice([None, "fine_grain", "end_grain"])
        block = replace(block, face_texture=None, symbols=mark.symbols, face_mask=mark.face_mask, color=tuple(color),
                        wood_finish=finish, tint_grain=bool(finish),
                        visual_mesh="assets/blocks/wood/box.obj" if finish else block.visual_mesh)
    elif profile != "course":
        raise ValueError("Unknown cube reset profile")
    return key, block


def pose_list(pose):
    return [*pose.p.tolist(), *pose.q.tolist()]


def collision_pose(pose, half):
    return pose * sapien.Pose([0, 0, half[2]])


def footprint(pose, half):
    matrix = pose.to_transformation_matrix()
    corners = np.array(list(product((-1, 1), repeat=3))) * half
    xy = corners @ matrix[:2, :3].T + matrix[:2, 3]
    return cv2.convexHull(xy.astype(np.float32))


def separated(first, second, clearance):
    if cv2.intersectConvexConvex(first, second)[0] > 0:
        return False
    return all(cv2.pointPolygonTest(polygon, tuple(map(float, vertex)), True) <= -clearance
               for points, polygon in ((first, second), (second, first)) for vertex in points[:, 0])


def placements(rng, roles, zone, half, clearance):
    """Yield contained candidates; reject the whole pair to keep both roles symmetric."""
    attempts = 16 if len(roles) == 1 else 64
    for attempt in range(1, attempts + 1):
        samples = {role: sample_pose(rng, zone, half) for role in roles}
        if len(roles) == 2:
            polygons = [footprint(collision_pose(p, half), half) for p, _, _ in samples.values()]
            if not separated(*polygons, clearance):
                continue
        yield attempt, samples


@dataclass
class Cube:
    body: sapien.physx.PhysxRigidDynamicComponent
    shape: sapien.physx.PhysxCollisionShapeBox | sapien.physx.PhysxCollisionShapeConvexMesh

    @property
    def pose(self):
        return self.body.entity.pose * self.shape.local_pose

    def bounds(self):
        pose = self.pose
        extent = abs(pose.to_transformation_matrix()[:3, :3]) @ self.shape.half_size
        return pose.p - extent, pose.p + extent


class CubeEnv(TabletopEnv):
    roles = ("red",)
    start_zone = "right"

    def __init__(self, config, arms, prompt):
        if "lift_object" in config and self.task != "lift":
            raise ValueError("The lift_object override is only supported for Lift")
        super().__init__(config, arms, prompt)

    def close(self):
        self.cubes = {}
        self.jaws_by_arm = {}
        self.jaws = {}
        self.table_body = None
        super().close()

    def _prepare_contacts(self):
        self.jaws_by_arm = {
            side: {link: link.name for link in getattr(self.world, side).links
                   if link.name in ("gripper_link", "moving_jaw_so101_v1_link")}
            for side in self.arms
        }
        self.jaws = self.jaws_by_arm["right"]
        self.table_body = self.world.table.find_component_by_type(sapien.physx.PhysxRigidStaticComponent)

    def spawn(self, seed):
        pose_seed, visual_seed = np.random.SeedSequence(seed).spawn(2)
        rng = np.random.default_rng(pose_seed)
        visual = np.random.default_rng(visual_seed)
        catalogue = block_catalog(self.station.objects)
        specimens = self.config.setup.get("walkthrough_specimens", {})
        if self.station.cameras.visual_profile is not None:
            # The demonstration set uses B/1 and C/2, unlike the walkthrough props.
            specimens = {"red": "red_cube", "green": "green_cube"}
        blocks = {}
        for role in self.roles:
            choices = [specimens[role]] if role in specimens else self.config[f"{role}_specimens"]
            blocks[role] = sample_specimen(visual, catalogue, choices, role, self.config.reset_profile)
        self._prepare_contacts()
        zone = self.station.layout.zones[self.start_zone]
        scene = self.world.scene
        self.half = np.full(3, .015)
        clearance = self.config.get("clearance_m", 0)
        # Rejected Stack proposals can nudge a follower. Restore the settled station before retry.
        station_state = scene.physx_system.pack() if len(self.roles) > 1 else None
        for attempt, samples in placements(rng, self.roles, zone, self.half, clearance):
            manifest = {}
            for role, (pose, face, yaw) in samples.items():
                key, block = blocks[role]
                rotation = self.config.get("replay_face_wxyz", {}).get(role)
                entity = build_block(scene, block, settings=self.station.objects, pose=pose,
                                     visual_rotation=rotation)
                body = entity.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
                shape, = body.get_collision_shapes()
                if getattr(self, "_physical_station", None) is not None:
                    from .motor_contact import bevel_cube
                    body, shape = bevel_cube(scene, body, shape, self._cube_edge_mm)
                self.cubes[role] = Cube(body, shape)
                manifest[role] = dict(specimen=key, symbols=list(block.symbols), color=list(block.color),
                                      finish=block.wood_finish, down_face=face, yaw_rad=yaw,
                                      attempt=attempt, pose=pose_list(pose))
            if self._settle_start(zone, clearance):
                for role, cube in self.cubes.items():
                    manifest[role]["settled_pose"] = pose_list(cube.body.entity.pose)
                return manifest["red"] if len(self.roles) == 1 else {"objects": manifest}
            for cube in self.cubes.values():
                scene.remove_entity(cube.body.entity)
            self.cubes.clear()
            if station_state is not None:
                scene.physx_system.unpack(station_state)
        raise RuntimeError(f"No separated, table-supported placement inside {self.start_zone} zone for seed {seed}")

    def _settle_start(self, zone, clearance):
        scene = self.world.scene
        for tick in range(self.config.cube_settle_steps):
            scene.step()
            if tick == 0 and len(self.roles) > 1:
                if any(other != self.table_body and any(p.separation <= 0 for p in points)
                       for cube in self.cubes.values() for other, points, _ in self.contacts(cube)):
                    return False
        for cube in self.cubes.values():
            low, high = cube.bounds()
            touching = {other for other, points, _ in self.contacts(cube)
                        if any(p.separation <= 1e-5 for p in points)}
            if (np.any(low[:2] < np.asarray(zone[0]) - 1e-6) or
                    np.any(high[:2] > np.asarray(zone[1]) + 1e-6) or touching != {self.table_body} or
                    np.linalg.norm(cube.body.linear_velocity) > .01 or np.linalg.norm(cube.body.angular_velocity) > .2):
                return False
        if len(self.roles) == 2:
            polygons = [footprint(c.pose, c.shape.half_size) for c in self.cubes.values()]
            return separated(*polygons, clearance)
        return True

    def contacts(self, cube):
        for contact in self.world.scene.get_contacts():
            first, second = contact.bodies
            if first == cube.body:
                yield second, contact.points, 1
            elif second == cube.body:
                yield first, contact.points, -1

    def supports(self, contacts, support, top=None):
        # PhysX reports the contact normal toward body 0. Orient it toward the load.
        if top is not None:
            transform = top.pose.to_transformation_matrix()
            axis = int(np.argmax(abs(transform[2, :3])))
            up_face = transform[:3, axis] * np.sign(transform[2, axis])
        for other, points, sign in contacts:
            if other != support:
                continue
            for point in points:
                normal = sign * point.normal
                if point.separation > 1e-5 or normal[2] < .9:
                    continue
                if top is None:
                    return True
                # Check that contact actually lies on green's upward-facing face.
                height = np.dot(point.position - transform[:3, 3], up_face)
                if (normal @ up_face > .9 and
                        abs(height - top.shape.half_size[axis]) <= .001):
                    return True
        return False

    def loaded(self, point):
        return abs(np.dot(point.normal, point.impulse)) > self.config.min_normal_impulse

    def released(self, contacts):
        # A predictive contact can transmit force before geometric penetration.
        return not any(other in self.arm_links and
                       any(p.separation <= 1e-5 or self.loaded(p) for p in points)
                       for other, points, _ in contacts)

    def grasp(self, contacts, side="right"):
        jaws = self.jaws_by_arm[side]
        normals = {}
        for other, points, sign in contacts:
            if other in jaws:
                for point in points:
                    if self.loaded(point):
                        normals.setdefault(jaws[other], []).append(sign * point.normal)
        fixed = normals.get("gripper_link", [])
        moving = normals.get("moving_jaw_so101_v1_link", [])
        return sorted(normals), any(np.dot(a, b) < 0 for a in fixed for b in moving)
