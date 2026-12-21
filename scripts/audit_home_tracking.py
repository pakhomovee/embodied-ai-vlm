"""Reapply only *logged targets* to a CPU physics scene. No policy, robot or camera I/O."""

import json
from contextlib import chdir
from itertools import product

import numpy as np
import sapien

from scripts.audit_sim_vs_real import OUT, ROOT, rounded
from scripts.mt01_grasp_alignment import initial_center
from scripts.mt01_grasp_study import read_session
from so101.actuator.joints import JointDrive
from so101.config import compose_run


def replay(s, xy=None, start=0, stop=None, yaw=0):
    """Match home control parameters. Initial velocity and table height assumed zero."""
    cfg = compose_run("lift_env").setup
    st = cfg.arm
    hz = cfg.scene.physics_hz
    with chdir(ROOT):
        scene = sapien.Scene([sapien.physx.PhysxCpuSystem()])
        scene.set_timestep(1 / hz)
        loader = scene.create_urdf_loader()
        loader.fix_root_link = True
        b = loader.load_file_as_articulation_builder(str(ROOT / st.urdf))
        for link in b.link_builders:
            link.visual_records.clear()
        arm = b.build()
        arm.set_root_pose(
            sapien.Pose([cfg.layout.root_forward_m, 0, cfg.layout.root_height_m])
        )
        for joint in arm.get_active_joints():
            drive = st.gripper_drive if joint.name == st.gripper_joint else st
            joint.set_drive_properties(
                drive.stiffness, drive.damping, force_limit=drive.force_limit
            )
        jaw = scene.create_physical_material(**st.jaw_material)
        for link in arm.links:
            if link.name in ("gripper_link", "moving_jaw_so101_v1_link"):
                for shape in link.get_collision_shapes():
                    shape.physical_material = jaw
        drive = JointDrive(arm, st)
        real = s.angles + s.offset
        goal = s.targets + s.offset
        q = real[start]
        pos = arm.qpos.copy()
        pos[drive.indices] = np.deg2rad(q)
        pos[drive.indices[-1]] = (
            drive.gripper_min + (drive.gripper_max - drive.gripper_min) * q[-1] / 100
        )
        arm.set_qpos(pos)
        drive.apply(q)
        b = scene.create_actor_builder()
        b.add_box_collision(sapien.Pose([0.3, 0, -0.01]), [0.3, 0.4, 0.01])
        b.build_static(name="Table")
        if xy is not None:
            b = scene.create_actor_builder()
            c = cfg.objects
            material = scene.create_physical_material(
                c.primitive_static_friction,
                c.primitive_dynamic_friction,
                c.primitive_restitution,
            )
            h = np.deg2rad(yaw) / 2
            b.initial_pose = sapien.Pose(
                [*(np.array(xy) * 0.001), 0], [np.cos(h), 0, 0, np.sin(h)]
            )
            b.add_box_collision(
                sapien.Pose([0, 0, 0.0145]),
                [0.0145] * 3,
                material=material,
                density=1000,
            )
            cube = b.build(name="Red cube")
            body = cube.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        timer = np.rint((s.times - s.times[start, 0]) * hz).astype(int)
        tick, clipped = 0, 0
        reads = []
        pickup = {}
        for i in range(start, len(real) if stop is None else stop):
            for j in [0, 1]:
                while tick < timer[i, j]:
                    scene.step()
                    tick += 1
                if j == 0:
                    reads.append(drive.read())
                    if xy is not None and len(real) == 970 and 325 <= i <= 341:
                        mat = cube.pose.to_transformation_matrix()
                        lowest = 1000 * mat[2, 3] + 14.5 * (
                            mat[2, 2] - np.abs(mat[2, :3]).sum()
                        )
                        touches = {}
                        for contact in scene.get_contacts():
                            first, second = contact.bodies
                            if body not in (first, second):
                                continue
                            other, sgn = (second, 1) if first == body else (first, -1)
                            for pt in contact.points:
                                if abs(pt.normal @ pt.impulse) > 1e-8:
                                    touches.setdefault(other.entity.name, []).append(
                                        pt.normal * sgn
                                    )
                        opposed = any(
                            a @ b < 0
                            for a in touches.get("gripper_link", [])
                            for b in touches.get("moving_jaw_so101_v1_link", [])
                        )
                        pickup[str(i + 1)] = {
                            "lowest_mm": rounded(lowest),
                            "opposed": opposed,
                            "jaw": rounded(reads[-1][-1]),
                        }
                else:
                    issued = drive.apply(goal[i])
                    clipped += int(np.max(abs(issued - goal[i])) > 0.0001)
        reads = np.array(reads)
        diff = reads - real[start : start + len(reads)]
        assert np.isfinite(diff).all()
        ans = {
            "start": start + 1,
            "n": len(reads),
            "cube_mm": xy,
            "yaw": yaw,
            "pickup": pickup,
            "clipped": clipped,
            "rms": rounded(np.sqrt(np.mean(diff**2, axis=0))),
            "p95_abs": rounded(np.percentile(abs(diff), 95, axis=0)),
        }
        if start <= 317 and len(real) == 970:
            for a, b in [(301, 317), (318, 325), (326, 341), (342, 351)]:
                idx = slice(a - 1 - start, b - start)
                ans[str(a)] = {
                    "end": b,
                    "rms": rounded(np.sqrt(np.mean(diff[idx] ** 2, axis=0))),
                    "jaw_at_end": rounded([real[b - 1, -1], reads[b - 1 - start, -1]]),
                }
        return ans


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    results = []
    for name, i in [("bmu_ypdi", 1), ("yr9rwbsg", 1), ("yr9rwbsg", 2)]:
        s = read_session(OUT.parent / f"home-ta-{name}.jsonl", i)
        center = initial_center(s)
        xy = center.round(1).tolist() if center is not None else None
        row = {"name": name, "run": i, "empty": replay(s)}
        if xy is not None:
            row["initial_cube"] = replay(s, xy)
        if len(s.angles) == 970:
            # A local restart controls accumulated error. Actual cube pose is unknown.
            row["short_empty"] = replay(s, None, 300, 351)
            row["short_cube"] = replay(s, xy, 300, 351)
            row["sweep"] = []
            for dx, dy, yaw in product([-5, 0, 5], [-5, 0, 5], [0, 22.5, 45]):
                check = replay(s, [xy[0] + dx, xy[1] + dy], 300, 351, yaw)
                row["sweep"].append(
                    dict(dx=dx, dy=dy, yaw=yaw, **check["pickup"]["341"])
                )
        print(json.dumps(row), flush=True)
        results.append(row)
    (OUT / "tracking.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
