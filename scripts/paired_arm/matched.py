"""K2. Apply identical joint-space drives to the two followers with cubes removed."""

import itertools

import numpy as np

from .common import OUT, PROFILE, environment, replay


def compare(e, mode):
    env = environment("sort", e, "B2")
    try:
        path, requests = replay.initialize(env, replay.cases(PROFILE)["sort", e])
        scene = env.world.scene
        for c in env.cubes.values():
            scene.remove_entity(c.body.entity)
        if mode != "workspace":
            scene.remove_entity(env.table_body.entity)
        ds = list(env.drives.values())
        tools = [next(l for l in d.arm.links if l.name == "gripper_link") for d in ds]
        for d in ds:
            if mode == "free":
                for l in d.arm.links:
                    l.disable_gravity = True
            if mode != "workspace":
                j = d.joints[-1]
                j.set_drive_properties(j.stiffness, 0.42, j.force_limit)
        result = {}
        for source in [0, 1, 2]:
            q = path.copy()
            jaw = requests.copy()
            if source < 2:
                q[:] = path[:, source : source + 1]
                jaw[:] = requests[:, source : source + 1]
            for i, d in enumerate(ds):
                vals = d.arm.qpos.copy()
                vals[d.indices] = q[0, i]
                d.arm.set_qpos(vals)
                d.arm.set_qvel(np.zeros_like(vals))
            log = []
            for frame, (a, b) in enumerate(itertools.pairwise(q)):
                vel = (b - a) * 30
                vel[:, 5] = 0
                for tick in range(8):
                    target = a + (b - a) * (tick / 8)
                    for i, d in enumerate(ds):
                        u = ds[source] if source < 2 else d
                        target[i, 5] = (
                            u.gripper_min
                            + (u.gripper_max - u.gripper_min)
                            * np.clip(jaw[frame, i], *u.limits[5])
                            / 100
                        )
                        for joint, z, v in zip(
                            d.joints, target[i], vel[i], strict=True
                        ):
                            joint.set_drive_target(z)
                            joint.set_drive_velocity_target(v)
                    scene.step()
                    row = []
                    for d, l in zip(ds, tools, strict=True):
                        T = l.entity.pose.to_transformation_matrix()
                        tip = 1000 * (T[:3, 3] - d.arm.root_pose.p) + T[:3, :3] @ [
                            14,
                            0,
                            -98,
                        ]
                        row.extend([*tip, *d.arm.qpos[d.indices]])
                    contacts = scene.get_contacts()
                    row.extend(
                        [
                            sum(
                                float(p.impulse @ p.impulse) > 1e-8
                                for c in contacts
                                for p in c.points
                            ),
                            min(
                                (pt.separation for c in contacts for pt in c.points),
                                default=0,
                            ),
                        ]
                    )
                    log.append(row)
            result[str(source)] = np.array(log)
        np.savez_compressed(OUT / f"matched-{e}-{mode}.npz", **result)
    finally:
        env.close()


if __name__ == "__main__":
    for e in [51, 1, 56, 6]:
        for m in ["free", "gravity", "workspace"]:
            compare(e, m)
