"""Read-only PhysX instrumentation for the frozen demonstration replay."""

import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from omegaconf import OmegaConf

from scripts import replay_ta_fixed as replay

OUT = replay.ROOT / "runs/phase4"
TICKS = OUT / "ticks"
PROFILE = "station_8490"


def digest(b):
    return hashlib.sha256(b).hexdigest()


def pose(p):
    return (*p.p, *p.q)


def velocity(body):
    p = body.entity.pose
    if hasattr(body, "cmass_local_pose"):
        p = p * body.cmass_local_pose
    return (*p.p, *body.linear_velocity, *body.angular_velocity)


def run(task, ep, profile, variant="base", verify=False, *, factory=None, directory=TICKS, project=False):
    key = f"{task}-{ep}-{profile}-{variant}"
    dest = directory / (key + ".npz")
    if dest.exists() and not verify:
        return
    row = dict(replay.cases(PROFILE)[task, ep])
    env = factory(task, ep, profile) if factory else replay.replay_env(
        task, ep, PROFILE, wrist_fit=profile == "3b", demo_motion=profile == "3a"
    )
    try:
        if variant not in ("base", "repeat", "action") and not variant.startswith(
            "jaw"
        ):
            role, axis, value = variant.split("_")
            col = role + "_" + {"x": "x_m", "y": "y_m", "yaw": "yaw_rad"}[axis]
            row[col] = float(row[col]) + (
                np.deg2rad(float(value)) if axis == "yaw" else float(value) / 1000
            )
        path, requests = replay.initialize(env, row)
        reference = path.copy()
        if project:
            for j,d in enumerate(env.drives.values()):
                limits=np.array([joint.get_limits()[0] for joint in d.joints])
                path[:,j]=np.clip(path[:,j],*limits.T)
                q=d.arm.qpos.copy()
                q[d.indices]=path[0,j]
                d.arm.set_qpos(q)
        assert env.substeps == 8 and env.station.scene.physics_hz == 240
        if variant.startswith("jaw"):
            _, side, value = variant.split("_")
            j = list(env.drives).index(side)
            requests[:, j] = requests[
                np.clip(np.arange(len(path)) - int(value), 0, len(path) - 1), j
            ]
        sides = list(env.drives)
        links = {
            l: s + "/" + l.name for s, d in env.drives.items() for l in d.arm.links
        }
        tools = [
            next(l for l in d.arm.links if l.name == "gripper_link")
            for d in env.drives.values()
        ]
        names = {
            env.table_body: "table",
            **links,
            **{c.body: r for r, c in env.cubes.items()},
        }
        labels = list(names.values())
        ids = {k: i for i, k in enumerate(names)}
        cs = list(env.cubes.values())
        n = 8 * (len(path) - 1) + 1
        detailed = variant in ("base", "repeat", "action")
        arm = np.empty((n, len(sides), 25), np.float32)
        cube = np.empty((n, len(cs), 16 + len(sides)), np.float32)
        pts = []
        first = []

        def record(t, targets, metrics, event):
            if event and not first:
                first.extend([event, t])
            if not detailed and t % 8:
                return
            for j, (drive, tool) in enumerate(
                zip(env.drives.values(), tools, strict=True)
            ):
                arm[t, j] = (
                    *drive.arm.qpos[drive.indices],
                    *drive.arm.qvel[drive.indices],
                    *targets[j],
                    *pose(tool.entity.pose),
                )
            for i, c in enumerate(cs):
                p = c.pose
                body = c.body
                h = abs(p.to_transformation_matrix()[2, :3]) @ c.shape.half_size
                contacts = list(env.contacts(c)) if t else []
                touch = 0
                for other, points, sign in contacts:
                    if other not in ids:
                        ids[other] = len(labels)
                        labels.append(other.entity.name)
                    if points:
                        if other == env.table_body:
                            touch |= 1
                        elif other in links:
                            touch |= 2
                        else:
                            touch |= 4
                    if not detailed:
                        continue
                    vel = (0,) * 9 if other == env.table_body else velocity(other)
                    for pt in points:
                        pts.append(
                            (
                                t,
                                i,
                                ids[other],
                                *pt.position,
                                *(sign * pt.normal),
                                *(sign * pt.impulse),
                                pt.separation,
                                *vel,
                            )
                        )
                cube[t, i] = (
                    *pose(p),
                    *body.linear_velocity,
                    *body.angular_velocity,
                    p.p[2] - h,
                    p.p[2] + h,
                    touch,
                    *[env.grasp(contacts, s)[1] for s in sides],
                )

        record(0, path[0], {}, None)
        if variant == "action":
            # Exploratory receiver-span interpretation. The physical leader map is unavailable.
            raw = replay.archive(task)
            actions = replay.demo_degrees(
                np.stack(raw["action"][raw["episode_index"] == ep]), env.station.arm
            )
            for action in actions[:-1]:
                targets = np.stack(
                    [
                        d.model_angles(d.apply(v))
                        for d, v in zip(
                            env.drives.values(), action.reshape(-1, 6), strict=True
                        )
                    ]
                )
                for _ in range(env.substeps):
                    env.world.scene.step()
                    env.physics_ticks += 1
                    metrics, event = env.measure_tick()
                    record(env.physics_ticks, targets, metrics, event)
        else:
            list(
                replay.replay_frames(
                    env, path, requests, stop_at_terminal=False, observe_tick=record
                )
            )
        assert env.physics_ticks == n - 1
        stride = 1 if detailed else 8
        meta = {
            "task": task,
            "episode": ep,
            "profile": profile,
            "variant": variant,
            "stride": stride,
            "seed": 9000000,
            "sides": sides,
            "roles": list(env.cubes),
            "names": labels,
            "terminal": first or ["clip_end", n - 1],
            "mass": [c.body.mass for c in cs],
            "inertia": [c.body.inertia.tolist() for c in cs],
            "config": digest(OmegaConf.to_yaml(env.config, resolve=True).encode()),
            "input_hash": digest(
                path.tobytes()
                + requests.tobytes()
                + json.dumps(row, sort_keys=True).encode()
            ),
            "jaw_limits": [
                [float(d.gripper_min), float(d.gripper_max)]
                for d in env.drives.values()
            ],
        }
        if verify:
            other = replay.replay_env(
                task,
                ep,
                PROFILE,
                wrist_fit=profile == "3b",
                demo_motion=profile == "3a",
            )
            try:
                list(
                    replay.replay_frames(
                        other, *replay.initialize(other, row), stop_at_terminal=False
                    )
                )
                print(
                    "replay difference",
                    max(
                        abs(cube[-1, i, :7] - pose(c.pose)).max()
                        for i, c in enumerate(other.cubes.values())
                    ),
                    flush=True,
                )
            finally:
                other.close()
        tmp = dest.with_suffix(".partial.npz")
        np.savez_compressed(
            tmp,
            meta=json.dumps(meta),
            arm=arm[::stride],
            cube=cube[::stride],
            points=np.asarray(pts, np.float32).reshape(-1, 22),
            path=reference,
        )
        tmp.replace(dest)
        print(key, meta["terminal"], n, len(pts), flush=True)
    finally:
        env.close()


def jobs(mode):
    rows = list(replay.cases(PROFILE))
    if mode == "action":
        return [(t, i, "3b", "action") for t, i in rows]
    if mode == "nominal":
        return [(t, i, p, "base") for p in ("3b", "3a") for t, i in rows]
    return [
        (t, i, "3b", v)
        for t, i in rows
        if i % 5 == 3
        for v in ["repeat"]
        + [
            f"{r}_{a}_{d}"
            for r in (["red"] if t == "lift" else ["red", "green"])
            for a in ("x", "y", "yaw")
            for d in ((-3, 3) if a == "yaw" else (-2, -1, 1, 2))
        ]
        + [
            f"jaw_{s}_{d}"
            for s in (["left", "right"] if t == "sort" else ["right"])
            for d in (-1, 1)
        ]
    ]


if __name__ == "__main__":
    TICKS.mkdir(exist_ok=True, parents=True)
    if sys.argv[1] == "batch":
        for t, i, p, v in json.loads(sys.argv[2]):
            run(t, i, p, v)
    elif sys.argv[1] == "test":
        run("sort", 28, "3b", verify=True)
    else:

        def batch(rows):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.phase4.physics",
                    "batch",
                    json.dumps(rows),
                ],
                check=True,
            )

        for mode in sys.argv[1:]:
            work = [
                j
                for j in jobs(mode)
                if not (TICKS / ("-".join(map(str, j)) + ".npz")).exists()
            ]
            with ThreadPoolExecutor(
                int(os.environ.get("PHYSICS_WORKERS", "4"))
            ) as pool:
                list(pool.map(batch, [work[j : j + 8] for j in range(0, len(work), 8)]))
