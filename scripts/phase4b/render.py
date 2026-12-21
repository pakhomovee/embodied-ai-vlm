"""Diagnostic scene only. Physics is never stepped after injecting a pose."""

import json
import subprocess
import sys

import cv2
import numpy as np
import sapien

from scripts.geometry_samples import events
from scripts.phase4.physics import PROFILE, TICKS, replay
from scripts.phase4.render import blend
from scripts.render_demo_motion import frame, interp, set_pose, target

from .track import OUT, TRACK, r

MEDIA = OUT / "media"
MODES = ["static", "reconstructed", "cube_only", "arm_only", "free"]


def scene(env, task, e):
    dest = MEDIA / f"{task}-{e}.json"
    if dest.exists():
        return
    path, _ = replay.initialize(env, replay.cases(PROFILE)[task, e])
    with np.load(TICKS / f"{task}-{e}-3b-base.npz") as data:
        arm, cube = data["arm"], data["cube"]
        meta = json.loads(str(data["meta"]))
        np.testing.assert_array_equal(path, data["path"])
    truth = dict(np.load(TRACK / f"{task}-{e}.npz"))
    ev = events()
    rows = []
    for s in env.drives:
        if (task, e, s) not in ev:
            continue
        start, role = ev[task, e, s]
        if role not in env.cubes:
            continue
        for dt in [-24, -18, -12, -8, -4, 2, 8, 22]:
            i = start + dt
            if i < 0 or i >= len(path):
                continue
            for view in (s + "_wrist" if task == "sort" else "wrist", "front"):
                if view == "front" and dt in (-18, -8, -4, 2):
                    continue
                src = frame(task, e, view, i)
                if not src.exists():
                    continue
                t = np.clip(i + r.timing(task)[view], 0, len(path) - 1)
                real = cv2.imread(str(src))
                panels = [real]
                errors = []
                uv = target(real, role == "green", view == "front")[:2]
                for mode in MODES:
                    set_pose(
                        env,
                        interp(arm[:, :, :6], 8 * t)
                        if mode in ("arm_only", "free")
                        else interp(path, t),
                    )
                    for j, k in enumerate(meta["roles"]):
                        c = env.cubes[k]
                        if mode in ("reconstructed", "arm_only"):
                            a = blend(truth[k], t)
                        else:
                            a = blend(cube[:, j], 0 if mode == "static" else t * 8)
                        if not np.isfinite(a).all():
                            a = np.array([0, 0, -1, 1, 0, 0, 0])
                        c.body.entity.pose = (
                            sapien.Pose(a[:3], a[3:]) * c.shape.local_pose.inv()
                        )
                    im = env.world.images(dual_arm=task == "sort", views=(view,))[view][
                        :, :, ::-1
                    ]
                    panels.append(im)
                    d = np.linalg.norm(
                        np.subtract(
                            target(im, role == "green", view == "front")[:2], uv
                        )
                    )
                    errors.append(round(float(d), 3) if np.isfinite(d) else None)
                name = f"{task}-{e}-{s}-{view}-{i}.jpg"
                assert cv2.imwrite(
                    str(MEDIA / name), np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 90]
                )
                rows.append(
                    {
                        "file": name,
                        "task": task,
                        "e": e,
                        "s": s,
                        "view": view,
                        "i": i,
                        "role": role,
                        "dt": dt,
                        "quality": int(truth[role][round(t), 7]),
                        "repeat": bool(r.read(task, e, view)[i][0]),
                        "errors": errors,
                    }
                )
    dest.write_text(json.dumps(rows))
    print(task, e, flush=True)


def main():
    MEDIA.mkdir(exist_ok=True, parents=True)
    if len(sys.argv) > 1:
        task = sys.argv[1]
        eps = list(map(int, sys.argv[2:]))
        env = replay.replay_env(task, eps[0], PROFILE, unified_calibration=True)
        try:
            for e in eps:
                scene(env, task, e)
        finally:
            env.close()
        return
    for task, lo, hi in [
        ("sort", 0, 49),
        ("sort", 49, 100),
        ("lift", 0, 50),
        ("stack", 0, 100),
    ]:
        eps = [
            e
            for e in range(lo, hi)
            if (
                e % 5 == 3
                or (task, e)
                in [
                    ("stack", 92),
                    ("lift", 1),
                    ("stack", 19),
                    ("sort", 29),
                    ("sort", 4),
                    ("sort", 26),
                    ("sort", 54),
                    ("sort", 82),
                ]
            )
            and not (MEDIA / f"{task}-{e}.json").exists()
        ]
        for j in range(0, len(eps), 6):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.phase4b.render",
                    task,
                    *map(str, eps[j : j + 6]),
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
