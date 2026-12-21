"""Render diagnostic poses in an isolated scene, never feeding poses into physics."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import sapien

from scripts.fit_demo_motion import interp
from scripts.phase4.extract import rows
from scripts.phase4.physics import OUT, PROFILE, TICKS, replay
from scripts.phase4.reconstruct import DATA, timing
from scripts.policy_camera_samples import set_pose
from scripts.verify_ta_cameras import recording

MEDIA = OUT / "frames"


def blend(a, t):
    i = int(np.floor(t))
    x = a[i, :7].copy()
    y = a[min(i + 1, len(a) - 1), :7].copy()
    if x[3:] @ y[3:] < 0:
        y[3:] *= -1
    v = x + (y - x) * (t - i)
    v[3:] /= np.linalg.norm(v[3:])
    return v


def render(task, ep, frames=None):
    key = f"{task}-{ep}"
    marker = MEDIA / (key + ".json")
    if (
        frames is None
        and marker.exists()
        and marker.stat().st_mtime >= (DATA / f"{key}.npz").stat().st_mtime
    ):
        return
    env = replay.replay_env(task, ep, PROFILE, wrist_fit=True)
    try:
        path, _ = replay.initialize(env, replay.cases(PROFILE)[task, ep])
        full = frames is not None
        if not full:
            jaw = [
                int(r["jaw_start"])
                for r in rows("ta-jaw-events.csv")
                if r["task"] == task and int(r["episode"]) == ep and r["jaw_start"]
            ]
            frames = sorted(
                {
                    0,
                    len(path) - 1,
                    *[
                        min(len(path) - 1, max(0, t + d))
                        for t in jaw
                        for d in (-12, 3, 22)
                    ],
                }
            )
        A = dict(np.load(DATA / f"{key}.npz"))
        sims = []
        for v in ("base", "action"):
            with np.load(TICKS / f"{key}-3b-{v}.npz") as raw:
                sims.append((raw["arm"], raw["cube"]))
        for view, offset in timing(task).items():
            orig = recording(task, ep, view, frames, len(path))
            for i in frames:
                t = np.clip(i + offset, 0, len(path) - 1)
                imgs = [orig[i] if full else cv2.resize(orig[i], (320, 240))]
                for j in range(3):
                    set_pose(
                        env,
                        interp(path, t)
                        if not j
                        else interp(sims[j - 1][0][:, :, :6], 8 * t),
                    )
                    for k, (role, cube) in enumerate(env.cubes.items()):
                        p = (
                            blend(A[role], t)
                            if not j
                            else blend(sims[j - 1][1][:, k], t * 8)
                        )
                        if not np.isfinite(p).all():
                            p = np.array([0, 0, -1, 1, 0, 0, 0])
                        cube.body.entity.pose = (
                            sapien.Pose(p[:3], p[3:]) * cube.shape.local_pose.inv()
                        )
                    im = env.world.images(dual_arm=task == "sort", views=[view])[view][
                        :, :, ::-1
                    ]
                    imgs.append(
                        im
                        if full
                        else cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA)
                    )
                dest = MEDIA / f"{key}-{view}-{i}{'-native' if full else ''}.jpg"
                assert cv2.imwrite(
                    str(dest), np.hstack(imgs), [cv2.IMWRITE_JPEG_QUALITY, 92]
                )
        if not full:
            marker.write_text(json.dumps(frames))
        print(key, frames, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    MEDIA.mkdir(exist_ok=True, parents=True)
    if len(sys.argv) > 1 and sys.argv[1] == "batch":
        for t, e in json.loads(sys.argv[2]):
            render(t, e)
    elif len(sys.argv) > 1:
        render(sys.argv[1], int(sys.argv[2]), list(map(int, sys.argv[3:])))
    else:

        def batch(rows):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.phase4.render",
                    "batch",
                    json.dumps(rows),
                ],
                check=True,
            )

        todo = [
            k
            for k in replay.cases(PROFILE)
            if (
                not (MEDIA / f"{k[0]}-{k[1]}.json").exists()
                or (MEDIA / f"{k[0]}-{k[1]}.json").stat().st_mtime
                < (DATA / f"{k[0]}-{k[1]}.npz").stat().st_mtime
            )
            and (TICKS / f"{k[0]}-{k[1]}-3b-action.npz").exists()
        ]
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(batch, [todo[j : j + 2] for j in range(0, len(todo), 2)]))
