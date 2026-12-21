"""Measure loaded self-contact at all ticks without modifying filtering or solver settings."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .common import OUT, PROFILE, environment, replay


def run(e, k):
    dest = OUT / f"contact-{e}-{k}.npz"
    if dest.exists():
        return
    env = environment("sort", e, k)
    try:
        path, jaw = replay.initialize(env, replay.cases(PROFILE)["sort", e])
        names = {
            l: (i, l.name)
            for i, d in enumerate(env.drives.values())
            for l in d.arm.links
        }
        rows = np.zeros((8 * (len(path) - 1) + 1, 2, 4), np.float32)

        def log(t, targets, metrics, event):
            for c in env.world.scene.get_contacts():
                a, b = c.bodies
                if b in names:
                    a, b = b, a
                if a not in names:
                    continue
                i, l = names[a]
                if b in names and names[b][0] == i:
                    ch = int({l, names[b][1]} != {"gripper_link", "shoulder_link"})
                elif b == env.table_body:
                    ch = 2
                else:
                    continue
                for pt in c.points:
                    rows[t, i, ch] += np.linalg.norm(pt.impulse)
                    rows[t, i, 3] = min(rows[t, i, 3], pt.separation)

        list(
            replay.replay_frames(
                env, path, jaw, stop_at_terminal=False, observe_tick=log
            )
        )
        np.savez_compressed(dest, log=rows)
    finally:
        env.close()


def batch(jobs):
    subprocess.run(
        [sys.executable, "-m", "scripts.paired_arm.census", json.dumps(jobs)],
        check=True,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for e, k in json.loads(sys.argv[1]):
            run(e, k)
    else:
        jobs = [(e, k) for e in range(100) for k in ("B0", "B2")]
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(batch, [jobs[i : i + 7] for i in range(0, len(jobs), 7)]))
