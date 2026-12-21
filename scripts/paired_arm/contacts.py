from collections import Counter

import numpy as np

from .common import PROFILE, environment, replay


def probe(e, k):
    env = environment("sort", e, k)
    try:
        path, jaw = replay.initialize(env, replay.cases(PROFILE)["sort", e])
        d = env.drives["left"]
        names = {l: l.name for l in d.arm.links}

        def log(t, targets, metrics, event):
            if t not in [80, 400, 800, 1200, 1600]:
                return
            hit = Counter()
            for c in env.world.scene.get_contacts():
                if any(b in names for b in c.bodies):
                    for pt in c.points:
                        if np.linalg.norm(pt.impulse) > 1e-6:
                            hit[
                                tuple(names.get(b, b.entity.name) for b in c.bodies)
                            ] += round(float(np.linalg.norm(pt.impulse)), 4)
            print(
                "DIAG",
                e,
                k,
                t,
                np.round(np.rad2deg(targets[0]), 1),
                np.round(np.rad2deg(d.arm.qpos[d.indices] - targets[0]), 1),
                hit,
            )

        list(
            replay.replay_frames(
                env, path, jaw, stop_at_terminal=False, observe_tick=log
            )
        )
    finally:
        env.close()


if __name__ == "__main__":
    for e in [51, 56]:
        for k in ["B0", "B2", "B1"]:
            probe(e, k)
