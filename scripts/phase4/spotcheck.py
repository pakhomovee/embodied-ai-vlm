"""Cross-check suspect contacts against cooked collider geometry and uninstrumented replays."""

import json

import numpy as np

from scripts.audit_ta_impact import moving_gap_mm
from scripts.phase4.physics import OUT, PROFILE, TICKS, pose, replay


def check(task, ep, p):
    env = replay.replay_env(
        task, ep, PROFILE, wrist_fit=p == "3b", demo_motion=p == "3a"
    )
    try:
        path, cmd = replay.initialize(env, replay.cases(PROFILE)[task, ep])
        with np.load(TICKS / f"{task}-{ep}-{p}-base.npz") as data:
            state = data["cube"]
            meta = json.loads(str(data["meta"]))
        gap = []
        first = None
        original = env.measure_tick

        def observer():
            nonlocal first
            metrics, reason = original()
            t = env.physics_ticks
            if reason and first is None:
                first = [reason, t]
            if (task == "stack" and 752 <= t <= 772) or (
                task == "sort" and ep == 28 and 320 * 8 <= t <= 325 * 8
            ):
                cube = env.cubes["red" if task == "stack" else "green"]
                for link in env.jaws_by_arm["left" if task == "sort" else "right"]:
                    sep = [
                        float(a.separation) * 1000
                        for other, points, _ in env.contacts(cube)
                        if other == link
                        for a in points
                    ]
                    gap.append(
                        {
                            "tick": t,
                            "jaw": link.name,
                            "sat_mm": float(moving_gap_mm(cube, link)),
                            "reported_mm": min(sep, default=None),
                        }
                    )
            return metrics, reason

        env.measure_tick = observer
        for frame, _ in enumerate(
            replay.replay_frames(env, path, cmd, stop_at_terminal=False), 1
        ):
            for i, c in enumerate(env.cubes.values()):
                np.testing.assert_array_equal(state[frame * 8, i, :7], pose(c.pose))
        assert (first or ["clip_end", env.physics_ticks]) == meta["terminal"]
        print(task, ep, p, meta["terminal"], flush=True)
        return gap
    finally:
        env.close()


if __name__ == "__main__":
    out = {}
    for task, ep in [("stack", 92), ("lift", 0), ("sort", 28)]:
        for p in ["3a", "3b"]:
            out[f"{task}-{ep}-{p}"] = check(task, ep, p)
    (OUT / "spot-check.json").write_text(json.dumps(out, indent=2))
