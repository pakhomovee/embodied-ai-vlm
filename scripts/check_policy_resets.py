"""Recheck the shipped top view against saved native reset detections, including ray scale."""

import argparse

import numpy as np

from scripts import replay_ta_fixed as replay
from scripts.fit_policy_cameras import OUT, baseline
from scripts.report_walkthroughs import metric_key, xy
from scripts.verify_ta_cameras import target
from scripts.verify_walkthrough_replays import write_csv
from so101.simulator.ta_placement import table_points


def check(profile, task):
    cases = replay.cases(profile)
    result = []
    for row in baseline(profile):
        name, ep, t, camera = metric_key(row)
        if name != task or ep % 5 != 3 or t or camera != "front":
            continue
        env = replay.replay_env(task, ep, profile)
        try:
            replay.initialize(env, cases[task, ep])
            im = env.world.images()["front"][:, :, ::-1]
            for color in ("red",) if task == "lift" else ("red", "green"):
                real = xy(row, color, "real")
                old = xy(row, color, "sim")
                new = np.array(target(im, color == "green", True)[:2])
                uv = np.stack([real, old, new])
                if not np.isfinite(uv).all():
                    raise ValueError(f"Unpaired reset {task} {ep} {color}")
                plane = table_points(uv, env.station, 0.015, rendered=True)

                def errors(points):
                    return np.linalg.norm(points[1:] - points[0], axis=1)

                before, after = errors(uv)
                prior_mm, current_mm = errors(plane) * 1000
                result.append(
                    {
                        "task": task,
                        "episode": ep,
                        "color": color,
                        "before_px": before,
                        "after_px": after,
                        "before_mm": prior_mm,
                        "after_mm": current_mm,
                    }
                )
        finally:
            env.close()
    write_csv(OUT / f"{profile}-{task}-resets.csv", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=replay.WALKTHROUGHS)
    parser.add_argument("task", choices=replay.ENVS)
    args = parser.parse_args()
    check(args.profile, args.task)
