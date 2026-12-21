"""Re-render the reserved camera comparisons with fitted optics and frozen starts."""

import argparse
import json
import subprocess
import sys

import numpy as np
from omegaconf import OmegaConf

from scripts import replay_ta_fixed as replay
from scripts.measure_station_materials import scanlines, stripe
from scripts.policy_camera_samples import OUT
from scripts.verify_ta_cameras import measurements, recording, sample_times
from scripts.verify_walkthrough_replays import write_csv


def run(profile, task):
    fit = json.loads((OUT / "fit.json").read_text())
    if task != "sort":
        fit.pop("arm")
    metrics = []
    tape = []
    for (name, ep), row in replay.cases(profile).items():
        if name != task or ep % 5 != 3:
            continue
        base = replay.replay_env(task, ep, profile)
        cfg = OmegaConf.merge(base.config, {"setup": fit})
        base.close()
        env = replay.ENVS[task](cfg)
        try:
            path, requests = replay.initialize(env, row)
            archive = replay.archive(task)
            state = np.stack(
                archive["observation.state"][archive["episode_index"] == ep]
            )
            times = sample_times(state)
            views = (
                ["front", "left_wrist", "right_wrist"] if task == "sort" else ["front"]
            )
            real = {v: recording(task, ep, v, times, len(path)) for v in views}
            ticks = replay.replay_frames(env, path, requests, stop_at_terminal=False)
            for t in range(len(path)):
                if t:
                    next(ticks)
                if t not in times:
                    continue
                sim = env.world.images(dual_arm=task == "sort")
                for v in views:
                    metrics.append(
                        dict(
                            task=task,
                            episode=ep,
                            frame=t,
                            camera=v,
                            split="reserved",
                            **measurements(real[v][t], sim[v][:, :, ::-1], v, task),
                        )
                    )
                if not t:
                    for category, i, f, center, normal in scanlines(env):
                        a, b = [
                            stripe(im, center, normal)
                            for im in [real["front"][0], sim["front"][:, :, ::-1]]
                        ]
                        tape.append(
                            {
                                "task": task,
                                "episode": ep,
                                "rail": i,
                                "fraction": f,
                                "category": category,
                                "center_error_px": abs(a[0] - b[0])
                                if a and b
                                else None,
                            }
                        )
            print(profile, task, ep, flush=True)
        finally:
            env.close()
    write_csv(OUT / f"{profile}-{task}.csv", metrics)
    write_csv(OUT / f"{profile}-{task}-tape.csv", tape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", choices=replay.WALKTHROUGHS, default="station_8490")
    parser.add_argument("--task", choices=replay.ENVS)
    args = parser.parse_args()
    if args.task:
        run(args.setup, args.task)
    else:
        for task in ("sort", "lift", "stack"):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.validate_policy_cameras",
                    "--setup",
                    args.setup,
                    "--task",
                    task,
                ],
                check=True,
            )
