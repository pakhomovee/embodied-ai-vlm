"""Check images of full motor replays at the archived camera benchmark times.

Requires a local copy of the demonstration archive, a renderer and --traces
from benchmark_motor_tracking. Writes measurements only, with no source images.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from scripts import replay_ta_fixed as replay
from scripts.benchmark_motor_tracking import STATION, episodes
from scripts.replay_motor_response import start_scene
from scripts.report_motor_tracking import write
from scripts.verify_ta_cameras import measurements, recording, sample_times
from so101.simulator.motor_driver import PROFILES, SimDriver
from so101.simulator.motor_physics import prepare_station


def frames(task, episode, profile, trace, times):
    """Yield native RGB images. These are never supplied to the actuator."""
    env = replay.replay_env(task, episode, STATION, wrist_fit=True)
    try:
        if profile == "physical":
            prepare_station(env)
        commands = trace["command"]
        expected = trace["simulated"]
        objects = trace["cubes_m"]
        env.config.max_steps = len(commands)
        start_scene(env, replay.cases(STATION)[task, episode], trace["initial"])
        driver = SimDriver(env, profile=profile)
        # This is the unscored camera pass. Keep filming after a task ends.
        score = env.measure_tick
        env.measure_tick = lambda: (score()[0], None)
        if 0 in times:
            yield 0, env.world.images(dual_arm=task == "sort")
        for t, command in enumerate(commands, 1):
            obs, *_ = driver.step(command)
            state = np.concatenate(list(obs["state"].values()))
            positions = np.stack([c.pose.p for c in env.cubes.values()])
            if not np.array_equal(state, expected[t - 1]) or not np.array_equal(positions, objects[t - 1]):
                raise RuntimeError(f"Replay drift at {task} {episode} {profile} frame {t}")
            if t in times:
                yield t, env.world.images(dual_arm=task == "sort")
    finally:
        env.close()


def score_one(root, task, episode, profiles):
    views = ("front", "left_wrist", "right_wrist") if task == "sort" else ("front", "wrist")
    files = [root / "traces" / f"{task}-{episode}-{p}.npz" for p in profiles]
    with np.load(files[0]) as z:
        measured = np.vstack([z["initial"],z["measured"]])
        commands = z["command"]
    times = set(sample_times(measured))
    videos = {v: recording(task, episode, v, times, len(measured)) for v in views}
    for profile,path in zip(profiles,files,strict=True):
        with np.load(path) as trace:
            np.testing.assert_array_equal(commands,trace["command"])
            np.testing.assert_array_equal(measured,np.vstack([trace["initial"],trace["measured"]]))
            for t, images in frames(task,episode,profile,trace,times):
                for view in views:
                    sim = cv2.cvtColor(images[view], cv2.COLOR_RGB2BGR)
                    metrics = measurements(videos[view][t],sim,view,task)
                    yield dict(task=task,episode=episode,profile=profile,frame=t,camera=view,**metrics)


def summarize(rows):
    """Count missing features explicitly. Exclude both-absent views from visibility rates."""
    reports=[]
    for task in sorted({r["task"] for r in rows}):
        group=[r for r in rows if r["task"]==task]
        for camera in sorted({r["camera"] for r in group}):
            for profile in sorted({r["profile"] for r in group}):
                subset=[r for r in group if r["camera"]==camera and r["profile"]==profile]
                if camera=="front":
                    colors=["red"] if task=="lift" else ["red","green"]
                else:
                    colors=["green" if camera=="left_wrist" else "red"]
                for color in colors:
                    def centers(source):
                        return np.array([[r[f"{color}_{source}_{a}"] for a in ("u","v")] for r in subset])
                    real=centers("real")
                    sim=centers("sim")
                    a=np.isfinite(real).all(axis=1)
                    b=np.isfinite(sim).all(axis=1)
                    diff=np.linalg.norm((real-sim)[a&b],axis=1)
                    reports.append(dict(task=task,profile=profile,camera=camera,cube=color,frames=len(subset),visible_real=int(a.sum()),visible_sim=int(b.sum()),real_only=int((a&~b).sum()),sim_only=int((b&~a).sum()),pairs=len(diff),median_px=float(np.median(diff)) if len(diff) else np.nan,mae_rgb=float(np.mean([r["mae_native"] for r in subset]))))
    return reports


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--split",choices=("train","val","test"),default="val")
    parser.add_argument("--profiles",nargs="+",choices=PROFILES,default=["tracking","physical"])
    parser.add_argument("--task",choices=replay.ENVS)
    parser.add_argument("--episode",type=int)
    args=parser.parse_args()
    if args.episode is not None and not args.task:
        parser.error("--episode requires --task")
    if len(args.profiles)!=len(set(args.profiles)):
        parser.error("Use distinct profiles")
    cv2.setNumThreads(1)
    if set(args.profiles)!={"physical"}:
        import torch
        torch.set_num_threads(1)
    cases=[(t,k) for t,k in episodes(args.split) if (not args.task or args.task==t) and (args.episode is None or args.episode==k)]
    if not cases:
        parser.error("No matching cases in this split")
    label="-".join(map(str,[v for v in (args.split,args.task,args.episode) if v is not None]))
    output=args.root/f"views-{label}"
    output.mkdir()
    rows=[]
    for t,k in cases:
        rows.extend(score_one(args.root,t,k,args.profiles))
        print(t,k,"verified",flush=True)
    write(output/"frames.csv",rows)
    write(output/"summary.csv",summarize(rows))
    print(output)

if __name__=="__main__":
    main()
