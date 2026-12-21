"""Re-use the local measured shelf scene to train and check a separate home wrist adapter."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

if __package__:
    from .finetune_mt01_wrist import adapted
    from .mt01_wrist_rollout import MODEL, ROOT, decoder, load_model, run
else:
    from finetune_mt01_wrist import adapted
    from mt01_wrist_rollout import MODEL, ROOT, decoder, load_model, run


def placements(seed, task):
    rng = np.random.default_rng(seed)
    while True:
        red, green = rng.integers([214, -53], [301, 54], size=(2, 2))
        # Leave clearance around the open fingers at reset.
        if any(x < 236 and abs(y) < 36 for x, y in (red, green)):
            continue
        if task == "lift":
            return {"red": red.tolist()}
        if np.linalg.norm(red - green) > 55:
            return {"red": red.tolist(), "green": green.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--calibration", type=Path, default=ROOT / "output/mt01-wrist/wrist.json")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument(
        "--trace-stack", action="store_true", help="Save per-step cube and contact measurements"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--collect", action="store_true")
    mode.add_argument("--correct", action="store_true", help="Label adapted-policy states with MT-01")
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    args.view = "wrist" if args.collect else "fitted"
    args.tasks = ["lift", "stack"]
    args.include_attempts = True
    if args.collect and (args.adapter or args.start < 5):
        parser.error("Collect on new placements with the unchanged policy")
    if args.correct and (not args.adapter or args.start < 5):
        parser.error("Corrections require an adapter and new placements")
    if args.start < 0 or args.count < 1:
        parser.error("Use a nonnegative start and a positive count")
    if __package__:
        from . import mt01_home_scene as simulate
    else:
        import mt01_home_scene as simulate

    calibration = json.loads(args.calibration.read_text())
    model = load_model(args.model)
    grip = decoder(args.model)
    torch.set_num_threads(3)
    cv.setNumThreads(2)
    if args.adapter:
        model = adapted(model, args.adapter)
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "run.json").write_text(
        json.dumps(dict(**vars(args), camera_fit=calibration), default=str, indent=2)
    )

    def reset(env, seed):
        if args.collect:
            # Collect a bounded window around the first approach for each task.
            env.config.max_steps = 110 if env.task == "lift" else 175
        elif args.correct and env.task == "lift":
            env.config.max_steps = 145
        centers = simulate.STARTS[env.task][seed] if seed < 5 else placements(seed, env.task)
        return simulate.reset_home(env, centers)

    for seed in range(args.start, args.start + args.count):
        for task in args.tasks:
            r, data = run(
                args, model, grip(), task, seed, calibration, reset=reset, wrist_transform=simulate.balance
            )
            r["cube_centers_mm"] = simulate.STARTS[task][seed] if seed < 5 else placements(seed, task)
            if args.collect or args.correct:
                # A failed teacher can still supply matched features and predictions.
                np.savez(
                    args.out / f"{task}-{seed}.npz", **{k: np.stack([f[k] for f in data]) for k in data[0]}
                )
            with (args.out / "results.jsonl").open("a") as f:
                print(json.dumps(r), file=f)
            print(task, seed, r["reason"], r["steps"], r["grasped"], flush=True)


if __name__ == "__main__":
    main()
