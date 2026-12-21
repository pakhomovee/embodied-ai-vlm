"""Paired offline TA policy trials. No console or device access."""

import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from scripts import mt01_wrist_rollout as mt1
from scripts import mt06_course_policy as mt6
from so101.config import compose_run
from so101.simulator.lift_env import LiftEnv
from so101.simulator.sort_env import SortEnv
from so101.simulator.stack_env import StackEnv

HERE = Path(__file__).resolve().parent
ENVS = {"lift": LiftEnv, "stack": StackEnv, "sort": SortEnv}
GEOMETRIES = ("ta", "ta_fixed", "movable")
OUTPUT = HERE.parent / "experiments/records/ta-closed-loop.jsonl"


def calibrations():
    fixed = compose_run("lift_env", ["setup=ta_fixed"]).setup.arm.ta
    free = {}
    with np.load(HERE / "geometry.npz") as data:
        focal = float(data["focal"])
    with (HERE / "fits.jsonl").open() as f:
        for line in f:
            side, mode, _, result = json.loads(line)
            if mode == "free":
                x = result["x"]
                free[side] = {
                    "joint_delta_deg": x[:5],
                    "root_delta_world_mm": x[5:8],
                    "wrist_delta_gripper_mm": x[8:11],
                    "wrist_delta_optical_rotvec_deg": x[11:14],
                    "wrist_focal_px": float(focal * np.exp(0.01 * x[14])),
                }
    offsets = {"A": {}, "B": {}, "C": {}}
    for side in ("right", "left"):
        offsets["A"][side] = [0.0] * 6
        offsets["B"][side] = [*fixed[side].joint_delta_deg, 0.0]
        offsets["C"][side] = [*free[side]["joint_delta_deg"], 0.0]
    return offsets, free


def environment(task, geometry, free):
    profile = "ta_fixed" if geometry == "movable" else geometry
    cfg = compose_run(task + "_env", ["setup=" + profile])
    if geometry == "movable":
        for side, values in free.items():
            for k, v in values.items():
                cfg.setup.arm.ta[side][k] = v
    return ENVS[task](cfg)


def releases():
    assert mt6.ROUND == "20"
    mt6.verify_release()
    return {
        "MT-01": (
            mt1.load_model(mt1.MODEL),
            mt1.decoder(mt1.MODEL)(),
            json.loads((mt1.MODEL / "config.json").read_text()),
        ),
        "MT-06": (
            mt6._module("modeling_so101").load_policy(mt6.MODEL, device="cpu"),
            mt6._module("gripper").BinaryGripper(),
            json.loads((mt6.MODEL / "config.json").read_text()),
        ),
    }


@torch.inference_mode()
def episode(env, task, seed, policy, release, offset):
    model, grip, cfg = release
    env.capture_images = True
    obs, reset = env.reset(seed=seed)
    names = (
        ("front", "left_wrist", "right_wrist") if task == "sort" else ("front", "wrist")
    )
    delta = np.array([offset[s] for s in env.arms], dtype=np.float32)

    def read(obs):
        return np.stack([obs["state"][s + "_arm"] for s in env.arms]) + delta

    measured = read(obs)
    initial = measured - delta
    lo, hi, slew = (np.array(cfg["targets"][k]) for k in ("lower", "upper", "slew"))
    prev = np.clip(measured, lo, hi).astype(np.float32)
    bits = np.zeros(len(env.arms), bool)
    grasps = np.zeros(len(bits), int)
    clips = np.zeros(len(bits), int)
    images, states = deque(maxlen=4), deque(maxlen=4)
    task_id = cfg["tasks"].index(task)
    if policy == "MT-06":
        model.start_episode(0, seed=seed)
    while not env.done:
        frames = np.stack([mt1.resized(obs["images"][k]) for k in names])
        state = np.column_stack([measured, bits]).astype(np.float32)
        if policy == "MT-06":
            plan = model([(0, task_id, env.steps, frames, state)])[0]
        else:
            images.append(frames)
            states.append(state)
            plan = model(
                torch.from_numpy(mt1.history(images)[None]),
                torch.from_numpy(mt1.history(states)[None]),
                torch.tensor([task_id]),
            )[0][0, : cfg["stride"]].numpy()
        assert plan.shape == (5, len(bits), 6) and np.isfinite(plan).all()
        for row in plan:
            bits = row[:, 5] > 0
            cmd = np.clip(np.clip(row, prev - slew, prev + slew), lo, hi)
            for i, close in enumerate(bits):
                cmd[i, 5] = grip.target(
                    prev[i, 5], measured[i, 5], close=close, step=env.steps
                )
            env.capture_images = (env.steps + 1) % 5 == 0
            obs, _, _, _, info = env.step((cmd - delta).ravel())
            prev = np.asarray(info["applied_action"], np.float32).reshape(-1, 6) + delta
            clips += np.any(abs(prev[:, :5] - cmd[:, :5]) > 0.001, axis=1)
            measured = read(obs)
            if task == "sort":
                grasps += [
                    any(s in obj["held_by"] for obj in info["objects"].values())
                    for s in env.arms
                ]
            else:
                grasps[0] += int(info["grasped"])
            if env.done:
                break
    return {
        "reason": info["reason"],
        "steps": env.steps,
        "grasps": grasps.tolist(),
        "clips": clips.tolist(),
        "initial": initial.round(4).tolist(),
        "spawn": reset["spawn"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--tasks", nargs="+", choices=ENVS, default=list(ENVS))
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument(
        "--control-only",
        action="store_true",
        help="Run the original track1 geometry separately.",
    )
    subset.add_argument(
        "--refined-only",
        action="store_true",
        help="Run the session refinements for Stack and Sort. Lift is identical to ta_fixed.",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.control_only and args.output is None:
        args.output = OUTPUT.with_name("ta-closed-loop-control.jsonl")
    if args.output is None:
        args.output = (
            OUTPUT.with_name("ta-closed-loop-refined.jsonl")
            if args.refined_only
            else OUTPUT
        )
    geometries = ("ta_refined",) if args.refined_only else GEOMETRIES
    if args.control_only:
        geometries = ("track1",)
    torch.set_num_threads(3)
    cv.setNumThreads(2)
    offsets, free = calibrations()
    models = releases()
    keys = ("task", "geometry", "seed", "policy", "adapter")
    done = set()
    if args.output.exists():
        for line in args.output.read_text().splitlines():
            row = json.loads(line)
            done.add(tuple(row[k] for k in keys))
    with args.output.open("a") as f:
        for task in args.tasks:
            if args.refined_only and task == "lift":
                continue
            for geometry in geometries:
                env = environment(task, geometry, free)
                try:
                    for seed in range(9000000, 9000000 + args.seeds):
                        for policy, release in models.items():
                            for adapter, offset in offsets.items():
                                key = (task, geometry, seed, policy, adapter)
                                if key in done:
                                    continue
                                t = time.monotonic()
                                result = episode(
                                    env, task, seed, policy, release, offset
                                )
                                print(
                                    json.dumps({**dict(zip(keys, key)), **result}),
                                    file=f,
                                    flush=True,
                                )
                                print(
                                    *key,
                                    result["reason"],
                                    result["steps"],
                                    round(time.monotonic() - t, 2),
                                    flush=True,
                                )
                finally:
                    env.close()


if __name__ == "__main__":
    main()
