"""Simulated paired MT-01 wrist observations and closed-loop evaluation. No hardware."""

import argparse
import csv
import hashlib
import importlib.util
import json
import time
from collections import deque
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

if __package__:
    from .check_mt01_stack_inputs import FILES, load_model
else:
    from check_mt01_stack_inputs import FILES, load_model

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "runs/iphone-sample/calibrated/mt01"
GRIP_HASH = "b5a7dc484f78f5de8dca57da08656e05a3ddf96e286d990d634df4e46c5f489e"


def decoder(folder):
    src = folder / "gripper.py"
    if hashlib.sha256(src.read_bytes()).hexdigest() != GRIP_HASH:
        raise ValueError("Unexpected gripper decoder")
    spec = importlib.util.spec_from_file_location("mt01_grip", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.BinaryGripper


def mounts(link_pose):
    # Local +X looks forward, +Y left and +Z up. Reflect origin AND basis.
    mirror = np.diag([1.0, -1.0, 1.0, 1.0])
    alternate = mirror @ link_pose @ mirror
    # Second estimate from the board aperture in the supplied bracket mesh.
    bracket = alternate.copy()
    bracket[:3, 3] = [0.0025, 0.0717, 0.0042] + 0.0057 * alternate[:3, 0]
    return {"alternate": alternate, "bracket": bracket}


def extra_views(env, calibration=None):
    import sapien

    world = env.world
    links = {a.name: a.entity for a in world.right.links}
    holder = links["gripper_link"]
    poses = mounts((holder.pose.inv() * links["camera_link"].pose).to_transformation_matrix())
    c = env.station.cameras
    cameras = {}
    if calibration:
        poses["fitted"] = np.asarray(calibration["gripper_from_camera_sapien_m"])
    for name, pose in poses.items():
        camera = world.scene.add_mounted_camera(
            name,
            holder,
            sapien.Pose(pose),
            640,
            480,
            np.deg2rad(c.wrist_fovy_deg),
            c.rig.near_m,
            c.rig.far_m,
        )
        if name == "fitted":
            k = np.asarray(calibration["K"])
            camera.set_perspective_parameters(
                c.rig.near_m, c.rig.far_m, k[0, 0], k[1, 1], k[0, 2] + 0.5, k[1, 2] + 0.5, 0.0
            )
        cameras[name] = camera
    return cameras


def resized(im):
    return cv.resize(im, (192, 144), interpolation=cv.INTER_AREA)


def history(window):
    return np.stack([window[0]] * (4 - len(window)) + list(window))


def stack_sample(step, close, info):
    """Read the simulator's contact flags and positions after one control step."""
    row = {
        "step": step,
        "close_intent": bool(close),
        "offset_mm": round(float(info["center_offset_m"]) * 1000, 3),
    }
    for key in ("grasped", "released", "red_supported_by_green", "centered", "stable"):
        row[key] = bool(info[key])
    for color in ("red", "green"):
        xyz = info["object_centers_m"][color]
        for axis, val in zip("xyz", xyz, strict=True):
            row[f"{color}_{axis}_mm"] = round(float(val) * 1000, 3)
        row[f"{color}_bottom_mm"] = round(float(info["bottom_heights_m"][color]) * 1000, 3)
    return row


@torch.inference_mode()
def run(args, model, grip, task, seed, calibration, *, reset=None, wrist_transform=None):
    from so101.simulator.lift_env import LiftEnv
    from so101.simulator.stack_env import StackEnv

    env = (LiftEnv if task == "lift" else StackEnv)()
    env.config.max_steps = 390
    config = json.loads((args.model / "config.json").read_text())
    assert config["stride"] == 5 and config["history"] == [-15, -10, -5, 0]
    assert env.config.control_hz == config["control_hz"] == 30
    lo, hi, slew = [np.array(config["targets"][k]) for k in ("lower", "upper", "slew")]
    tid = torch.tensor([config["tasks"].index(task)])
    env.capture_images = False
    if reset is None:
        obs, _ = env.reset(seed=seed)
    else:
        obs = reset(env, seed)
    extra = extra_views(env, calibration)
    names = list(extra) if args.collect else [k for k in extra if args.view == k]
    if reset is not None:
        names = ["fitted"]
    prev = obs["state"]["right_arm"].copy()
    close = grasped = False
    peak = 0.0
    states, inputs = deque(maxlen=4), deque(maxlen=4)
    reference = deque(maxlen=4)
    data = []
    trace = []
    while not env.done:
        frames = {k: resized(v) for k, v in env.world.images().items()}
        for name in names:
            camera = extra[name]
            camera.take_picture()
            frame = (camera.get_picture("Color")[:, :, :3].clip(0, 1) * 255).astype(np.uint8)
            frames[name] = resized(wrist_transform(frame) if wrist_transform else frame)
        state = np.array([*obs["state"]["right_arm"], close], dtype=np.float32)
        inputs.append(np.stack([frames["front"], frames[args.view]]))
        states.append(state)
        rgb = torch.from_numpy(history(inputs)[None])
        q = torch.from_numpy(history(states)[None, :, None, :])
        pred = model(rgb, q, tid)[0][0, :, 0].numpy()
        if not np.isfinite(pred).all():
            raise ValueError("Non-finite predictions")
        if args.collect:
            data.append(dict(**frames, state=state, teacher=pred))
        elif args.correct:
            # Ask the frozen checkpoint on its original view of the same state.
            # Only the adapted policy drives this simulation.
            reference.append(np.stack([frames["front"], frames["wrist"]]))
            label = model.base(torch.from_numpy(history(reference)[None]), q, tid)[0][0, :, 0].numpy()
            if not np.isfinite(label).all():
                raise ValueError("Non-finite reference targets")
            data.append(dict(**frames, state=state, teacher=label))
        for proposal in pred[:5].astype(float):
            close = bool(proposal[5] > 0)
            proposal[5] = grip.target(prev[5], obs["state"]["right_arm"][5], close=close, step=env.steps)
            cmd = np.clip(np.clip(proposal, prev - slew, prev + slew), lo, hi)
            obs, _, _, _, info = env.step(cmd)
            if task == "stack" and getattr(args, "trace_stack", False):
                trace.append(stack_sample(env.steps, close, info))
            prev = np.array(info["applied_action"])
            grasped |= bool(info["grasped"])
            peak = max(peak, float(env.cubes["red"].bounds()[0][2] * 1000))
            if env.done:
                break
    result = {
        "task": task,
        "seed": seed,
        "steps": env.steps,
        "reason": info["reason"],
        "grasped": grasped,
        "peak_mm": round(peak, 2),
        "view": args.view,
        "checkpoint": FILES["model.safetensors"],
    }
    if task == "stack":
        result["final_offset_mm"] = round(float(info["center_offset_m"]) * 1000, 3)
    env.close()
    if trace:
        with (args.out / f"stack-{seed}-trace.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(trace[0]))
            writer.writeheader()
            writer.writerows(trace)
    return result, data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", choices=["lift", "stack"], default=["stack", "lift"])
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--collect", action="store_true")
    p.add_argument(
        "--correct", action="store_true", help="Collect teacher labels on simulated student states"
    )
    p.add_argument("--view", choices=["wrist", "alternate", "bracket", "fitted"], default="wrist")
    p.add_argument("--calibration", type=Path)
    p.add_argument("--adapter", type=Path)
    args = p.parse_args()
    if args.collect and (args.view != "wrist" or args.adapter):
        p.error("Collect with the frozen reference only")
    if args.correct and (not args.adapter or args.view == "wrist"):
        p.error("Corrections require an adapted student and an alternate wrist view")
    if args.view == "fitted" and not args.calibration:
        p.error("Missing calibrated lens and mount")
    calibration = json.loads(args.calibration.read_text()) if args.calibration else None
    torch.set_num_threads(3)
    cv.setNumThreads(2)
    model = load_model(args.model)
    grip = decoder(args.model)
    if args.adapter:
        from finetune_mt01_wrist import adapted

        model = adapted(model, args.adapter)
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "run.json").write_text(
        json.dumps(dict(**vars(args), camera_fit=calibration), default=str, indent=2)
    )
    t0 = time.monotonic()
    for seed in range(args.start, args.start + args.count):
        for task in args.tasks:
            r, data = run(args, model, grip(), task, seed, calibration)
            if args.correct or (args.collect and r["reason"] == "success"):
                np.savez(
                    args.out / f"{task}-{seed}.npz", **{k: np.stack([f[k] for f in data]) for k in data[0]}
                )
            with (args.out / "results.jsonl").open("a") as f:
                print(json.dumps(r), file=f)
            print(
                round(time.monotonic() - t0, 1),
                task,
                seed,
                r["reason"],
                r["steps"],
                r["grasped"],
                flush=True,
            )


if __name__ == "__main__":
    main()
