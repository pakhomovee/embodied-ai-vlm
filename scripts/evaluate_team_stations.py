"""Closed-loop trials of the console/team policies on the reconstructed TA stations.

Every policy sees RGB, measured follower joints, the prompt and one calibration profile.
The profile is exported from the simulated station's own config, so it represents a perfect
station calibration. Policies never read simulator object poses. Waits in policy code use
simulated time. Each task runs for up to 45 s (1,350 steps), the console's task budget;
the shorter benchmark deadlines are derived from the recorded success step. Pile instead gets
24 s per cube, so its taller stacks exceed that budget.

Lift succeeds after the cube stays gripped with its underside at least 5 cm up for 3 s.
The environment's own hold test also limits contact velocity, and solver jitter in a
stationary grasp can fail it indefinitely, so that test is not used here.

    PYTHONPATH=src:.:guidance/track1_robot_console/scripts python scripts/evaluate_team_stations.py \
        --setup station_8490 --policy luca --task lift --seeds 10 --output runs/team-stations/x.jsonl
"""
import argparse
import contextlib
import io
import json
import time
import types
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from console.mt06_b import calibrate as cal
from so101.config import compose_run
from so101.simulator.lift_env import LiftEnv
from so101.simulator.pile_env import PileEnv
from so101.simulator.sort_env import SortEnv
from so101.simulator.stack_env import StackEnv
from so101.simulator.swap_env import SwapEnv

ENVS = {"lift": (LiftEnv, "lift_hold_env"), "stack": (StackEnv, "stack_env"), "sort": (SortEnv, "sort_env"),
        "swap": (SwapEnv, "swap_env"), "pile": (PileEnv, "pile_env")}
POLICIES = ("luca", "jonas", "jonas_1x", "stanley", "lift", "lift_relaxed")
KEYS = ("joint_delta_deg", "root_delta_world_mm", "wrist_delta_gripper_mm",
        "wrist_delta_optical_rotvec_deg", "wrist_focal_px")
STEPS = 1350
HOLD_STEPS = 90


def export_profile(cfg, task, path):
    cam = cfg.setup.cameras
    quat = np.array(cam.front_orientation_wxyz, float)
    quat /= np.linalg.norm(quat)
    if quat[0] < 0:
        quat = -quat
    axis = quat[1:] / np.linalg.norm(quat[1:])
    pose = np.r_[cam.front_from_near_m * 1000, 600 - cam.front_from_left_m * 1000, cam.front_height_m * 1000,
                 axis * 2 * np.arccos(quat[0])]
    wrists = {}
    for side in ("left", "right") if task == "sort" else ("right",):
        arm = cfg.setup.arm.ta[side]
        wrists[side] = {k: float(arm[k]) if k == "wrist_focal_px" else [float(x) for x in arm[k]] for k in KEYS}
        # The configs round the base shift differently; the profile requires the documented value.
        root = cal.WRIST[task, side][0]
        assert np.allclose(root, wrists[side]["root_delta_world_mm"], atol=1e-3), (task, side)
        wrists[side]["root_delta_world_mm"] = root
        zero = cal.WRIST[task, side][1]
        assert abs(zero[4] - wrists[side]["joint_delta_deg"][4]) < 1e-3
        wrists[side]["joint_delta_deg"][4] = zero[4]
    meta = dict(version=2, task=task, wrists=wrists, front_pose=pose.tolist(), fitted_joints=cal.JOINTS[:4])
    np.savez_compressed(path, metadata=json.dumps(meta),
                        front=cal.front_grid(pose, "sort_B" if task == "sort" else "single"))
    return pose


class RenderError(BaseException):
    """A renderer fault. It must abort the trial instead of counting against the policy."""


class Camera:
    """Checked renders. On MoltenVK the first frame after a reset can be garbage."""

    def __init__(self, env):
        self.env = env
        self.last = {}
        self.retries = 0

    def shot(self, role):
        try:
            return self.env.world.images(dual_arm=len(self.env.arms) == 2, views=(role,))[role]
        except RuntimeError as exc:
            raise RenderError(str(exc)) from exc

    def read(self, role):
        image = self.shot(role)
        # Accept a frame close to the previous one. Otherwise require two matching renders.
        if role not in self.last or cv2.absdiff(image, self.last[role]).mean() > 8:
            for _ in range(6):
                again = self.shot(role)
                if cv2.absdiff(image, again).mean() < .5:
                    break
                image = again
                self.retries += 1
            else:
                raise RenderError(f"Unstable {role} render")
        self.last[role] = image
        return image


class LazyImages(dict):
    """Render at the current state only the views a policy asks for."""

    def __init__(self, camera):
        super().__init__()
        self.camera = camera

    def __missing__(self, role):
        self[role] = self.camera.read(role)
        return self[role]


def make_policy(name, task, profile, clock):
    config = types.SimpleNamespace(policy_type="dual_arm" if task == "sort" else "single_arm", alignment=str(profile))
    if name == "luca":
        from console.team.luca import DummyPolicy
        return DummyPolicy(config)
    if name in ("lift", "lift_relaxed"):
        from console.team import lift
        if name == "lift_relaxed":
            # Diagnostic. Two gates tuned on the home arm stop every grip here: a jaw reading
            # under 26% (a cube stops the TA jaw near 31%) and arm error under 2.5 degrees
            # (the wrist sags about 3 degrees while squeezing).
            source = Path(lift.cpu.__file__).read_text()
            for old, new in (("q[5] < 26", "q[5] < 40"), ("goal[:5])) < 2.5", "goal[:5])) < 5.0")):
                assert source.count(old) == 1, old
                source = source.replace(old, new)
            exec(compile(source, lift.cpu.__file__, "exec"), lift.cpu.__dict__)
        lift.cpu.time = types.SimpleNamespace(monotonic=clock)
        return lift.DummyPolicy(config)
    if name in ("jonas", "jonas_1x"):
        from console.team import jonas_policy
        jonas_policy.monotonic = clock
        if name == "jonas_1x":  # The speed before his final 1.5x "speed up" commit.
            released = jonas_policy.Real

            def slower(*args, **kwargs):
                robot = released(*args, **kwargs)
                robot.arm_speed_multiplier = 1.0
                return robot
            jonas_policy.Real = slower
        return jonas_policy.DummyPolicy(config)
    from console.team.mt82 import Policy
    return Policy(config, {"mode": "random_batch", "member": 0, "seed": 9000000, "joint_offsets": "calibrated"})


def grasped(info, task):
    if task == "sort":
        return [side for side in ("left", "right")
                if any(side in obj["held_by"] for obj in info["objects"].values())]
    return ["right"] if info["grasped"] else []


def episode(env, task, policy, seed, frames=None, motor=False):
    env.capture_images = False
    obs, reset = env.reset(seed=seed)
    stepper = env
    if motor:
        from so101.simulator.motor_response import SimDriver
        stepper = SimDriver(env)
    camera = Camera(env)
    obs["images"] = LazyImages(camera)
    policy.reset()
    held, error, info = set(), None, {"reason": None}
    raised, longest, first = 0, 0, None
    if frames is not None:
        frames.append(obs["images"]["front"])
    while not env.done:
        try:
            action = np.asarray(policy.get_action(obs), float)
        except Exception as exc:  # The console ends a run when its policy raises.
            error = f"{type(exc).__name__}: {exc}"
            break
        obs, _, _, _, info = stepper.step(action.ravel())
        obs["images"] = LazyImages(camera)
        held.update(grasped(info, task))
        if task == "lift":
            raised = raised + 1 if info["grasped"] and info["bottom_height_m"] >= .05 else 0
            longest = max(longest, raised)
            if raised and first is None:
                first = env.steps
            if raised >= HOLD_STEPS:
                info["reason"] = "success"
                break
        if frames is not None and env.steps % 5 == 0:
            frames.append(obs["images"]["front"])
    row = dict(reason="policy_error" if error else info["reason"], error=error, steps=env.steps,
               success=info["reason"] == "success", grasped_by=sorted(held),
               render_retries=camera.retries)
    if task == "lift":
        row["raised_step"] = first
        row["longest_hold_s"] = round(longest / env.config.control_hz, 2)
    if task == "pile":
        row.update(target=list(env.target), stack=info.get("stack"), levels=info.get("levels_correct", 0))
    if task in ("stack", "swap", "pile") and "object_centers_m" in info:
        row["centers_m"] = info["object_centers_m"]
    if getattr(policy, "expert", None) is not None:
        row["skills"] = list(policy.expert.log)
    if task == "sort" and "objects" in info:
        row["objects"] = json.loads(json.dumps(info["objects"], default=lambda x: np.asarray(x).tolist()))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--setup", required=True)
    p.add_argument("--policy", choices=POLICIES, required=True)
    p.add_argument("--task", choices=ENVS, required=True)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--seed-start", type=int, default=9700000)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--video", type=Path, help="Write the front view of the first episode")
    p.add_argument("--cubes", type=int, default=4, help="Stack height for the pile task")
    p.add_argument("--motor", action="store_true", help="Learned TA motor response")
    args = p.parse_args()
    if args.policy.startswith("lift") and args.task == "sort":
        p.error("The home CPU controller supports Lift and Stack")
    if args.task in ("swap", "pile") and args.policy != "luca":
        p.error("Only the scripted policy implements Swap and Pile")
    cv2.setNumThreads(1)
    kind, preset = ENVS[args.task]
    cfg = compose_run(preset, ["setup=" + args.setup,
                               f"cubes={args.cubes}" if args.task == "pile" else f"max_steps={STEPS}"])
    done = set()
    if args.output.exists():
        done = {json.loads(line)["seed"] for line in args.output.read_text().splitlines()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp, args.output.open("a") as out:
        profile = Path(tmp) / "station.npz"
        export_profile(cfg, "stack" if args.task in ("swap", "pile") else args.task, profile)
        env = kind(cfg)
        policy = make_policy(args.policy, args.task, profile, lambda: env.steps / env.config.control_hz)
        for index, seed in enumerate(range(args.seed_start, args.seed_start + args.seeds)):
            if seed in done:
                continue
            frames = [] if args.video and index == 0 else None
            log, began = io.StringIO(), time.monotonic()
            with contextlib.redirect_stdout(log):
                row = episode(env, args.task, policy, seed, frames, args.motor)
            row = dict(setup=args.setup, policy=args.policy, task=args.task, seed=seed, motor=args.motor, **row,
                       seconds=round(time.monotonic() - began, 1), log=log.getvalue()[-1500:])
            print(json.dumps(row), file=out, flush=True)
            print(args.setup, args.policy, args.task, seed, row["reason"], row["steps"], row.get("raised_step"),
                  row["grasped_by"], row["error"] or "", f"{row['seconds']}s", flush=True)
            if frames:
                writer = cv2.VideoWriter(str(args.video), cv2.VideoWriter_fourcc(*"mp4v"), 12, (640, 480))
                for frame in frames:
                    writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                writer.release()
        env.close()


if __name__ == "__main__":
    main()
