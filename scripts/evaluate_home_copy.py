"""Score the camera-driven Home Copy controller on random scenes, one JSON line per episode.

    python -m scripts.evaluate_home_copy --levels 4 --seeds 10 --output output/home-copy/4.jsonl

``--calibration-error`` gives the controller a slightly wrong station: each joint zero is off by up to
0.5 degrees and the phone camera by up to 2 mm sideways, drawn once per episode.
"""
import argparse
import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from so101.policy.scripted.home_copy import HomeCopyPolicy, home_kinematics
from so101.policy.scripted.home_robust import RobustHomeCopyPolicy
from so101.simulator.home_copy import phone_pose
from so101.simulator.home_copy_task import ARMS, HZ, HomeCopyTask

JOINT_DEG, CAMERA_MM = 0.5, 2.0


def episode(seed, levels, *, arm="refined", calibration_error=False, video=None, visuals=True,
            controller="luca", timed_cameras=False, condition="nominal", step_deg=None, hz=HZ, elbow_error=0.,
            contact_stress="none", supply_photo=None):
    stress = None
    if contact_stress != "none" or supply_photo:
        from scripts.home_copy_stress import ContactStress
        if condition == "nominal" or controller != "robust":
            raise ValueError("Use --controller robust --arm pilot --condition station or transfer")
        stress = ContactStress(seed, contact_stress, supply_photo)
    if condition == "nominal":
        task = HomeCopyTask(seed, levels, arm=arm, visuals=visuals, timed_cameras=timed_cameras, control_hz=hz)
        kin, saved, view = home_kinematics(task.sim), ARMS[arm], lambda obs: obs
    else:
        from scripts.home_copy_transfer import station_episode
        if arm != "pilot":
            raise ValueError("The home console fixtures need --arm pilot")
        task, kin, saved, view = station_episode(seed, levels, condition, visuals=visuals, timed_cameras=timed_cameras, hz=hz, stress=stress)
    if calibration_error:
        rng = np.random.default_rng([seed, 1])
        kin.offset_deg = kin.offset_deg + rng.uniform(-JOINT_DEG, JOINT_DEG, 5)
    if controller == "robust":
        if step_deg is None:
            step_deg = 1.5 if condition != "nominal" else 2.25
        policy = RobustHomeCopyPolicy(kin, wrist_mount=task.sim.wrist_mount, layout=saved, step_deg=step_deg)
    else:
        policy = HomeCopyPolicy(kin, wrist_mount=task.sim.wrist_mount)
        if condition != "nominal":
            policy.phone.k, policy.phone.pose = np.array(saved["phone_K"]), phone_pose(saved)
    if calibration_error:
        policy.phone.pose[:2, 3] += rng.uniform(-CAMERA_MM, CAMERA_MM, 2)
    if stress is not None:
        stress.attach(policy, task)
    writer = None
    if video:
        Path(video).parent.mkdir(parents=True, exist_ok=True)
        writer = cv.VideoWriter(str(video), cv.VideoWriter_fourcc(*"mp4v"), hz, (1280, 850))
    observation, longest, idle, error, info = task.observe(), 0.0, 0, None, task.score()
    previous, lead, step, violations = None, 0., 0., 0
    while task.reason is None:
        began = time.monotonic()
        try:
            served = view(observation)
            action = policy.act(served)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            break
        longest = max(longest, time.monotonic() - began)
        measured = served["state"][:5]
        if previous is None:
            previous = measured
        gap = float(np.max(abs(action[:5] - measured)))
        lead = max(lead, gap)
        violations += int(gap > 8.0)
        step = max(step, float(np.max(abs(action[:5] - previous))))
        previous = action[:5]
        # Deliberately perturb the actuator input, never the reading or the pose.
        command = action.copy()
        command[2] -= elbow_error
        observation, info = task.step(command)
        if writer and task.steps % 3 == 0:
            writer.write(cv.cvtColor(task.sim.render("overview"), cv.COLOR_RGB2BGR))
        idle = idle + 1 if policy.done else 0
        if idle > 2 * hz:
            break
    if writer:
        writer.release()
    return dict(hz=hz, elbow_error=elbow_error, over_lead_steps=violations, controller=controller, condition=condition, step_deg=step_deg, timed_cameras=timed_cameras, peak_lead_deg=round(lead, 3),
                peak_step_deg=round(step, 3), waiting_steps=getattr(policy, "holds", 0),
                seed=seed, levels=levels, arm=arm, calibration_error=calibration_error, success=task.reason == "success",
                reason=task.reason or ("error" if error else "controller stopped"), error=error, steps=task.steps,
                target=task.target, read=policy.report, stack=info["stack"], levels_correct=info["levels_correct"],
                longest_think_s=round(longest, 2), log=policy.log,
                stress=stress.summary() if stress is not None else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--levels", type=int, default=4, choices=range(1, 7))
    parser.add_argument("--arm", choices=ARMS, default="refined", help="simulated arm calibration")
    parser.add_argument("--controller", choices=("luca", "robust"), default="luca")
    parser.add_argument("--condition", choices=("nominal", "station", "transfer"), default="nominal")
    parser.add_argument("--step-deg", type=float, help="arm step bound for the robust controller")
    parser.add_argument("--hz", type=int, default=HZ, help="command rate, same physics and wall-time limit")
    parser.add_argument("--elbow-error", type=float, default=0., help="extra degrees of elbow target shortfall")
    parser.add_argument("--timed-cameras", action="store_true")
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", type=Path, help="film the first episode at 3x speed")
    parser.add_argument("--calibration-error", action="store_true")
    parser.add_argument("--contact-stress", choices=("none", "all", "grasp", "rotation", "friction"),
                        default="none", help="seeded, simulator-only contact perturbations")
    parser.add_argument("--supply-photo", type=Path, help="registered overhead photo of eight loose blocks")
    args = parser.parse_args()
    cv.setNumThreads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a") as out:
        for i, seed in enumerate(range(args.seed_start, args.seed_start + args.seeds)):
            row = episode(seed, args.levels, arm=args.arm, calibration_error=args.calibration_error,
                          controller=args.controller, timed_cameras=args.timed_cameras,
                          condition=args.condition, step_deg=args.step_deg, hz=args.hz, elbow_error=args.elbow_error,
                          contact_stress=args.contact_stress, supply_photo=args.supply_photo,
                          video=args.video if i == 0 else None)
            print(json.dumps(row), file=out, flush=True)
            print(seed, args.levels, args.arm, row["reason"], row["steps"], flush=True)


if __name__ == "__main__":
    main()
