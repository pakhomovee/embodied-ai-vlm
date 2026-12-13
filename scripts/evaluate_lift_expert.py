"""Evaluate the privileged Lift expert from reset or after a closed-loop student prefix."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
from statistics import median

import numpy as np
from omegaconf import OmegaConf

from so101.evaluation.rollouts import make_env
from so101.expert.lift import LiftExpert
from so101.simulator.pickup import PickupTracker


def rollout(env, expert, seed, student=None, prefix=0, force_release=False):
    env.capture_images = bool(prefix)
    observation, reset = env.reset(seed=seed)
    if student:
        student.reset()
    expert.reset()
    expert.targets.validate_drive(env.drives["right"])
    previous = observation["state"]["right_arm"]
    info, _ = env.measure()
    pickup = PickupTracker(env.station.scene.physics_hz, info)
    interrupts = Counter()
    start = env.cubes["red"].pose.p.copy()
    handoff = release_step = None
    lost_after_release = False
    while not env.done:
        if env.steps < prefix:
            command = student.get_actions(observation)
        else:
            if handoff is None:
                handoff = dict(step=env.steps, grasped=info["grasped"],
                               displacement_m=float(np.linalg.norm(env.cubes["red"].pose.p - start)))
            command = expert.act(env, previous)
            # Inject one actuator disturbance through normal command limits.
            if (force_release and release_step is None and expert.phase == "hold"
                    and info["grasped"] and info["bottom_height_m"] >= env.config.height_m):
                release_step = env.steps
            if release_step is not None and env.steps < release_step + 6:
                command = expert.targets.demonstration(np.r_[command[:5], 55], previous)
        env.capture_images = env.steps + 1 < prefix
        observation, reward, terminated, _, info = env.step(command, observe_tick=pickup.observe)
        previous = np.asarray(info["applied_action"], dtype=np.float32)
        if release_step is not None and not info["grasped"]:
            lost_after_release = True
        interrupts.update(info["hold_interruptions"])
    hz = env.station.scene.physics_hz
    first = info["first_crossing_tick"]
    row = dict(seed=seed, reason=info["reason"], steps=info["step"],
               first_grasp_s=pickup.first_grasp_tick / hz if pickup.first_grasp_tick else None,
               first_crossing_s=first / hz if first else None,
               height_success_by_300=first is not None and first <= 300 * env.substeps,
               longest_hold_s=info["longest_hold_ticks"] / hz, hold_interruptions=dict(interrupts))
    row.update(start_m=start.tolist(), down_face=reset["spawn"]["down_face"],
               yaw_rad=reset["spawn"]["yaw_rad"], specimen=reset["spawn"]["specimen"],
               handoff=handoff, release_step=release_step, lost_after_release=lost_after_release,
               retries=expert.retries, adjustments=expert.adjustments, phase=expert.phase)
    return row


def evaluate_batch(args, seeds):
    student = None
    if args.checkpoint:
        from so101.policy.actor import InferencePolicy, load_actor
        from so101.utils.device import pick_device

        device = pick_device()
        actor, checkpoint = load_actor(args.checkpoint, device)
        if checkpoint["task"] != "lift":
            raise ValueError("Expected a Lift checkpoint")
        student = InferencePolicy(actor, "lift", checkpoint["model"], checkpoint["targets"], device)
    expert = LiftExpert(student.history.targets if student else None)
    env = make_env("lift", args.env_override)
    try:
        return [rollout(env, expert, seed, student, args.prefix, args.force_release) for seed in seeds]
    finally:
        env.close()


def summarize(rows):
    n = len(rows)
    successes = [r for r in rows if r["reason"] == "success"]
    p = len(successes) / n
    z = 1.96
    center = (p + z*z / (2*n)) / (1 + z*z / n)
    radius = z * (p*(1-p)/n + z*z/(4*n*n))**.5 / (1 + z*z/n)
    return dict(total=n, successes=len(successes), success_rate=p,
                wilson_95=[max(0, center-radius), min(1, center+radius)],
                median_success_steps=median(r["steps"] for r in successes) if successes else None,
                grasps=sum(r["first_grasp_s"] is not None for r in rows),
                height_by_300=sum(r["height_success_by_300"] for r in rows),
                retried=sum(r["retries"] > 0 for r in rows),
                forced_releases=sum(r["release_step"] is not None for r in rows),
                lost_after_release=sum(r["lost_after_release"] for r in rows),
                recovered_after_release=sum(r["lost_after_release"] for r in successes),
                failed_seeds=[r["seed"] for r in rows if r["reason"] != "success"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-start", type=int, default=810000)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--env-override", action="append", default=[])
    parser.add_argument("--checkpoint", type=Path, help="Optional Lift student to run before takeover")
    parser.add_argument("--prefix", type=int, default=0, help="Number of student actions, charged to the deadline")
    parser.add_argument("--force-release", action="store_true",
                        help="Override grip for six actions on the first hold to test reacquisition")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.workers < 1 or args.episodes < 1 or args.seed_start < 0:
        parser.error("Expected positive workers and episodes and a nonnegative seed")
    env = make_env("lift", args.env_override)
    config = OmegaConf.to_container(env.config, resolve=True)
    if not env.required_ticks or env.config.control_hz != 30:
        parser.error("Expected a positive Lift hold and 30 Hz control")
    if not 0 <= args.prefix < env.config.max_steps or bool(args.checkpoint) != bool(args.prefix):
        parser.error("Use --checkpoint with a positive --prefix shorter than the episode")
    seeds = range(args.seed_start, args.seed_start + args.episodes)
    workers = min(args.workers, len(seeds))
    if workers == 1:
        rows = evaluate_batch(args, seeds)
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = [pool.submit(evaluate_batch, args, seeds[i::workers]) for i in range(workers)]
            rows = sorted((row for job in jobs for row in job.result()), key=lambda r: r["seed"])
    summary = summarize(rows)
    print(json.dumps(summary, indent=2))
    if args.output:
        report = dict(**summary, environment=config, episodes=rows, prefix=args.prefix, force_release=args.force_release,
                      checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
                      if args.checkpoint else None)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
