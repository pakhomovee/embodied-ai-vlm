"""Seeded closed-loop evaluation using the console policy path."""
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np


def make_env(task, overrides=()):
    from so101.config import compose_run

    if task == "lift":
        from so101.simulator.lift_env import LiftEnv
        return LiftEnv(compose_run("lift_hold_env", overrides))
    if task == "stack":
        from so101.simulator.stack_env import StackEnv
        return StackEnv(compose_run("stack_env", overrides))
    raise ValueError(f"Unknown training task {task}")


def seed_sequence(start, count, exclude=()):
    excluded = set(exclude)
    seeds = []
    while len(seeds) < count:
        if start not in excluded:
            seeds.append(start)
        start += 1
    return seeds


def evaluate(policy, seeds, env_overrides=(), record_dir=None, record_seeds=(), *, video_dir=None,
             prefixes=None, handoff=None, decision_frames=False):
    from omegaconf import OmegaConf

    from so101.data.recording import EpisodeRecorder
    from so101.simulator.pickup import PICKUP_DEADLINE_STEPS, PickupTracker

    if decision_frames:
        from copy import copy
        from so101.policy.observation import ObservationHistory

        if (policy.execute != policy.history.stride or policy.ensemble or handoff or
                record_dir is not None or video_dir is not None):
            raise ValueError("Decision-only rendering requires matching stride and execution without recording")
        policy = copy(policy)
        policy.history = ObservationHistory(policy.history.targets, policy.history.size, 1)
    env = make_env(policy.task, env_overrides)
    environment = OmegaConf.to_container(env.config, resolve=True)
    episodes = []
    skipped = []
    latencies = []
    record_seeds = set(record_seeds)
    try:
        for seed in seeds:
            env.capture_images = True
            obs, reset = env.reset(seed=seed)
            policy.history.targets.validate_drive(env.drives["right"])
            policy.reset()
            initial, _ = env.measure()
            physics_hz = env.station.scene.physics_hz
            pickup = env.pickup if policy.task == "stack" else PickupTracker(physics_hz, initial)
            observe_tick = None if policy.task == "stack" else pickup.observe
            home = obs["state"]["right_arm"].copy()
            if handoff:
                # Only a live, verified event permits transfer. A recorded step can differ across hosts.
                for expert in prefixes[seed].actions:
                    policy.observe_expert(obs, expert)
                    obs, _, _, _, info = env.step(expert, observe_tick=observe_tick)
                    if env.done:
                        break
                    if ((handoff == "grasp" and info["grasped"]) or
                            (handoff == "pickup" and pickup.first_pickup_tick and info["grasped"]) or
                            (handoff == "height" and info["grasped"] and info["bottom_height_m"] >= .05)):
                        break
                else:
                    skipped.append(seed)
                    continue
                if env.done:
                    skipped.append(seed)
                    continue
            start_step = env.steps
            commands, gaps = [], []
            clipped = losses = 0
            previous_grasp = info["grasped"] if handoff else False
            supported = released = lost_before_support = False
            first_motion = min_offset = None
            longest_stable = 0
            interrupts = Counter()
            artifacts = {}
            with ExitStack() as cleanup:
                recorder = capture = None
                if seed in record_seeds and record_dir is not None:
                    recorder = EpisodeRecorder(record_dir, env, "policy", reset)
                    recorder.meta["execution"] = policy.execution
                    cleanup.callback(recorder.close)
                if seed in record_seeds and video_dir is not None:
                    from .video import overview_video

                    video_path = Path(video_dir) / f"{env.task}-{seed}.mp4"
                    capture = cleanup.enter_context(overview_video(env, seed, video_path))
                    capture(obs, initial)
                    artifacts["video"] = str(video_path)
                while not env.done:
                    start = perf_counter()
                    if decision_frames and policy.pending:
                        policy.proposal = policy.pending.popleft()
                        action = policy.history.command(policy.proposal)
                    else:
                        action = policy.get_actions(obs)
                    env.capture_images = not decision_frames or not policy.pending
                    latencies.append(1000 * (perf_counter() - start))
                    adapter = policy.history.targets
                    raw = adapter.lower + adapter.span * (policy.proposal + 1) / 2
                    clipped += int(np.any(abs(raw - action) > 1e-5))
                    commands.append(action)
                    gaps.append(abs(float(action[-1] - obs["state"]["right_arm"][-1])))
                    next_obs, reward, terminated, truncated, info = env.step(action, observe_tick=observe_tick)
                    if first_motion is None and np.max(abs(next_obs["state"]["right_arm"][:5] - home[:5])) > 3:
                        first_motion = info["step"] / env.config.control_hz
                    if previous_grasp and not info["grasped"]:
                        losses += 1
                    previous_grasp = info["grasped"]
                    if policy.task == "stack" and pickup.first_pickup_tick is not None:
                        supported |= bool(info["red_supported_by_green"])
                        released |= bool(info["released"] and info["red_supported_by_green"])
                        lost_before_support |= not supported and not previous_grasp
                        longest_stable = max(longest_stable, info["stable_ticks"])
                        if previous_grasp:
                            min_offset = min(info["center_offset_m"], min_offset if min_offset is not None else np.inf)
                    if recorder is not None:
                        recorder.transition(obs, reward, terminated, truncated, {
                            **info, "proposal": raw.tolist(),
                            "chunk_normalized": None if policy.chunk is None else policy.chunk.tolist()})
                    obs = next_obs
                    if capture is not None:
                        capture(obs, info)
                    interrupts.update(info.get("hold_interruptions", ()))
                if recorder is not None:
                    artifacts["recording"] = str(recorder.finish(obs, info["reason"]))
            result = {"seed": seed, "reason": info["reason"], "steps": info["step"], **artifacts}
            jitter = np.diff(np.asarray(commands), n=2, axis=0)
            result.update(first_motion_s=first_motion, stalled=first_motion is None,
                          clip_rate=clipped / len(commands), grip_losses=losses,
                          grip_gap_pp=float(np.mean(gaps)), handoff_step=start_step,
                          jitter=float(np.mean(abs(jitter) / adapter.slew)) if jitter.size else 0.)
            for name in ("first_contact", "first_grasp", "first_pickup"):
                tick = getattr(pickup, f"{name}_tick")
                result[f"{name}_s"] = None if tick is None else tick / physics_hz
            first_pickup = pickup.first_pickup_tick
            result.update(pickup_by_300=first_pickup is not None and first_pickup <= PICKUP_DEADLINE_STEPS * env.substeps,
                          pickup_by_225=first_pickup is not None and first_pickup <= 225 * env.substeps,
                          peak_red_height_m=pickup.peak_red_height_m)
            if policy.task == "lift":
                first = info.get("first_crossing_tick", info["physics_ticks"] if terminated and reward else None)
                result.update(first_crossing_s=None if first is None else first / env.station.scene.physics_hz,
                              height_success_by_300=first is not None and first <= 300 * env.substeps,
                              bottom_height_m=info["bottom_height_m"],
                              longest_hold_s=info.get("longest_hold_ticks", 0) / env.station.scene.physics_hz,
                              hold_interruptions=dict(interrupts))
            else:
                result.update(center_offset_m=info["center_offset_m"],
                              min_carry_offset_m=min_offset, supported=supported, supported_release=released,
                              lost_before_support=lost_before_support, longest_stable_s=longest_stable / physics_hz,
                              stable_s=info["stable_ticks"] / physics_hz,
                              pre_pickup_green_displacement_m=pickup.green_displacement_m)
            episodes.append(result)
    finally:
        env.close()
    successes = sum(episode["reason"] == "success" for episode in episodes)
    total = len(episodes)
    if not total:
        raise ValueError(f"No eligible rollouts, skipped seeds {skipped}")
    rate = successes / total
    z = 1.96
    denominator = 1 + z**2 / total
    center = (rate + z**2 / (2 * total)) / denominator
    radius = z * (rate * (1 - rate) / total + z**2 / (4 * total**2))**0.5 / denominator
    summary = {"task": policy.task, "environment": environment,
               "total": total, "successes": successes, "success_rate": rate,
               "contact_rate": sum(row["first_contact_s"] is not None for row in episodes) / total,
               "grasp_rate": sum(row["first_grasp_s"] is not None for row in episodes) / total,
               "pickup_rate": sum(row["first_pickup_s"] is not None for row in episodes) / total,
               "pickup_rate_by_300": sum(row["pickup_by_300"] for row in episodes) / total,
               "pickup_rate_by_225": sum(row["pickup_by_225"] for row in episodes) / total,
               "wilson_95": [max(0.0, center - radius), min(1.0, center + radius)], "episodes": episodes}
    summary.update(execution=policy.execution, autonomous=handoff is None, handoff=handoff, skipped_seeds=skipped,
                   outcomes=dict(Counter(row["reason"] for row in episodes)),
                   latency_ms_p50=float(np.median(latencies)), latency_ms_p95=float(np.percentile(latencies, 95)))
    for key in ("clip_rate", "grip_gap_pp", "grip_losses", "jitter", "stalled"):
        summary[key] = float(np.mean([row[key] for row in episodes]))
    grasps = [r for r in episodes if r["first_grasp_s"] is not None]
    pickups = [r for r in episodes if r["first_pickup_s"] is not None]
    summary["pickup_given_grasp"] = len(pickups) / len(grasps) if grasps else None
    if policy.task == "lift":
        summary["height_success_rate_by_300"] = sum(row["height_success_by_300"] for row in episodes) / total
        heights = [r for r in episodes if r["first_crossing_s"] is not None]
        summary["hold_given_height"] = successes / len(heights) if heights else None
        summary["mean_hold_s"] = float(np.mean([r["longest_hold_s"] for r in episodes]))
    else:
        summary["placement_given_pickup"] = (sum(r["reason"] == "success" for r in pickups)
                                              / len(pickups) if pickups else None)
        summary["retention_given_pickup"] = (sum(not r["lost_before_support"] for r in pickups)
                                              / len(pickups) if pickups else None)
        summary["supported_release_rate"] = sum(r["supported_release"] for r in episodes) / total
        summary["mean_stable_s"] = float(np.mean([r["longest_stable_s"] for r in episodes]))
    return summary
