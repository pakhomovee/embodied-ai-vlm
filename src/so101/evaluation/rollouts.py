"""Seeded closed-loop evaluation using the console policy path."""
from collections import Counter
from contextlib import ExitStack
from pathlib import Path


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


def evaluate(policy, seeds, env_overrides=(), record_dir=None, record_seeds=(), *, video_dir=None):
    from omegaconf import OmegaConf

    from so101.data.recording import EpisodeRecorder
    from so101.simulator.pickup import PICKUP_DEADLINE_STEPS, PickupTracker

    env = make_env(policy.task, env_overrides)
    environment = OmegaConf.to_container(env.config, resolve=True)
    episodes = []
    record_seeds = set(record_seeds)
    try:
        for seed in seeds:
            obs, reset = env.reset(seed=seed)
            policy.history.targets.validate_drive(env.drives["right"])
            policy.reset()
            initial, _ = env.measure()
            physics_hz = env.station.scene.physics_hz
            pickup = env.pickup if policy.task == "stack" else PickupTracker(physics_hz, initial)
            observe_tick = None if policy.task == "stack" else pickup.observe
            interrupts = Counter()
            artifacts = {}
            with ExitStack() as cleanup:
                recorder = capture = None
                if seed in record_seeds and record_dir is not None:
                    recorder = EpisodeRecorder(record_dir, env, "policy", reset)
                    cleanup.callback(recorder.close)
                if seed in record_seeds and video_dir is not None:
                    from .video import overview_video

                    video_path = Path(video_dir) / f"{env.task}-{seed}.mp4"
                    capture = cleanup.enter_context(overview_video(env, seed, video_path))
                    capture(obs, initial)
                    artifacts["video"] = str(video_path)
                while not env.done:
                    action = policy.get_actions(obs)
                    next_obs, reward, terminated, truncated, info = env.step(action, observe_tick=observe_tick)
                    if recorder is not None:
                        recorder.transition(obs, reward, terminated, truncated, info)
                    obs = next_obs
                    if capture is not None:
                        capture(obs, info)
                    interrupts.update(info.get("hold_interruptions", ()))
                if recorder is not None:
                    artifacts["recording"] = str(recorder.finish(obs, info["reason"]))
            result = {"seed": seed, "reason": info["reason"], "steps": info["step"], **artifacts}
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
                              stable_s=info["stable_ticks"] / physics_hz,
                              pre_pickup_green_displacement_m=pickup.green_displacement_m)
            episodes.append(result)
    finally:
        env.close()
    successes = sum(episode["reason"] == "success" for episode in episodes)
    total = len(episodes)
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
    if policy.task == "lift":
        summary["height_success_rate_by_300"] = sum(row["height_success_by_300"] for row in episodes) / total
    return summary
