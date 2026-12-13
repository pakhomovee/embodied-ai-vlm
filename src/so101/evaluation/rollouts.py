"""Seeded closed-loop evaluation using the console policy path."""
from collections import Counter
from contextlib import ExitStack
from pathlib import Path


def composed_config(task, overrides=()):
    from so101.config import compose_run

    names = {"lift": "lift_hold_env", "stack": "stack_env"}
    if task not in names:
        raise ValueError(f"Unknown training task {task}")
    return compose_run(names[task], overrides)


def make_env(task, overrides=()):
    config = composed_config(task, overrides)
    if task == "lift":
        from so101.simulator.lift_env import LiftEnv
        return LiftEnv(config)
    if task == "stack":
        from so101.simulator.stack_env import StackEnv
        return StackEnv(config)
    raise ValueError(f"Unknown training task {task}")


def seed_sequence(start, count, exclude=()):
    excluded = set(exclude)
    seeds = []
    while len(seeds) < count:
        if start not in excluded:
            seeds.append(start)
        start += 1
    return seeds


def episode_metrics(env, seed, info, reward, terminated, pickup, interrupts, artifacts=None):
    from so101.simulator.pickup import PICKUP_DEADLINE_STEPS

    physics_hz = env.station.scene.physics_hz
    result = {"seed": seed, "reason": info["reason"], "steps": info["step"], **(artifacts or {})}
    for name in ("first_contact", "first_grasp", "first_pickup"):
        tick = getattr(pickup, f"{name}_tick")
        result[f"{name}_s"] = None if tick is None else tick / physics_hz
    first_pickup = pickup.first_pickup_tick
    result.update(pickup_by_300=first_pickup is not None and first_pickup <= PICKUP_DEADLINE_STEPS * env.substeps,
                  pickup_by_225=first_pickup is not None and first_pickup <= 225 * env.substeps,
                  peak_red_height_m=pickup.peak_red_height_m)
    if env.task == "lift":
        first = info.get("first_crossing_tick", info["physics_ticks"] if terminated and reward else None)
        result.update(first_crossing_s=None if first is None else first / physics_hz,
                      height_success_by_300=first is not None and first <= 300 * env.substeps,
                      bottom_height_m=info["bottom_height_m"],
                      longest_hold_s=info.get("longest_hold_ticks", 0) / physics_hz,
                      hold_interruptions=dict(interrupts))
    else:
        result.update(center_offset_m=info["center_offset_m"],
                      stable_s=info["stable_ticks"] / physics_hz,
                      pre_pickup_green_displacement_m=pickup.green_displacement_m)
    return result


def _evaluate_serial(policy, seeds, env_overrides, record_dir, record_seeds, video_dir):
    from so101.data.recording import EpisodeRecorder
    from so101.simulator.pickup import PickupTracker

    env = make_env(policy.task, env_overrides)
    episodes = []
    try:
        for seed in seeds:
            obs, reset = env.reset(seed=seed)
            policy.history.targets.validate_drive(env.drives["right"])
            policy.reset()
            initial, _ = env.measure()
            pickup = env.pickup if policy.task == "stack" else PickupTracker(env.station.scene.physics_hz, initial)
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
            episodes.append(episode_metrics(env, seed, info, reward, terminated, pickup, interrupts, artifacts))
    finally:
        env.close()
    return episodes


def evaluate(policy, seeds, env_overrides=(), record_dir=None, record_seeds=(), *, video_dir=None, workers=1):
    from omegaconf import OmegaConf

    if workers < 1:
        raise ValueError("Evaluation workers must be positive")
    environment = OmegaConf.to_container(composed_config(policy.task, env_overrides), resolve=True)
    record_seeds = set(record_seeds)
    recorded = [seed for seed in seeds if seed in record_seeds and (record_dir is not None or video_dir is not None)]
    recorded_seeds = set(recorded)
    plain = [seed for seed in seeds if seed not in recorded_seeds]
    episodes = []
    if plain and workers > 1:
        from so101.evaluation.parallel import evaluate_parallel

        episodes.extend(evaluate_parallel(policy, plain, env_overrides, workers))
    elif plain:
        episodes.extend(_evaluate_serial(policy, plain, env_overrides, None, set(), None))
    if recorded:
        episodes.extend(_evaluate_serial(policy, recorded, env_overrides, record_dir, record_seeds, video_dir))
    by_seed = {episode["seed"]: episode for episode in episodes}
    episodes = [by_seed[seed] for seed in seeds]
    successes = sum(episode["reason"] == "success" for episode in episodes)
    total = len(episodes)
    rate = successes / total
    z = 1.96
    denominator = 1 + z**2 / total
    center = (rate + z**2 / (2 * total)) / denominator
    radius = z * (rate * (1 - rate) / total + z**2 / (4 * total**2))**0.5 / denominator
    summary = {"task": policy.task, "environment": environment,
               "inference_batch_size": workers if plain else 1, "serial_recorded_seeds": recorded,
               "total": total, "successes": successes, "success_rate": rate,
               "contact_rate": sum(row["first_contact_s"] is not None for row in episodes) / total,
               "grasp_rate": sum(row["first_grasp_s"] is not None for row in episodes) / total,
               "pickup_rate": sum(row["first_pickup_s"] is not None for row in episodes) / total,
               "pickup_rate_by_300": sum(row["pickup_by_300"] for row in episodes) / total,
               "pickup_rate_by_225": sum(row["pickup_by_225"] for row in episodes) / total,
               "wilson_95": [max(0.0, center - radius), min(1.0, center + radius)], "episodes": episodes}
    if policy.task == "lift":
        summary["hold_1s_rate"] = sum(row["longest_hold_s"] >= 1 for row in episodes) / total
        summary["height_success_rate_by_300"] = sum(row["height_success_by_300"] for row in episodes) / total
    return summary
