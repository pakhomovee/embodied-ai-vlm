"""Seeded closed-loop evaluation using the console policy path."""
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np

from .placement import RelaxedPlacement, misplacements, placement_flags, placement_summary


def composed_config(task, overrides=()):
    from so101.config import compose_run

    names = {"lift": "lift_hold_env", "stack": "stack_env", "sort": "sort_env"}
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
    if task == "sort":
        from so101.simulator.sort_env import SortEnv
        return SortEnv(config)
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


class EpisodeDiagnostics:
    def __init__(self, env, home, adapter, previous_grasp=False):
        self.env, self.home, self.adapter = env, home, adapter
        self.start_step = env.steps
        self.previous_grasp = previous_grasp
        self.commands, self.gaps = [], []
        self.clipped = self.losses = self.longest_stable = 0
        self.supported = self.released = self.lost_before_support = False
        self.first_motion = self.min_offset = None
        self.placements = []

    def observe(self, raw, action, obs, next_obs, info, pickup):
        self.clipped += int(np.any(abs(raw - action) > 1e-5))
        self.commands.append(action)
        self.gaps.append(abs(float(action[-1] - obs["state"]["right_arm"][-1])))
        if self.first_motion is None and np.max(abs(next_obs["state"]["right_arm"][:5] - self.home[:5])) > 3:
            self.first_motion = info["step"] / self.env.config.control_hz
        if self.previous_grasp and not info["grasped"]:
            self.losses += 1
        self.previous_grasp = info["grasped"]
        if self.env.task == "stack" and pickup.first_pickup_tick is not None:
            if (info["step"] - 1) * self.env.substeps >= pickup.first_pickup_tick:
                self.placements.append(placement_flags(info, self.env.diagnostic_center_tolerance_m))
            self.supported |= bool(info["red_supported_by_green"])
            self.released |= bool(info["released"] and info["red_supported_by_green"])
            self.lost_before_support |= not self.supported and not self.previous_grasp
            self.longest_stable = max(self.longest_stable, info["stable_ticks"])
            if self.previous_grasp:
                self.min_offset = min(info["center_offset_m"], self.min_offset if self.min_offset is not None else np.inf)

    def metrics(self):
        jitter = np.diff(np.asarray(self.commands), n=2, axis=0)
        result = dict(first_motion_s=self.first_motion, stalled=self.first_motion is None,
                      clip_rate=self.clipped / len(self.commands), grip_losses=self.losses,
                      grip_gap_pp=float(np.mean(self.gaps)), handoff_step=self.start_step,
                      jitter=float(np.mean(abs(jitter) / self.adapter.slew)) if jitter.size else 0.)
        if self.env.task == "stack":
            off, off_released = misplacements(self.placements)
            result.update(off_center_support=bool(off), off_center_release=bool(off_released),
                          min_carry_offset_m=self.min_offset, supported=self.supported,
                          supported_release=self.released, lost_before_support=self.lost_before_support,
                          longest_stable_s=self.longest_stable / self.env.station.scene.physics_hz)
        return result


def _evaluate_serial(policy, seeds, env_overrides, record_dir, record_seeds, video_dir, prefixes, handoff):
    from so101.data.recording import EpisodeRecorder
    from so101.simulator.pickup import PickupTracker

    env = make_env(policy.task, env_overrides)
    episodes = []
    skipped = []
    latencies = []
    try:
        for seed in seeds:
            obs, reset = env.reset(seed=seed)
            adapter = policy.history.targets
            adapter.validate_drive(env.drives["right"])
            policy.reset()
            initial, _ = env.measure()
            pickup = env.pickup if policy.task == "stack" else PickupTracker(env.station.scene.physics_hz, initial)
            relaxed = RelaxedPlacement(env.required_ticks) if policy.task == "stack" else None
            observe_tick = relaxed.observe if relaxed else pickup.observe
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
            diagnostics = EpisodeDiagnostics(env, home, adapter, info["grasped"] if handoff else False)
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
                    action = policy.get_actions(obs)
                    latencies.append(1000 * (perf_counter() - start))
                    raw = adapter.lower + adapter.span * (policy.proposal + 1) / 2
                    next_obs, reward, terminated, truncated, info = env.step(action, observe_tick=observe_tick)
                    diagnostics.observe(raw, action, obs, next_obs, info, pickup)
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
            result = episode_metrics(env, seed, info, reward, terminated, pickup, interrupts, artifacts)
            if relaxed:
                result["relaxed_stack"] = relaxed.reached
            result.update(diagnostics.metrics())
            episodes.append(result)
    finally:
        env.close()
    return episodes, skipped, latencies


def evaluate(policy, seeds, env_overrides=(), record_dir=None, record_seeds=(), *, video_dir=None, workers=1,
             prefixes=None, handoff=None):
    from omegaconf import OmegaConf

    if workers < 1:
        raise ValueError("Evaluation workers must be positive")
    seeds = list(seeds)
    environment = OmegaConf.to_container(composed_config(policy.task, env_overrides), resolve=True)
    record_seeds = set(record_seeds)
    if record_dir is None and video_dir is None:
        record_seeds.clear()
    plain = [seed for seed in seeds if seed not in record_seeds]
    episodes = []
    serial_seeds = seeds
    if len(plain) > 1 and workers > 1 and handoff is None and policy.ensemble is None:
        from so101.evaluation.parallel import evaluate_parallel

        episodes.extend(evaluate_parallel(policy, plain, env_overrides, workers))
        serial_seeds = [seed for seed in seeds if seed in record_seeds]
    serial_only = not episodes
    skipped, latencies = [], []
    if serial_seeds:
        serial, skipped, latencies = _evaluate_serial(policy, serial_seeds, env_overrides, record_dir, record_seeds,
                                                       video_dir, prefixes, handoff)
        if episodes:
            by_seed = {episode["seed"]: episode for episode in episodes + serial}
            episodes = [by_seed[seed] for seed in seeds]
        else:
            episodes = serial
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
                   outcomes=dict(Counter(row["reason"] for row in episodes)))
    if serial_only:
        summary.update(latency_ms_p50=float(np.median(latencies)), latency_ms_p95=float(np.percentile(latencies, 95)))
    for key in ("clip_rate", "grip_gap_pp", "grip_losses", "jitter", "stalled"):
        summary[key] = float(np.mean([row[key] for row in episodes]))
    grasps = [r for r in episodes if r["first_grasp_s"] is not None]
    pickups = [r for r in episodes if r["first_pickup_s"] is not None]
    summary["pickup_given_grasp"] = len(pickups) / len(grasps) if grasps else None
    if policy.task == "lift":
        summary["hold_1s_rate"] = sum(row["longest_hold_s"] >= 1 for row in episodes) / total
        summary["height_success_rate_by_300"] = sum(row["height_success_by_300"] for row in episodes) / total
        heights = [r for r in episodes if r["first_crossing_s"] is not None]
        summary["hold_given_height"] = successes / len(heights) if heights else None
        summary["mean_hold_s"] = float(np.mean([r["longest_hold_s"] for r in episodes]))
    else:
        summary.update(placement_summary(episodes))
        summary["relaxed_stack_rate"] = sum(r["relaxed_stack"] for r in episodes) / total
        summary["placement_given_pickup"] = (sum(r["reason"] == "success" for r in pickups)
                                              / len(pickups) if pickups else None)
        summary["retention_given_pickup"] = (sum(not r["lost_before_support"] for r in pickups)
                                              / len(pickups) if pickups else None)
        summary["supported_release_rate"] = sum(r["supported_release"] for r in episodes) / total
        summary["mean_stable_s"] = float(np.mean([r["longest_stable_s"] for r in episodes]))
    return summary
