"""Verify BC command histories and regenerate mismatched simulation episodes."""
from dataclasses import replace
from math import ceil

import numpy as np
from omegaconf import OmegaConf

from so101.policy.observation import resize_views
from so101.simulator.pickup import PICKUP_DWELL_S
from .recording import LIFT_DEMO_STEP_LIMIT, sampled_poses


def executable(demo, targets):
    previous = demo.states[0]
    for action in demo.actions:
        if not np.array_equal(targets.command(targets.label(action), previous), action):
            return False
        previous = action
    return True


def pickup_prefix(demo, max_steps):
    """Include the action containing the first physics-confirmed pickup."""
    tick = demo.metadata.get("first_pickup_tick")
    if tick is None:
        return None
    cfg = demo.metadata["config"]
    hz = cfg["control_hz"]
    physics = cfg["setup"]["scene"]["physics_hz"]
    substeps, remainder = divmod(physics, hz)
    grasp = demo.metadata["pickup_grasp_tick"]
    if (remainder or substeps < 1 or not 1 <= grasp <= tick or
            tick - grasp + 1 < ceil(PICKUP_DWELL_S * physics) or tick > len(demo.actions) * substeps):
        raise ValueError(f"Invalid pickup timing in {demo.directory}")
    count = (tick + substeps - 1) // substeps
    if count > max_steps:
        return None
    start = max(0, (grasp - 1) // substeps - ceil(PICKUP_DWELL_S * hz))
    return replace(demo, states=demo.states[:count], actions=demo.actions[:count], pickup_phase_start=start)


def replay_demo(demo, targets, pickup_limit, size=None, destination=None):
    """Verify physics, rendering new frames only when adapting a training episode.

    With targets=None audit the original sequence without changing commands or frames.
    """
    from so101.simulator.lift_env import LiftEnv
    from so101.simulator.stack_env import StackEnv

    cfg = OmegaConf.create(demo.metadata["config"])
    lift = demo.metadata["task"] == "lift"
    env = (LiftEnv if lift else StackEnv)(cfg)
    # Allow the final target to settle for up to one second within the collection horizon.
    extra = cfg.control_hz if targets is not None else 0
    limit = min(cfg.max_steps, len(demo.actions) + extra)
    if pickup_limit is not None:
        limit = min(limit, pickup_limit)
    if lift:
        limit = min(limit, LIFT_DEMO_STEP_LIMIT)

    def simulate(render):
        env.capture_images = render
        obs, reset = env.reset(seed=demo.seed)
        if sampled_poses(reset["spawn"]) != sampled_poses(demo.metadata["reset"]["spawn"]):
            raise ValueError(f"Reset differs from {demo.directory}")
        if targets is not None:
            targets.validate_drive(env.drives["right"])
        previous = obs["state"]["right_arm"]
        frames, states, actions = [], [], []
        for i in range(limit):
            requested = demo.actions[min(i, len(demo.actions) - 1)]
            action = targets.demonstration(requested, previous) if targets is not None else requested
            if render:
                frames.append(resize_views(obs["images"], size))
            states.append(obs["state"]["right_arm"])
            obs, _, terminated, truncated, info = env.step(action)
            previous = np.asarray(info["applied_action"], dtype=np.float32)
            actions.append(previous)
            if pickup_limit is not None:
                success = info["first_pickup_tick"] is not None
            else:
                success = info["reason"] == "success"
            if success:
                meta = dict(demo.metadata)
                if not lift:
                    meta.update(first_pickup_tick=env.pickup.first_pickup_tick,
                                pickup_grasp_tick=env.pickup.grasp_start_tick)
                if targets is None:
                    return replace(demo, metadata=meta), None
                meta.update(steps=len(actions), frames=len(actions) + 1)
                return replace(demo, states=np.stack(states), actions=np.stack(actions), metadata=meta,
                               videos=None, diagnostics=None, replay_frames=destination), frames
            if terminated or truncated:
                break
        return None, None

    try:
        checked, _ = simulate(False)
        if checked is None or targets is None:
            return checked
        result, frames = simulate(True)
        if (result is None or not np.array_equal(result.actions, checked.actions)
                or not np.allclose(result.states, checked.states, atol=1e-4, rtol=0)):
            raise ValueError(f"Replay changed during RGB capture for {demo.directory}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destination, rgb=np.stack(frames), states=result.states, actions=result.actions)
        return result
    finally:
        env.close()


def prepare_split(demos, entries, targets, pickup_limit, size, output, include_corrections=True):
    """Filter after seed assignment. Keep excluded parents in the evaluation manifest."""
    kept = []
    for index, demo in enumerate(demos, 1):
        entry = entries[demo.directory.name]
        if demo.metadata.get("prepared"):
            entry["source_digest"] = demo.metadata["source_digest"]
            entry["criterion"] = demo.metadata["criterion"]
            entry["alignment"] = "prepared"
            entry["steps"] = demo.metadata["original_steps"]
            reason = demo.metadata.get("excluded_reason")
            if not include_corrections and (demo.metadata.get("recovery") or {}).get("kind") == "corrected":
                reason = "generated_continuation"
            if reason:
                entry.update(used_steps=0, excluded_reason=reason)
                continue
            if not executable(demo, targets):
                raise ValueError(f"Command limits cannot reproduce LeRobot trajectory {demo.directory}")
            if pickup_limit is not None:
                demo = pickup_prefix(demo, pickup_limit)
                if demo is None:
                    entry.update(used_steps=0, excluded_reason="no_verified_pickup")
                    continue
                entry.update(pickup_prefix_steps=len(demo.actions), pickup_phase_start=demo.pickup_phase_start)
            entry.update(used_steps=len(demo.actions), first_pickup_tick=demo.metadata["first_pickup_tick"])
            kept.append(demo)
            continue
        if index == 1 or index % 5 == 0:
            print(f"Checking {entry['split']} episode {index}/{len(demos)}", flush=True)
        current = demo.metadata.get("format_version", 1) >= 2 and executable(demo, targets)
        entry["alignment"] = "recorded" if current else "replayed"
        if not current:
            path = output / "replays" / f"{demo.directory.name}.npz"
            demo = replay_demo(demo, targets, pickup_limit, size, path)
        if pickup_limit is not None:
            if demo is not None:
                demo = pickup_prefix(demo, pickup_limit)
            entry["pickup_prefix_steps"] = len(demo.actions) if demo else 0
            entry["pickup_phase_start"] = demo.pickup_phase_start if demo else None
            entry["first_pickup_tick"] = demo.metadata["first_pickup_tick"] if demo else None
        entry["used_steps"] = len(demo.actions) if demo else 0
        if demo is None:
            entry["excluded_reason"] = "no_verified_pickup" if pickup_limit else "replay_failed"
            continue
        if not executable(demo, targets):
            raise ValueError(f"BC labels cannot reproduce {demo.directory}")
        if demo.replay_frames is not None:
            entry["replay"] = str(demo.replay_frames.relative_to(output))
        kept.append(demo)
    return kept
