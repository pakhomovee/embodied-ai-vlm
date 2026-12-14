"""Replay student commands in an independent Lift simulation to query the teacher."""
import numpy as np

from so101.actuator.targets import JointTargets
from so101.evaluation.rollouts import make_env
from .lift import LiftExpert


def branch_state(env):
    """Check replay before labeling. These values never enter the actor."""
    arm, cube = env.world.right, env.cubes["red"]
    pose = cube.pose
    anchor = env.hold_anchor if env.hold_anchor is not None else np.zeros(3)
    return np.concatenate((arm.qpos, arm.qvel, pose.p, pose.q, cube.body.linear_velocity,
                           cube.body.angular_velocity, env.hold_motion, anchor,
                           [env.physics_ticks, env.hold_ticks, env.grasp(env.contacts())[1]]))


def teacher_chunk(env, expert, previous, horizon):
    """Follow a single closed-loop continuation, padding only beyond termination."""
    expert.reset(resume_motion=True)
    actions = np.zeros((horizon, 6 * len(env.arms)), dtype=np.float32)
    mask = np.zeros(horizon, dtype=bool)
    for i in range(horizon):
        requested = expert.act(env, previous)
        _, _, _, _, info = env.step(requested)
        previous = np.asarray(info["applied_action"], dtype=np.float32)
        if not np.array_equal(requested, previous):
            raise RuntimeError("Teacher target changed at the simulator drive")
        actions[i] = np.concatenate([expert.targets.label(row) for row in previous.reshape(-1, 6)])
        mask[i] = True
        if env.done:
            break
    return actions, mask


def label_episode(seed, commands, steps, states, horizon, targets, overrides):
    """Reset for every sampled boundary, preserving contact and scorer history."""
    env = make_env("lift", overrides)
    env.capture_images = False
    expert = LiftExpert(JointTargets(**targets))
    chunks, masks = [], []
    try:
        for step, state in zip(steps, states, strict=True):
            obs, _ = env.reset(seed=seed)
            previous = obs["state"]["right_arm"]
            for command in commands[:step]:
                _, _, _, _, info = env.step(command)
                previous = np.asarray(info["applied_action"], dtype=np.float32)
            if env.done or env.steps != step or not np.array_equal(branch_state(env), state):
                raise RuntimeError(f"Student replay diverged at seed {seed}, step {step}")
            actions, mask = teacher_chunk(env, expert, previous, horizon)
            chunks.append(actions)
            masks.append(mask)
        return np.stack(chunks), np.stack(masks)
    finally:
        env.close()


def recovery_windows(env, expert, previous, model, per_phase):
    """Sample later decisions from one successful recovery after the final query.

    Take over only once student collection has ended. Record pre-command frames
    and group windows by the phase of their first issued command.
    """
    from so101.policy.observation import resize_views, stack_input

    expert.reset(resume_motion=True)
    targets = expert.targets
    horizon, stride, execute = (model[key] for key in ("horizon", "history_stride", "execute"))
    size = (model["width"], model["height"])
    labels, frames, candidates = [], {}, {}
    while not env.done:
        t = len(labels)
        if t % execute == 0 or (t + stride) % execute == 0:
            env.capture_images = True
            obs = env.observe()
            frames[t] = resize_views(obs["images"], size), obs["state"]["right_arm"]
            env.capture_images = False
        command = expert.act(env, previous)
        if t >= stride and t % execute == 0:
            candidates.setdefault(expert.phase, []).append((t, previous))
        _, _, _, _, info = env.step(command)
        previous = np.asarray(info["applied_action"], dtype=np.float32)
        labels.append(targets.label(previous))
    windows = []
    if info["reason"] == "success":
        for phase, starts in candidates.items():
            # Include the last decision in a short phase (especially closure).
            indices = np.linspace(len(starts)-1, 0, min(per_phase, len(starts)), dtype=int)
            for i in reversed(indices):
                t, prev = starts[i]
                inputs = stack_input(frames[t-stride], frames[t], prev, targets)
                valid = labels[t:t+horizon]
                actions = np.zeros((horizon, 6), dtype=np.float32)
                actions[:len(valid)] = valid
                windows.append((t, phase, inputs, actions, np.arange(horizon) < len(valid)))
    return windows, info["reason"]
