"""Replay student commands in an independent simulation to query the teacher."""
from copy import deepcopy
from hashlib import blake2b

import numpy as np

from so101.actuator.targets import JointTargets
from so101.evaluation.rollouts import make_env

from .lift import LiftExpert
from .placement import SortExpert, StackExpert

EXPERTS = {"lift": LiftExpert, "stack": StackExpert, "sort": SortExpert}


def arm_phases(expert, arms):
    """One phase per arm, always in simulator action order."""
    if isinstance(expert, LiftExpert):
        return (expert.phase,)
    phases = expert.phases
    return tuple(phases[side] for side in arms)


def _placement_state(env):
    parts = [[env.physics_ticks, env.stable_ticks]]
    for side in env.arms:
        arm = env.drives[side].arm
        parts.extend((arm.qpos, arm.qvel))
    for role, cube in env.cubes.items():
        parts.extend((cube.pose.p, cube.pose.q, cube.body.linear_velocity, cube.body.angular_velocity))
        for side in env.arms:
            parts.append([env.grasp(env.contacts(cube), side)[1]])
            if env.task == "sort":
                key = side, role
                parts.append([role in env.carried[side], key in env.pickups])
                parts.append(env.pickups.get(key, (0., 0.)))
    if env.task == "stack":
        parts.append([env.had_grasp])
    return np.concatenate(parts)


def _physical_state(env):
    """Check replay before labeling. These values never enter the actor."""
    if env.task != "lift":
        return _placement_state(env)
    arm, cube = env.world.right, env.cubes["red"]
    pose = cube.pose
    # Two branches can share the oldest anchor while later candidate poses differ.
    starts = blake2b(env.hold_starts.tobytes(), digest_size=16).digest()
    return np.concatenate((arm.qpos, arm.qvel, pose.p, pose.q, cube.body.linear_velocity,
                           cube.body.angular_velocity, env.hold_motion, np.frombuffer(starts, dtype=np.uint8),
                           [env.physics_ticks, env.hold_ticks, env.grasp(env.contacts())[1]]))


def branch_state(env):
    state = _physical_state(env)
    if getattr(env, "pending_targets", None) is not None:
        return np.concatenate((state, env.pending_targets.ravel()))
    return state


def teacher_chunk(env, expert, previous, horizon, *, trace=False):
    """Follow a single closed-loop continuation, padding only beyond termination."""
    expert.reset(resume_motion=True)
    actions = np.zeros((horizon, 6 * len(env.arms)), dtype=np.float32)
    mask = np.zeros(horizon, dtype=bool)
    if trace:
        phases = np.full((horizon, len(env.arms)), "", dtype="<U12")
        close = np.zeros((horizon, len(env.arms)), dtype=bool)
    for i in range(horizon):
        requested = expert.act(env, previous)
        if trace:
            phases[i] = arm_phases(expert, env.arms)
            intents = expert.close_intents
            close[i] = [intents[side] for side in env.arms]
        _, _, _, _, info = env.step(requested)
        previous = np.asarray(info["applied_action"], dtype=np.float32)
        if not np.array_equal(requested, previous):
            raise RuntimeError("Teacher target changed at the simulator drive")
        actions[i] = np.concatenate([expert.targets.label(row) for row in previous.reshape(-1, 6)])
        mask[i] = True
        if env.done:
            break
    if trace:
        return actions, mask, phases, close
    return actions, mask


def _score_snapshot(env):
    """Copy just the task bookkeeping. Physics and contacts are always replayed."""
    if env.task == "lift":
        return {
            "hold_starts": env.hold_starts.copy(),
            "hold_motion": env.hold_motion.copy(),
            "hold_ticks": env.hold_ticks,
            "longest_hold_ticks": env.longest_hold_ticks,
            "first_crossing_tick": env.first_crossing_tick,
            "previous_cube_pose": env.previous_cube_pose,
        }
    if env.task == "stack":
        return {
            "stable_ticks": env.stable_ticks,
            "had_grasp": env.had_grasp,
            "pickup": deepcopy(env.pickup),
        }
    if env.task == "sort":
        return {
            "stable_ticks": env.stable_ticks,
            "carried": deepcopy(env.carried),
            "pickups": deepcopy(env.pickups),
        }
    raise ValueError(f"Unknown replay task {env.task}")


def _check_boundary(env, seed, step, state):
    if env.done or env.steps != step or not np.array_equal(branch_state(env), state):
        raise RuntimeError(f"Student replay diverged at seed {seed}, step {step}")


def _score_prefix(env, seed, commands, steps, states, candidates):
    """Run the scorer once on a verified, uninterrupted student trajectory."""
    env.reset(seed=seed)
    scores = {}
    wanted = set(candidates)
    for i, (step, state) in enumerate(zip(steps, states, strict=True)):
        if not 0 <= step <= len(commands):
            raise ValueError("Decision outside student prefix")
        while env.steps < step:
            command = commands[env.steps]
            info = env.step(command)[-1]
            if not np.array_equal(command, info["applied_action"]):
                raise RuntimeError(
                    f"Student command changed during replay at seed {seed}"
                )
        _check_boundary(env, seed, step, state)
        if i in wanted:
            scores[i] = _score_snapshot(env)
    return scores


def _replay_angles(env, commands):
    """Convert already applied targets once for all prefixes of this episode."""
    targets = np.asarray(commands, dtype=np.float32).reshape(-1, len(env.arms), 6)
    if env.pending_targets is not None and len(targets):
        initial = env.pending_targets.reshape(-1, len(env.arms), 6)
        targets = np.concatenate((initial, targets))[:len(targets)]
    angles = np.deg2rad(targets)
    for i, drive in enumerate(env.drives.values()):
        gap = drive.gripper_max - drive.gripper_min
        angles[:, i, 5] = drive.gripper_min + gap * targets[:, i, 5] / 100
    return angles.reshape(len(angles), 6 * len(env.arms))


def _replay_physics(env, commands, score, *, angles=None):
    """Repeat all drive and contact dynamics, skipping only read-only measurements."""
    scene = env.world.scene
    if angles is None:
        angles = _replay_angles(env, commands)
    setters = [joint.set_drive_target for drive in env.drives.values() for joint in drive.joints]
    for row in angles[:len(commands)]:
        for set_target, value in zip(setters, row, strict=True):
            set_target(value)
        for _ in range(env.substeps):
            scene.step()
    if env.pending_targets is not None and len(commands):
        queue = env.pending_targets
        count = min(len(queue), len(commands))
        queue[:-count] = queue[count:]
        queue[-count:] = np.asarray(commands[-count:], np.float32).reshape(count, -1)
    env.steps = len(commands)
    env.physics_ticks = len(commands) * env.substeps
    for name, value in score.items():
        if name == "hold_starts":
            # Lift's next tick appends to this buffer and prunes old anchors.
            env._starts[: len(value)] = value
            env.hold_starts = env._starts[: len(value)]
        else:
            setattr(env, name, value)


def label_episode(
    seed,
    commands,
    steps,
    states,
    horizon,
    targets,
    overrides,
    *,
    task="lift",
    trace=False,
    binary_gripper=False,
    candidates=None,
):
    """Label selected decision indices, or use exhaustive reference replay with None."""
    if candidates is not None:
        candidates = np.asarray(candidates)
        if (
            candidates.ndim != 1
            or not candidates.size
            or candidates.dtype.kind not in "iu"
            or candidates.min() < 0
            or candidates.max() >= len(steps)
            or np.any(candidates[1:] <= candidates[:-1])
        ):
            raise ValueError("Expected sorted unique decision indices")
    env = make_env(task, overrides)
    env.capture_images = False
    env.physics_only = candidates is not None
    expert = EXPERTS[task](JointTargets(**targets), binary_gripper=binary_gripper)
    rows = []
    try:
        if candidates is None:
            queries = zip(steps, states, strict=True)
            scores = None
        else:
            scores = _score_prefix(env, seed, commands, steps, states, candidates)
            queries = ((steps[i], states[i]) for i in candidates)
        for idx, (step, state) in enumerate(queries):
            if not 0 <= step <= len(commands):
                raise ValueError("Decision outside student prefix")
            obs, _ = env.reset(seed=seed)
            previous = np.concatenate([obs["state"][s + "_arm"] for s in env.arms])
            if scores is None:
                for command in commands[:step]:
                    _, _, _, _, info = env.step(command)
                    previous = np.asarray(info["applied_action"], dtype=np.float32)
            else:
                _replay_physics(env, commands[:step], scores[candidates[idx]])
                if step:
                    previous = commands[step - 1]
            _check_boundary(env, seed, step, state)
            rows.append(teacher_chunk(env, expert, previous, horizon, trace=trace))
        return tuple(np.stack(items) for items in zip(*rows, strict=True))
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
