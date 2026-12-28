"""Run a trusted TA v2 policy file in the physical SO-101 simulator.

This program uses the TA controller's action method. It never opens followers,
camera devices or serial ports. Run from a checkout with python -m scripts.run_ta_policy.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from so101.actuator.ta import demo_degrees
from so101.simulator.aligned import PROFILE
from so101.simulator.motor_physics import make_physical_env, prepare_station

# The supplied console uses sibling imports, e.g. "from joint_units import ...".
CONSOLE = Path(__file__).resolve().parents[1] / "guidance/track1_robot_console/scripts"
sys.path.insert(0, str(CONSOLE))
from robot_console import Controller, RATE, TASK_RUN_SECONDS, TASKS  # noqa: E402


def reset_policy(controller, env):
    """Start an episode. Discard any queued commands, even for the same task."""
    if env.config.control_hz != RATE:
        raise ValueError(f"Expected {RATE} Hz control")
    if tuple(f"{s}_arm" for s in env.arms) != tuple(TASKS[env.task].homes):
        raise ValueError("Simulator and console disagree on arm order")
    controller.policy.reset(task_name=env.task, normalized=True)
    if controller.policy.match_stack_degrees:
        raise ValueError("This example requires native normalized observations")
    controller.scales = {
        f"{side}_arm": demo_degrees(np.ones(6), env.station.arm, side=side)
        for side in env.arms
    }
    if env.task in ("stack", "sort"):
        controller.policy.set_normalized_scales(controller.scales)


def command(controller, task, observation):
    """Return one absolute simulator target and whether console limits applied."""
    images = observation["images"]
    for role in TASKS[task].camera_roles:
        frame = images[role]
        if frame.shape != (480, 640, 3) or frame.dtype != np.uint8:
            raise ValueError(f"Expected a 480 x 640 RGB uint8 frame for {role}")
    state = {}
    for side, scale in controller.scales.items():
        measured = np.asarray(observation["state"][side])
        if measured.shape != (6,) or not np.isfinite(measured).all():
            raise ValueError(f"Expected six finite measurements for {side}")
        state[side] = (measured / scale).astype(np.float32)
    message = {
        "images": images,
        "state": state,
        "task": {"name": task, "prompt": TASKS[task].prompt},
    }
    # This owns both the adapter's action queue and the console's range checks.
    rows = controller.action(message, len(state))
    clipped = any(
        not np.array_equal(values.raw, values.limited)
        for values in controller.action_values.values()
    )
    return (rows * np.stack(list(controller.scales.values()))).ravel(), clipped


def start_episode(task, seed, episode, max_steps, *, visual_profile=None):
    if episode is None:
        env = make_physical_env(task)
        try:
            env.station.cameras.visual_profile = visual_profile
            env.config.max_steps = max_steps
            observation, _ = env.reset(seed=seed)
            return env, observation
        except BaseException:
            env.close()
            raise

    # Optional matched starts only. No future TA readings or commands enter control.
    from scripts import replay_ta_fixed as replay
    from scripts.benchmark_motor_tracking import STATION
    from scripts.replay_motor_response import recording, start_scene

    row = replay.cases(STATION).get((task, episode))
    if row is None:
        raise ValueError(f"No archived scene for {task} episode {episode}")
    data, ids = recording(task, episode)
    env = replay.replay_env(task, episode, STATION, wrist_fit=True)
    try:
        prepare_station(env)
        env.station.cameras.visual_profile = visual_profile
        env.config.max_steps = max_steps
        initial = demo_degrees(data["observation.state"][ids[0]], env.station.arm)
        start_scene(env, row, initial)
        env.capture_images = True
        return env, env.observe()
    except BaseException:
        env.close()
        raise


def run_episode(controller, task, *, seed=0, episode=None, max_steps=RATE * TASK_RUN_SECONDS,
                visual_profile=None):
    env, observation = start_episode(task, seed, episode, max_steps, visual_profile=visual_profile)
    try:
        reset_policy(controller, env)
        clips = 0
        while True:
            target, clipped = command(controller, task, observation)
            clips += int(clipped)
            observation, _, terminated, truncated, info = env.step(target)
            if terminated or truncated:
                return {
                    "task": task,
                    "episode": episode,
                    "seed": seed if episode is None else None,
                    "reason": info["reason"],
                    "commands": info["step"],
                    "physics_ticks": info["physics_ticks"],
                    "console_clipped_commands": clips,
                }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path, help="Trusted dummy_eval.py file")
    parser.add_argument("--task", choices=tuple(TASKS))
    parser.add_argument("--visual-profile", choices=[PROFILE], help="Use calibrated TA camera rendering")
    starts = parser.add_mutually_exclusive_group()
    starts.add_argument("--seed", type=int, help="Sample a scene (default seed 0)")
    starts.add_argument("--episode", type=int, help="Use a recorded initial scene")
    starts.add_argument("--validation", action="store_true", help="All 24 validation starts")
    parser.add_argument("--max-steps", type=int, default=RATE * TASK_RUN_SECONDS)
    args = parser.parse_args()
    if not args.policy.is_file() or args.max_steps <= 0:
        parser.error("Provide a policy file and a positive step limit")
    if args.validation:
        if args.task is not None:
            parser.error("--validation already includes all tasks")
        from scripts.benchmark_motor_tracking import episodes

        cases = episodes("val")
    else:
        cases = [(args.task or "lift", args.episode)]
    controller = Controller(arms={}, frames={}, submission=args.policy.resolve(), normalized=True)
    for task, episode in cases:
        result = run_episode(
            controller, task, seed=args.seed or 0, episode=episode, max_steps=args.max_steps,
            visual_profile=args.visual_profile,
        )
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
