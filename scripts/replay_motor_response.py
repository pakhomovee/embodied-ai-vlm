"""Replay the TA's absolute commands through a synchronous TA drive."""

import argparse

import numpy as np
import sapien

from scripts import replay_ta_fixed as replay
from so101.actuator.ta import demo_degrees
from so101.simulator.motor_driver import PROFILES, SimDriver
from so101.simulator.motor_physics import prepare_station


def recording(task, ep):
    data = replay.archive(task)
    ids = np.flatnonzero(data["episode_index"] == ep)
    if len(ids) < 2 or not np.array_equal(
        data["frame_index"][ids], np.arange(len(ids))
    ):
        raise ValueError(f"Non-contiguous recording {task} {ep}")
    return data, ids


def start_scene(env, row, initial):
    """Recreate only the archived initial conditions, with no trajectory argument."""
    env.capture_images = False
    env.reset(seed=9000000)
    for role, cube in env.cubes.items():
        x, y, yaw = (float(row[f"{role}_{k}"]) for k in ("x_m", "y_m", "yaw_rad"))
        cube.body.entity.pose = sapien.Pose(
            [x, y, 0], [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        )
        cube.body.linear_velocity = np.zeros(3)
        cube.body.angular_velocity = np.zeros(3)
    for d, joints in zip(
        env.drives.values(), initial.reshape(-1, 6).copy(), strict=True
    ):
        joints[5] = np.clip(joints[5], *d.limits[5])
        q = d.arm.qpos.copy()
        q[d.indices] = d.model_angles(joints)
        d.arm.set_qpos(q)
        d.arm.set_qvel(np.zeros_like(q))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=replay.ENVS, required=True)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument(
        "--profile",
        choices=PROFILES,
        default="response",
        help="Use physical for the analytic drive or tracking for the calibrated neural drive",
    )
    args = parser.parse_args()
    task, episode = args.task, args.episode
    setup = "station_8490"
    row = replay.cases(setup).get((task, episode))
    if row is None:
        parser.error(f"No TA recording for {task} episode {episode}")
    env = replay.replay_env(task, episode, setup, wrist_fit=True)
    try:
        if args.profile == "physical":
            prepare_station(env)
        data, ids = recording(task, episode)
        initial = demo_degrees(data["observation.state"][ids[0]], env.station.arm)
        start_scene(env, row, initial)
        commands = demo_degrees(np.stack(data["action"][ids]), env.station.arm)
        # Each command at frame i produces the reading at frame i+1.
        env.config.max_steps = len(commands) - 1
        driver = SimDriver(env, profile=args.profile)
        for target in commands[:-1]:
            _, _, terminated, truncated, info = driver.step(target)
            if terminated or truncated:
                print(
                    f"{task} episode {episode} {info['reason']} "
                    f"after {info['step']} commands and {info['physics_ticks']} physics ticks"
                )
                break
    finally:
        env.close()


if __name__ == "__main__":
    main()
