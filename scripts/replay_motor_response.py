"""Replay the TA's absolute commands on the Phase 3b motor-response simulator."""

import argparse

import numpy as np

from scripts import replay_ta_fixed as replay
from so101.actuator.ta import demo_degrees
from so101.simulator.motor_response import SimDriver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=replay.ENVS, required=True)
    parser.add_argument("--episode", type=int, required=True)
    args = parser.parse_args()
    task, episode = args.task, args.episode
    setup = "station_8490"
    row = replay.cases(setup).get((task, episode))
    if row is None:
        parser.error(f"No TA recording for {task} episode {episode}")
    env = replay.replay_env(task, episode, setup, wrist_fit=True)
    try:
        # Use the shared initial placement. Discard the measured trajectory.
        replay.initialize(env, row)
        data = replay.archive(task)
        targets = np.stack(data["action"][data["episode_index"] == episode])
        commands = demo_degrees(targets, env.station.arm)
        # Each command at frame i produces the reading at frame i+1.
        env.config.max_steps = len(commands) - 1
        driver = SimDriver(env)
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
