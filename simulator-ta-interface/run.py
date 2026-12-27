"""Run a robot_console2 submission against Track 1 physics."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE / "src"),
    str(HERE / "guidance/track1_details/robot_console2/scripts"),
]

import robot_console as console
from so101.config import compose_run
from so101.simulator.lift_env import LiftEnv
from so101.simulator.sort_env import SortEnv
from so101.simulator.stack_env import StackEnv

TASK = "lift"
POLICY = HERE / "dummy_eval.py"
NORMALIZED = True
SEED = 0
STATION = "station_8490"

ENVS = {"lift": LiftEnv, "stack": StackEnv, "sort": SortEnv}


class SimController(console.Controller):
    """Replace only the console's camera and follower reads."""

    def images(self, task_name):
        # SAPIEN already supplies RGB.
        return {key: self.prepare_frame(self.sample["images"][key]).copy()
                for key in console.TASKS[task_name].camera_roles}

    def read_state(self, robots):
        state = {}
        for side in robots:
            values = self.sample["state"][side].copy()
            if not np.isfinite(values).all():
                raise RuntimeError(f"Invalid position from {side}")
            values[-1] = np.clip(values[-1], 0, 100)
            if self.normalized:
                values = np.clip(values / self.scales[side], -100, 100).astype(np.float32)
            state[side] = values
        return state


def run():
    task = console.TASKS[TASK]
    config = compose_run(TASK + "_env", [f"setup={STATION}"])
    config.control_hz = console.RATE
    config.max_steps = console.TASK_RUN_SECONDS * console.RATE
    env = ENVS[TASK](config)
    controller = SimController({}, {}, POLICY.resolve(), normalized=NORMALIZED)
    controller.policy.reset(TASK, normalized=NORMALIZED)
    if NORMALIZED:
        controller.scales = {
            side + "_arm": console.normalized_scale(env.station.arm.ta[side].span_ticks[:5])
            for side in env.arms
        }
    controller.policy.set_normalized_scales(controller.scales)
    try:
        controller.sample, _ = env.reset(seed=SEED)
        while True:
            observation = controller.observation(TASK, task, task.homes, require_home=env.steps == 0)
            targets = controller.action(observation, len(task.homes))
            commands = {}
            for side, row in zip(task.homes, targets, strict=True):
                degrees = row * controller.scales.get(side, 1.0)
                degrees[-1] = np.clip(degrees[-1], 0, 100)
                commands[side] = degrees
            action = np.concatenate([commands[side + "_arm"] for side in env.arms])
            controller.sample, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                print(f"{TASK}: {info['reason']} after {env.steps} steps")
                return info
    finally:
        env.close()


if __name__ == "__main__":
    run()
