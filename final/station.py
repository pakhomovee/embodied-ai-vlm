from so101.config import compose_run
from so101.simulator.lift_env import LiftEnv
from so101.simulator.stack_env import StackEnv
from so101.simulator.sort_env import SortEnv


def scene(task, seed, right="red"):
    config = compose_run(task + "_env", ["setup=ta_refined"])
    config.red_specimens = ["red_cube"]
    if task != "lift":
        config.green_specimens = ["green_cube"]
    if task == "sort" and right == "green":
        config.destinations = {"green": "right", "red": "left"}
    env = {"lift": LiftEnv, "stack": StackEnv, "sort": SortEnv}[task](config)
    if task == "sort" and right == "green":
        env.roles = ("green", "red")
    env.capture_images = False
    env.reset(seed=seed)
    return env
