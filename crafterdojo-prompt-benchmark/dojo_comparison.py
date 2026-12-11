"""Compare matching, alternate, and absent prompts on pre-equipped Dojo tasks."""

import argparse
import csv
from pathlib import Path
import sys

from benchmark import CRAFTERDOJO, EXPERIMENT

TASKS = (
    ("harvest_stone_with_pickaxe", "collect stone", "collect coal", 40),
    ("harvest_coal_with_pickaxe", "collect coal", "collect stone", 40),
    ("harvest_wood_pickaxe_with_wood", "make wood pickaxe", "make wood sword", 10),
    ("harvest_wood_sword_with_wood", "make wood sword", "make wood pickaxe", 10),
)
N_SEEDS = 20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXPERIMENT / "dojo_rollouts.csv")
    parser.add_argument("--task", choices=[task[0] for task in TASKS])
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--stop-seed", type=int, default=N_SEEDS)
    args = parser.parse_args()
    if not 0 <= args.start_seed < args.stop_seed:
        parser.error("provide a nonempty range of nonnegative seeds")
    output = args.output.resolve()
    tasks = [task for task in TASKS if args.task is None or task[0] == args.task]
    venv = CRAFTERDOJO / "upstream" / ".venv"
    if Path(sys.prefix).resolve() != venv.resolve():
        parser.error(f"run with {venv / 'bin/python'}")

    sys.path.insert(0, str(CRAFTERDOJO))
    from play_steve1 import Game, configure_runtime
    configure_runtime()
    import numpy as np
    import torch
    from crafterdojo.env.craftax import CraftaxClassicDojoEnv
    from crafterdojo.env.wrappers import VPTWrapper

    game = Game()
    game.load()
    game.env.close()
    agent = game.agent
    fields = ("task", "seed", "condition", "prompt", "step_limit", "episode_steps", "completion_step")
    with output.open("x", newline="") as file, torch.no_grad():
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for task, matching, alternate, limit in tasks:
            env = VPTWrapper(CraftaxClassicDojoEnv(task))
            try:
                for seed in range(args.start_seed, args.stop_seed):
                    for condition, prompt in (("matching", matching), ("alternate", alternate), ("none", "")):
                        torch.manual_seed(seed)
                        if prompt:
                            agent.set_goal(prompt)
                        else:
                            agent.set_goal(np.zeros_like(agent.goal_embed))
                        torch.manual_seed(seed)
                        agent.reset()
                        obs, _ = env.reset(seed=seed)
                        for step in range(1, limit + 1):
                            obs, _, done, info = env.step(agent.get_action(obs))
                            if done:
                                break
                        writer.writerow({
                            "task": task,
                            "seed": seed,
                            "condition": condition,
                            "prompt": prompt,
                            "step_limit": limit,
                            "episode_steps": step,
                            "completion_step": step if info.get("success", False) else None,
                        })
                    file.flush()
            finally:
                env.close()
            print(f"Completed {task}", flush=True)


if __name__ == "__main__":
    main()
