"""Measure collection achievement timing in matched Craftax-Classic worlds."""

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev
import sys

EXPERIMENT = Path(__file__).resolve().parent
CRAFTERDOJO = EXPERIMENT.parent / "crafterdojo"
PROMPTS = {
    "wood": "collect wood",
    "sapling": "collect a sapling",
    "stone": "collect stone",
    "coal": "collect coal",
}
SEEDS = range(60)
STEP_LIMIT = 200


def rollout(agent, seed, goal, prompt, max_steps):
    import torch
    from crafterdojo.env.craftax import CraftaxClassicPixelsAdapter
    from crafterdojo.env.wrappers import VPTWrapper

    first_steps = dict.fromkeys(PROMPTS)
    env = VPTWrapper(CraftaxClassicPixelsAdapter())
    try:
        obs, _ = env.reset(seed=seed)
        agent.set_goal(goal)
        agent.reset()
        torch.manual_seed(seed)
        stop_reason = "step_limit"
        for step in range(1, max_steps + 1):
            obs, _, done, info = env.step(agent.get_action(obs))
            for item, first_step in first_steps.items():
                if first_step is None and info["achievements"][f"collect_{item}"]:
                    first_steps[item] = step
            if all(value is not None for value in first_steps.values()):
                stop_reason = "all_tasks_complete"
                break
            if done:
                stop_reason = "environment_done"
                break
    finally:
        env.close()
    return {
        "seed": seed,
        "prompt": prompt,
        "episode_steps": step,
        "stop_reason": stop_reason,
        **first_steps,
    }


def summarize(rollouts):
    by_seed_prompt = {(row["seed"], row["prompt"]): row for row in rollouts}
    summary = []
    for item, prompt in PROMPTS.items():
        seeds = sorted(row["seed"] for row in rollouts if row["prompt"] == prompt)
        prompted = [by_seed_prompt[seed, prompt][item] for seed in seeds]
        baseline = [by_seed_prompt[seed, ""][item] for seed in seeds]
        hits = [step for step in prompted if step is not None]
        baseline_hits = [step for step in baseline if step is not None]
        paired_deltas = [
            run - control for run, control in zip(prompted, baseline)
            if run is not None and control is not None
        ]
        summary.append({
            "task": item,
            "prompt": prompt,
            "matched_seeds": len(seeds),
            "prompted_completed": len(hits),
            "no_prompt_completed": len(baseline_hits),
            "prompted_mean_steps_if_completed": mean(hits) if hits else None,
            "prompted_std_steps_if_completed": stdev(hits) if len(hits) > 1 else None,
            "no_prompt_mean_steps_if_completed": mean(baseline_hits) if baseline_hits else None,
            "no_prompt_std_steps_if_completed": stdev(baseline_hits) if len(baseline_hits) > 1 else None,
            "both_completed": len(paired_deltas),
            "mean_paired_delta_steps": mean(paired_deltas) if paired_deltas else None,
        })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-seed", type=int, default=SEEDS.start)
    parser.add_argument("--stop-seed", type=int, default=SEEDS.stop)
    parser.add_argument("--step-limit", type=int, default=STEP_LIMIT)
    parser.add_argument("--output", type=Path, default=EXPERIMENT / "rollouts.csv")
    args = parser.parse_args()
    if not 0 <= args.start_seed < args.stop_seed or args.step_limit < 1:
        parser.error("provide a nonempty range of nonnegative seeds and a positive step limit")
    output = args.output.resolve()
    venv = CRAFTERDOJO / "upstream" / ".venv"
    if Path(sys.prefix).resolve() != venv.resolve():
        parser.error(f"run with {venv / 'bin/python'}")

    sys.path.insert(0, str(CRAFTERDOJO))
    from play_steve1 import Game, configure_runtime
    configure_runtime()
    import numpy as np
    import torch

    game = Game()
    game.load()
    agent = game.agent
    game.env.close()
    prompts = ("", *PROMPTS.values())
    rows = []
    fields = ("seed", "prompt", "episode_steps", "stop_reason", *PROMPTS)
    with output.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        with torch.no_grad():
            for seed in range(args.start_seed, args.stop_seed):
                torch.manual_seed(seed)
                goals = {}
                for prompt in PROMPTS.values():
                    torch.manual_seed(seed)
                    game.set_instruction(prompt)
                    goals[prompt] = agent.goal_embed
                goals[""] = np.zeros_like(agent.goal_embed)
                for prompt in prompts:
                    row = rollout(agent, seed, goals[prompt], prompt, args.step_limit)
                    rows.append(row)
                    writer.writerow(row)
                    file.flush()
                    print(row, flush=True)

    summary = summarize(rows)
    summary_path = output.with_name(f"{output.stem}_summary.csv")
    with summary_path.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
