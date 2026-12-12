"""Compare a trained state adapter with its image-based teacher on paired seeds."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import jax
import numpy as np
import torch
from craftax.craftax_classic.constants import Achievement
from craftax.craftax_env import make_craftax_env_from_name
from crafterdojo.env.craftax import _render_state

from pipeline import WEIGHTS, initial_memory, encode_state, load_state_policy, load_tiny, positive


@torch.inference_mode()
def episode(env, policy, observation, seed, limit):
    torch.manual_seed(seed)
    params = env.default_params
    key, reset_key = jax.random.split(jax.random.PRNGKey(seed))
    symbolic, state = env.reset(reset_key, params)
    jax.block_until_ready(state)
    memory = initial_memory(policy)
    device = next(policy.parameters()).device
    first, later = torch.tensor([True], device=device), torch.tensor([False], device=device)
    policy_seconds = total_reward = 0.0
    start = perf_counter()
    for step in range(limit):
        policy_start = perf_counter()
        inputs = torch.from_numpy(observation(symbolic, state))[None].to(device)
        action, memory, _ = policy.act({"img": inputs}, first if step == 0 else later, memory)
        action = action.item()
        policy_seconds += perf_counter() - policy_start
        key, step_key = jax.random.split(key)
        symbolic, state, reward, done, _ = env.step(step_key, state, action, params)
        total_reward += float(reward)
        if bool(done):
            break
    elapsed = perf_counter() - start
    unlocked = np.asarray(state.achievements)
    return {
        "seed": seed,
        "steps": step + 1,
        "terminated": bool(done),
        "reward": total_reward,
        "achievements": [a.name.lower() for a in Achievement if unlocked[a.value]],
        "seconds": elapsed,
        "policy_seconds": policy_seconds,
    }


def summarize(episodes):
    steps = sum(row["steps"] for row in episodes)
    rates = {
        a.name.lower(): float(np.mean([a.name.lower() in row["achievements"] for row in episodes]))
        for a in Achievement
    }
    return {
        "steps_per_second": steps / sum(row["seconds"] for row in episodes),
        "policy_ms_per_step": 1000 * sum(row["policy_seconds"] for row in episodes) / steps,
        "mean_reward": float(np.mean([row["reward"] for row in episodes])),
        "mean_achievements": float(np.mean([len(row["achievements"]) for row in episodes])),
        "achievement_score": float(np.expm1(np.log1p(100 * np.array(list(rates.values()))).mean())),
        "mean_steps": steps / len(episodes),
        "reached_step_cap": sum(not row["terminated"] for row in episodes),
        "achievement_rates": rates,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--threads", type=positive, default=2)
    parser.add_argument("--episodes", type=positive, default=12)
    parser.add_argument("--steps", type=positive, default=2048)
    parser.add_argument("--seed", type=positive, default=10000)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    def pixels(_symbolic, state):
        return _render_state(state)

    def features(symbolic, state):
        return np.array(encode_state(symbolic, state))

    env = make_craftax_env_from_name("Craftax-Classic-Symbolic-v1", False)
    policies = {
        "pixels": (load_tiny(args.weights), pixels),
        "state": (load_state_policy(args.checkpoint, args.weights), features),
    }
    for policy, observation in policies.values():
        episode(env, policy, observation, args.seed - 1, 128)

    results = {name: [] for name in policies}
    for index, seed in enumerate(range(args.seed, args.seed + args.episodes)):
        # Alternate policy order to reduce bias from process warm-up and CPU conditions.
        order = list(policies)
        if index % 2:
            order.reverse()
        for name in order:
            policy, observation = policies[name]
            row = episode(env, policy, observation, seed, args.steps)
            results[name].append(row)
            print(f"{name:6} seed {seed} | {row['steps']:4} steps | "
                  f"reward {row['reward']:g} | {row['steps'] / row['seconds']:.1f} steps/s", flush=True)

    summary = {name: summarize(episodes) for name, episodes in results.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "platform": platform.platform(),
        "torch_threads": args.threads,
        "step_cap": args.steps,
        "checkpoint": str(args.checkpoint),
        "summary": summary,
        "episodes": results,
    }, indent=2) + "\n")
    for name, values in summary.items():
        print(f"{name:6} | {values['steps_per_second']:.1f} steps/s | "
              f"{values['policy_ms_per_step']:.2f} ms/action | "
              f"reward {values['mean_reward']:.2f} | "
              f"{values['mean_achievements']:.2f} achievements | "
              f"score {values['achievement_score']:.2f}")


if __name__ == "__main__":
    main()
