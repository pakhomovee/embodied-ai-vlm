"""Benchmark the saved hybrid policy against Tiny on the standard seeds."""

import json
import platform
from pathlib import Path

import numpy as np
import torch
from craftax.craftax_env import make_craftax_env_from_name
from crafterdojo.env.craftax import _render_state
from benchmark import episode, summarize
from hybrid import WEIGHTS, encode_state, load_policy, load_tiny

CHECKPOINT = Path('artifacts/best.pt')
OUTPUT = Path('artifacts/benchmark.json')
SEEDS = range(10000, 10012)
STEPS = 2048


def main():
    torch.set_num_threads(2)
    env = make_craftax_env_from_name('Craftax-Classic-Symbolic-v1', False)
    policies = {
        'pixels': (load_tiny(WEIGHTS), lambda symbolic, state: _render_state(state)),
        'state': (load_policy(CHECKPOINT), lambda symbolic, state: np.array(encode_state(symbolic, state))),
    }
    for policy, observation in policies.values():
        episode(env, policy, observation, 9999, 128)
    results = {name: [] for name in policies}
    for i, seed in enumerate(SEEDS):
        order = list(policies)
        if i % 2:
            order.reverse()
        for name in order:
            policy, observation = policies[name]
            row = episode(env, policy, observation, seed, STEPS)
            results[name].append(row)
            print(f'{name} seed {seed}: {row["steps"]} steps, reward {row["reward"]:.2f}', flush=True)
    summary = {name: summarize(rows) for name, rows in results.items()}
    OUTPUT.write_text(json.dumps({'platform': platform.platform(), 'torch_threads': 2,
                                  'step_cap': STEPS, 'checkpoint': str(CHECKPOINT),
                                  'summary': summary, 'episodes': results}, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
