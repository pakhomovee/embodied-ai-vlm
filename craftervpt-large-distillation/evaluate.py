"""Evaluate the image teacher, the best student, and the last student on the established seeds."""

import json
import os
import platform
from pathlib import Path

import numpy as np
import torch
from craftax.craftax_env import make_craftax_env_from_name
from crafterdojo.env.craftax import _render_state
from model import WEIGHTS, encode_state, load_policy, load_tiny
from benchmark import episode, summarize

ARTIFACTS = Path(os.environ.get('DISTILL_ARTIFACTS', 'artifacts'))
BEST_CHECKPOINT = ARTIFACTS / 'best.pt'
LAST_CHECKPOINT = ARTIFACTS / 'last.pt'
OUTPUT = Path(os.environ.get('DISTILL_BENCHMARK_OUTPUT', str(ARTIFACTS / 'benchmark.json')))


def main():
    torch.set_num_threads(2)
    env = make_craftax_env_from_name('Craftax-Classic-Symbolic-v1', False)
    policies = {
        'pixels': (load_tiny(WEIGHTS), lambda symbolic, state: _render_state(state)),
        'best_student': (load_policy(BEST_CHECKPOINT), lambda symbolic, state: np.array(encode_state(symbolic, state))),
        'last_student': (load_policy(LAST_CHECKPOINT), lambda symbolic, state: np.array(encode_state(symbolic, state))),
    }
    for policy, observation in policies.values():
        episode(env, policy, observation, 9999, 128)
    results = {name: [] for name in policies}
    for i, seed in enumerate(range(10000, 10012)):
        order = list(policies)
        if i % 2:
            order.reverse()
        for name in order:
            policy, observation = policies[name]
            row = episode(env, policy, observation, seed, 2048)
            results[name].append(row)
            print(f'{name} seed {seed}: {row["steps"]} steps, reward {row["reward"]:.2f}', flush=True)
    summary = {name: summarize(rows) for name, rows in results.items()}
    OUTPUT.write_text(json.dumps({'platform': platform.platform(), 'torch_threads': 2,
                                  'step_cap': 2048,
                                  'checkpoints': {'best_student': str(BEST_CHECKPOINT), 'last_student': str(LAST_CHECKPOINT)},
                                  'summary': summary, 'episodes': results}, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
