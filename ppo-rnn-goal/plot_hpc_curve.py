"""Plot the recorded HPC run metrics."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
metrics = json.loads((ROOT / 'hpc-artifacts/metrics.json').read_text())
history = metrics['loss_history']
updates = np.array([row['update'] for row in history])
evaluation = metrics['evaluation_history']
fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True, constrained_layout=True)
for ax, key, title in zip(axes[:2], ('imitation_loss', 'contrastive_loss'), ('Action imitation loss', 'Goal contrastive loss')):
    values = np.array([row[key] for row in history])
    ax.plot(updates, values, color='#8da6b6', alpha=.3, linewidth=.5, label='Per update')
    window = 100
    mean = np.convolve(values, np.ones(window) / window, mode='valid')
    ax.plot(updates[window - 1:], mean, color='#205a77', linewidth=1.6, label='100-update mean')
    ax.set_yscale('log')
    ax.set_ylabel('Loss (log scale)')
    ax.set_title(title, loc='left')
    ax.grid(alpha=.2)
    ax.legend(loc='upper right', fontsize=8)
ax = axes[2]
x = [row['update'] for row in evaluation]
conditioned = [100 * row['conditioned_successes'] / row['trials'] for row in evaluation]
neutral = [100 * row['neutral_successes'] / row['trials'] for row in evaluation]
ax.plot(x, conditioned, 'o-', color='#216f4e', label='Conditioned')
ax.plot(x, neutral, 'o--', color='#ae7143', label='Neutral')
for row, y in zip(evaluation, conditioned):
    ax.annotate(f"{row['conditioned_successes']}/{row['trials']}", (row['update'], y), xytext=(0, 7), textcoords='offset points', ha='center', fontsize=8)
ax.set_ylabel('Success (%)')
ax.set_xlabel('Optimizer updates')
ax.set_title('Held-out goal completion (25 matched trials, 30 steps)', loc='left')
ax.set_ylim(0, 100)
ax.grid(alpha=.2)
ax.legend(loc='upper left', fontsize=8)
fig.suptitle('Goal-conditioned PPO-RNN · HPC run 1989141', fontsize=14)
fig.savefig(ROOT / 'hpc-learning-curve.png', dpi=180)
