"""Plot a run; set PPO_FILM_OUT to the directory containing metrics.json."""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUN_DIR = Path(os.environ.get('PPO_FILM_OUT', Path(__file__).resolve().parent / 'artifacts'))
data = json.loads((RUN_DIR / 'metrics.json').read_text())
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
updates = data['loss_history']
rounds = data['rounds']
round_steps = [r['round'] * data['config']['updates_per_round'] for r in rounds]
for ax, name in zip(axes[:2], ('imitation', 'contrastive')):
    ax.plot([r['update'] for r in updates], [r[name + '_loss'] for r in updates],
            linewidth=0.8, alpha=0.6, color='steelblue', label='Training (each update)')
    ax.plot(round_steps, [r['validation_' + name + '_loss'] for r in rounds],
            marker='o', color='darkorange', label='Validation (round end)')
    ax.set(title=name.capitalize(), xlabel='Training update', ylabel='Loss')
    ax.grid(alpha=0.2)
    ax.legend(fontsize='small')
for prefix, label in [('conditioned', 'Conditioned'), ('neutral', 'Neutral')]:
    evaluations = data['evaluation_history']
    if evaluations:
        y = np.array([r[prefix + '_rate'] for r in evaluations])
        ci = np.array([r[prefix + '_wilson_95'] for r in evaluations])
        axes[2].errorbar([r['update'] for r in evaluations], y,
                         yerr=np.array([y-ci[:, 0], ci[:, 1]-y]),
                         label=label, marker='o', capsize=3)
axes[2].set(xlabel='Training update', ylabel='Held-out success', ylim=(0, 1), title='Success (95% Wilson CI)')
axes[2].grid(alpha=0.2)
if data['evaluation_history']:
    axes[2].legend(fontsize='small')
fig.tight_layout()
fig.savefig(RUN_DIR / 'learning-curve.png', dpi=160)
