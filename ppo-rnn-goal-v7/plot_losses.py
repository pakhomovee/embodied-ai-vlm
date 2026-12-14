"""Plot the saved v6 optimizer losses and diagnostics."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
METRICS = HERE / 'results' / '1996314' / 'metrics.jsonl'
rows = [json.loads(line) for line in METRICS.read_text().splitlines()]
updates = [row for row in rows if 'loss' in row and 'update' in row]
per_round = rows[0]['config']['updates']
x = np.array([(row['round'] - 1) * per_round + row['update'] for row in updates])
fig, axes = plt.subplots(3, 2, figsize=(14, 11), sharex=True, layout='constrained')
plots = [
    ('Total loss', [('loss', 'Total')]),
    ('Weighted loss components', [('weighted_ppo', 'PPO'), ('weighted_kl', 'KL'), ('weighted_penalty', 'Action penalty')]),
    ('PPO loss', [('ppo', 'PPO')]),
    ('KL divergence (unweighted)', [('kl', 'KL')]),
    ('Action penalty (unweighted)', [('penalty', 'Penalty'), ('penalty_rate', 'Penalty rate')]),
    ('PPO clipping fractions', [('ratio_below_0_8', 'Ratio < 0.8'), ('ratio_above_1_2', 'Ratio > 1.2')]),
]
for ax, (title, series) in zip(axes.flat, plots):
    for key, label in series:
        y = np.array([row[key] for row in updates])
        line, = ax.plot(x, y, alpha=.2, linewidth=.7)
        n = min(25, len(y))
        smooth = np.convolve(y, np.ones(n) / n, mode='valid')
        ax.plot(x[n-1:], smooth, color=line.get_color(), linewidth=1.5, label=label)
    ax.set_title(title)
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
    ax.set_xlabel('Optimizer update')
fig.suptitle('PPO-RNN goal v6 — job 1996314 | faint: each update; solid: 25-update moving average')
fig.savefig(HERE / 'loss_curves.png', dpi=160)
plt.close(fig)
print(HERE / 'loss_curves.png')
