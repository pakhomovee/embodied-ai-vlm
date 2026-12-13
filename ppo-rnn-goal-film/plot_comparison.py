"""Plot the available held-out learning curves for the two HPC runs."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
runs = [
    ("PPO RNN goal v2", ROOT / "ppo-rnn-goal-v2/metrics-1989154.json"),
    ("FiLM (so far)", ROOT / "ppo-rnn-goal-film/metrics-1993528-so-far.json"),
]
fig, ax = plt.subplots(figsize=(8, 4.8))
for label, path in runs:
    data = json.loads(path.read_text())
    rows = data["evaluation_history"]
    rates = [row["conditioned_rate"] * 100 for row in rows]
    errors = [[(row["conditioned_rate"] - row["conditioned_wilson_95"][0]) * 100 for row in rows],
              [(row["conditioned_wilson_95"][1] - row["conditioned_rate"]) * 100 for row in rows]]
    ax.errorbar([row["round"] for row in rows], rates, yerr=errors,
                marker="o", capsize=3, label=label)
ax.set(xlabel="Training round", ylabel="Held-out success (%)", ylim=(0, 100),
       title="Goal-conditioned policy learning curves")
ax.grid(alpha=0.25)
ax.legend()
fig.text(0.5, 0.01, "200 held-out trials per evaluation; error bars: 95% Wilson intervals", ha="center", fontsize=9)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(ROOT / "ppo-rnn-goal-film/comparison-so-far.png", dpi=160)
