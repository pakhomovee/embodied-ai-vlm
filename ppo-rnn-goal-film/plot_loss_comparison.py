"""Compare training and validation losses for the two HPC runs."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RUNS = [
    ("v2", ROOT / "ppo-rnn-goal-v2/metrics-1989154.json"),
    ("FiLM", ROOT / "ppo-rnn-goal-film/metrics-1993528-so-far.json"),
]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for label, path in RUNS:
    data = json.loads(path.read_text())
    for ax, loss in zip(axes, ("imitation", "contrastive")):
        rows = data["rounds"]
        rounds = [row["round"] for row in rows]
        line, = ax.plot(rounds, [row[loss + "_loss"] for row in rows],
                        label=f"{label} training")
        ax.plot(rounds, [row["validation_" + loss + "_loss"] for row in rows],
                linestyle="--", color=line.get_color(), marker=".",
                label=f"{label} validation")
        ax.set(title=loss.capitalize(), xlabel="Training round", ylabel="Loss")
        ax.grid(alpha=0.25)
        ax.legend(fontsize="small")
fig.suptitle("Goal-conditioned policy loss curves")
fig.tight_layout()
fig.savefig(ROOT / "ppo-rnn-goal-film/loss-comparison-so-far.png", dpi=160)
