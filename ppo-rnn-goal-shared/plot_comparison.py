"""Plot matched held-out success for the downloaded v4 and v5 runs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ppo-rnn-goal-shared" / "artifacts"
METRICS = {
    "V4 FiLM": ROOT / "ppo-rnn-goal-v4" / "artifacts" / "metrics.jsonl",
    "V5 residual": ROOT / "ppo-rnn-goal-v5" / "artifacts" / "metrics.jsonl",
}


def read_evaluations(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return [row for row in rows if "validation" in row]


def main():
    runs = {name: read_evaluations(path) for name, path in METRICS.items()}
    if not all(runs.values()):
        raise RuntimeError("Both runs need held-out evaluation results")
    first = next(iter(runs.values()))[0]["validation"]["neutral"]
    goals = [goal for goal, row in first["outcomes"].items() if row["attempts"]]

    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    for name, rows in runs.items():
        scores = [row["validation"]["conditioned"]["success_rate"] for row in rows]
        axes[0].plot([row["round"] for row in rows], scores, label=name)
        axes[1].plot([row["elapsed_seconds"] / 3600 for row in rows], scores, label=name)
    for axis, label in zip(axes, ("Training round", "Elapsed hours")):
        axis.axhline(first["success_rate"], color="0.5", ls="--", label="Neutral teacher")
        axis.set(xlabel=label, ylim=(0, 1))
        axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axes[0].set_ylabel("Held-out target success")
    axes[1].legend()
    OUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT / "learning_curves.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, max(3, 0.4 * len(goals))), layout="constrained")
    y = np.arange(len(goals))
    outcomes = {"Neutral teacher": first["outcomes"]}
    for name, rows in runs.items():
        outcomes[name] = rows[-1]["validation"]["conditioned"]["outcomes"]
    for index, (name, values) in enumerate(outcomes.items()):
        axis.barh(y + (index - 1) * 0.24, [values[g]["success_rate"] for g in goals], 0.23, label=name)
    axis.set(yticks=y, yticklabels=[f"{g.replace('_', ' ')} ({first['outcomes'][g]['attempts']})"
                                   for g in goals], xlim=(0, 1), xlabel="Final held-out target success")
    axis.invert_yaxis()
    axis.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axis.legend()
    figure.savefig(OUT / "outcome_success.png", dpi=180)


if __name__ == "__main__":
    main()
