"""Plot matched held-out success for the downloaded v4 and v5 runs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ppo-rnn-goal-shared" / "results"
METRICS = {
    "V4 FiLM": ROOT / "ppo-rnn-goal-v4" / "results" / "1993588" / "metrics.jsonl",
    "V5 residual": ROOT / "ppo-rnn-goal-v5" / "results" / "1993589" / "metrics.jsonl",
}


def read_evaluations(path):
    evaluations = []
    with path.open() as stream:
        for line in stream:
            if not line.endswith("\n"):
                break  # Ignore an incomplete trailing record from a partial transfer.
            row = json.loads(line)
            if "validation" in row:
                evaluations.append(row)
    return evaluations


def main():
    runs = {name: read_evaluations(path) for name, path in METRICS.items()}
    if not all(runs.values()):
        raise RuntimeError("Both runs need held-out evaluation results")
    last_round = min(rows[-1]["round"] for rows in runs.values())
    runs = {name: [row for row in rows if row["round"] <= last_round] for name, rows in runs.items()}
    best_rows = {
        name: max(rows, key=lambda row: row["validation"]["conditioned"]["success_rate"])
        for name, rows in runs.items()
    }
    title = f"Partial results · matched evaluations through round {last_round} of 141" if last_round < 141 else None
    first = next(iter(runs.values()))[0]["validation"]["neutral"]
    goals = [goal for goal, row in first["outcomes"].items() if row["attempts"]]

    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    for name, rows in runs.items():
        scores = [row["validation"]["conditioned"]["success_rate"] for row in rows]
        axes[0].plot([row["round"] for row in rows], scores, label=name)
        axes[1].plot([row["elapsed_seconds"] / 3600 for row in rows], scores, label=name)
        best = best_rows[name]
        for axis, x in zip(axes, (best["round"], best["elapsed_seconds"] / 3600)):
            axis.scatter(x, best["validation"]["conditioned"]["success_rate"], color=axis.lines[-1].get_color())
    for axis, label in zip(axes, ("Training round", "Elapsed hours")):
        axis.axhline(first["success_rate"], color="0.5", ls="--", label="Neutral teacher")
        axis.set(xlabel=label, ylim=(0, 1))
        axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axes[0].set_ylabel("Held-out target success")
    axes[1].legend()
    OUT.mkdir(parents=True, exist_ok=True)
    if title:
        figure.suptitle(title)
    figure.savefig(OUT / "learning_curves.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, max(3, 0.4 * len(goals))), layout="constrained")
    y = np.arange(len(goals))
    outcomes = {"Neutral teacher": first["outcomes"]}
    for name, best in best_rows.items():
        outcomes[f"{name} (round {best['round']})"] = best["validation"]["conditioned"]["outcomes"]
    for index, (name, values) in enumerate(outcomes.items()):
        axis.barh(y + (index - 1) * 0.24, [values[g]["success_rate"] for g in goals], 0.23, label=name)
    axis.set(yticks=y, yticklabels=[f"{g.replace('_', ' ')} ({first['outcomes'][g]['attempts']})"
                                   for g in goals], xlim=(0, 1), xlabel="Held-out target success at the best checkpoint")
    axis.invert_yaxis()
    axis.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axis.legend()
    if title:
        figure.suptitle(title)
    figure.savefig(OUT / "outcome_success.png", dpi=180)
    plt.close(figure)

    # Each point averages the optimizer updates within one collection round.
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    fields = (("loss", "Total loss"), ("ppo", "PPO loss"),
              ("imitation", "Imitation KL"), ("penalty", "Action penalty"))
    for name, path in METRICS.items():
        rounds = {}
        with path.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                if "update" in row:
                    rounds.setdefault(row["round"], []).append(row)
        for axis, (field, label) in zip(axes.flat, fields):
            axis.plot(sorted(rounds), [np.mean([row[field] for row in rounds[r]])
                                       for r in sorted(rounds)], label=name)
            axis.set(title=label, xlabel="Training round", ylabel="Mean per update")
            axis.grid(alpha=0.2)
    axes.flat[0].legend()
    figure.suptitle("Training losses · mean of optimizer updates per round")
    figure.savefig(OUT / "loss_curves.png", dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
