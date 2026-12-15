"""Summarize evaluation and per-goal exposure for the v7 run."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE / "results"


def summarize(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rounds = [row for row in rows if "training" in row]
    validation = [row for row in rows if "validation" in row]
    diagnostics = [row for row in rows if "gradient_norms" in row]
    final = next((row["final_evaluation"] for row in reversed(rows) if "final_evaluation" in row), {})
    goals = list(rounds[0]["training"]) if rounds else []
    fields = ("eligible_branches", "groups_sampled", "attempts", "successes", "optimizer_samples")
    totals = {goal: {field: sum(row["training"][goal][field] for row in rounds)
                     for field in fields} for goal in goals}

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    axes[0, 0].plot([row["round"] for row in validation],
                    [row["validation"]["conditioned"]["success_rate"] for row in validation])
    positions = np.arange(len(goals))
    axes[0, 1].bar(positions - .2, [totals[g]["eligible_branches"] for g in goals], .4, label="Eligible")
    axes[0, 1].bar(positions + .2, [totals[g]["groups_sampled"] for g in goals], .4, label="Selected")
    axes[1, 0].bar(positions - .2, [totals[g]["attempts"] for g in goals], .4, label="Attempts")
    axes[1, 0].bar(positions + .2, [totals[g]["successes"] for g in goals], .4, label="Successes")
    for axis in (axes[0, 1], axes[1, 0]):
        axis.set_xticks(positions, goals, rotation=75, ha="right", fontsize=7)
        if goals:
            axis.legend()
    if diagnostics:
        updates_per_round = {row["round"]: row["applied_updates"] for row in rounds}
        time = [row["round"] - 1 + row["update"] / updates_per_round[row["round"]]
                for row in diagnostics if row["round"] in updates_per_round]
        diagnostics = [row for row in diagnostics if row["round"] in updates_per_round]
        for index, name in enumerate(("PPO", "KL", "Action penalty")):
            axes[1, 1].plot(time, [row["gradient_norms"][index] for row in diagnostics], label=name)
        axes[1, 1].legend()
    for axis, title in zip(axes.flat, ("Validation success", "Branch-goal exposure",
                                     "Student trials by goal", "Weighted gradient norms")):
        axis.set_title(title)
    fig.savefig(path.parent / "learning_curves.png", dpi=150)
    plt.close(fig)
    (path.parent / "report.json").write_text(json.dumps(dict(
        rounds=len(rounds), active_steps=sum(row["active_steps"] for row in rounds),
        updates=sum(row["applied_updates"] for row in rounds), exposure=totals,
        validation=validation, final_evaluation=final,
    ), indent=2))
    print(path.parent)


if __name__ == "__main__":
    for metrics in sorted(RUNS.glob("*/metrics.jsonl")):
        summarize(metrics)
