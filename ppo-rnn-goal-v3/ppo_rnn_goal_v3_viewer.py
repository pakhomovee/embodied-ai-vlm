"""Explore V3 training and held-out metrics in an interactive Matplotlib window."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

METRICS = Path(__file__).resolve().parent / "results" / "metrics_1993546.jsonl"


def build_figure(rows):
    updates = [row for row in rows if "update" in row]
    rounds = [row for row in rows if "training" in row]
    validation = [row for row in rounds if "validation" in row]
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    figure.suptitle("Goal-conditioned PPO-RNN V3")
    traces = {ax: [] for ax in axes.flat}

    def plot(ax, x, y, label, details, style="-"):
        line, = ax.plot(x, y, style, label=label)
        traces[ax].append((line, details))

    for ax, metric, label in zip(axes.flat, ("loss", "kl", "ratio_above_1.2"),
                                 ("PPO objective + KL penalty", "KL divergence",
                                  "Weighted fraction of ratios > 1.2")):
        values = [row[metric] for row in updates]
        plot(ax, range(1, len(updates) + 1), values, label,
             [f"Round {r['round']}, update {r['update']}\n{label}: {v:.4f}"
              for r, v in zip(updates, values)])
        ax.set(xlabel="Optimizer update", ylabel=label)

    ax = axes[1, 1]
    attempts = [sum(g["attempts"] for g in r["training"].values()) for r in rounds]
    successes = [sum(g["successes"] for g in r["training"].values()) for r in rounds]
    rates = [100 * s / n if n else np.nan for s, n in zip(successes, attempts)]
    plot(ax, [r["round"] for r in rounds], rates, "Training collection",
         [f"Round {r['round']} · Training collection\n{s:,}/{n:,} ({v:.2f}%)"
          for r, s, n, v in zip(rounds, successes, attempts, rates)], "o:")
    for name in ("conditioned", "neutral"):
        values = [100 * r["validation"][name]["success_rate"] for r in validation]
        label = f"Held-out {name}"
        plot(ax, [r["round"] for r in validation], values, label,
             [f"Round {r['round']} · {label}\n{v:.1f}%" for r, v in zip(validation, values)], "o-")
    ax.set(xlabel="Round", ylabel="Success (%)", ylim=(0, None))
    ax.legend()

    annotations = {}
    for ax in axes.flat:
        ax.grid(alpha=.25)
        annotations[ax] = ax.annotate("", (0, 0), xytext=(10, 12), textcoords="offset points",
                                      bbox={"facecolor": "white", "alpha": .95}, visible=False)

    def hover(event):
        changed = False
        for ax, annotation in annotations.items():
            was_visible = annotation.get_visible()
            annotation.set_visible(False)
            changed |= was_visible
            if event.inaxes is not ax or event.canvas.toolbar and event.canvas.toolbar.mode:
                continue
            nearest = (100, None, None)
            for line, details in traces[ax]:
                points = line.get_xydata()
                distances = np.sum((ax.transData.transform(points) - [event.x, event.y]) ** 2, axis=1)
                distances = np.where(np.isfinite(distances), distances, np.inf)
                if distances.size:
                    index = distances.argmin()
                    if distances[index] < nearest[0]:
                        nearest = (distances[index], points[index], details[index])
            _, point, detail = nearest
            if detail is not None:
                annotation.xy = point
                annotation.set_text(detail)
                annotation.set_visible(True)
                changed = True
        if changed:
            figure.canvas.draw_idle()

    figure.canvas.mpl_connect("motion_notify_event", hover)
    return figure


if __name__ == "__main__":
    build_figure([json.loads(line) for line in METRICS.read_text().splitlines()])
    plt.show()
