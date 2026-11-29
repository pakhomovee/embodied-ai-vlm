"""Plot native achievement rates against actual collected environment transitions."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(folder, output):
    blocks = [
        json.loads(s) for s in (folder / "metrics.jsonl").read_text().splitlines()
    ]
    xs, rate = [], []
    steps = successes = episodes = 0
    for block in blocks:
        for row in [block["warm_metrics"], *block["timed_updates"]]:
            success, done = row[:2]
            steps += 64 * block["envs"]
            successes += int(success)
            episodes += int(done)
            if steps % 8192 == 0 and episodes:
                xs.append(steps)
                rate.append(100 * successes / episodes)
                successes = episodes = 0
    if episodes:
        xs.append(steps)
        rate.append(100 * successes / episodes)
    fig, ax = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
    ax.plot(
        xs,
        rate,
        marker="o",
        ms=4,
        label="Training · sampled actions, per 8,192 transitions",
    )
    dev = []
    for f in folder.glob("dev-*.json"):
        pts = [e for e in json.loads(f.read_text())["episodes"] if e["task"] == 0]
        dev.append(
            (int(f.stem.split("-")[1]), 100 * sum(r["success"] for r in pts) / len(pts))
        )
    if dev:
        dev.sort()
        ax.scatter(
            *zip(*dev),
            marker="x",
            s=70,
            color="#ab3c21",
            label="Development · greedy actions, 20 maps",
        )
    ax.set(
        xlabel="Environment transitions",
        ylabel="Wooden pickaxe success (%)",
        title="Task A · ordinary starts, native achievement",
    )
    ax.set_ylim(-0.5, max(6, ax.get_ylim()[1]))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    plot(args.folder, args.output)
