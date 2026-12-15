"""Render the Lift training curves from the current run directory."""

import csv
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator


def read(p):
    return json.loads(Path(p).read_text())


def rows(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]


def metric(p, key="l1"):
    return read(p)[key] if Path(p).is_file() else None


version = read("bc/run.json")["expert"] if Path("bc/run.json").exists() else 4
base = rows("bc/progress.jsonl")
rep = rows("loss-replay/progress.jsonl") if Path("loss-replay/progress.jsonl").exists() else []
train = {r["episodes"]: r["l1"] for r in base}
rep_train = {r["episodes"]: r["l1"] for r in rep}
valid = {1000: metric("bc/offline.json")}
rep_valid = {int(p.stem.split("-")[1]): read(p)["l1"] for p in Path("loss-replay").glob("val-*.json")}
dtrain = {}
dval = {0: valid[1000]}
scores = {0: read("bc/validation-001.json")}
for i in range(1, 11):
    folder = Path("dagger") / f"round-{i}"
    for dest, filename in ((dtrain, "loss.json"), (dval, "offline.json"), (scores, "validation.json")):
        if (folder / filename).exists():
            obj = read(folder / filename)
            dest[i] = obj if dest is scores else obj["l1"]
with open("losses.csv", "w", newline="") as file:
    w = csv.writer(file)
    w.writerow(["stage", "trajectories", "round", "train_l1", "validation_l1", "autonomous_success_rate"])
    for name, a, b in [
        ("BC", train, valid),
        ("BC replication", rep_train, rep_valid),
        ("DAgger", dtrain, dval),
    ]:
        for n in sorted(a.keys() | b.keys()):
            rate = (
                scores.get(n, {}).get("success_rate")
                if name == "DAgger"
                else scores[0]["success_rate"]
                if name == "BC" and n == 1000
                else None
            )
            w.writerow(
                [name, n if name != "DAgger" else "", n if name == "DAgger" else "", a.get(n), b.get(n), rate]
            )

ink = "#142D42"
text = "#4D6476"
teal = "#007F83"
coral = "#CD501C"
grid = "#DDE5EA"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": ink,
        "axes.labelcolor": text,
        "xtick.color": text,
        "ytick.color": text,
        "font.size": 10.5,
        "svg.fonttype": "none",
    }
)
fig = plt.figure(figsize=(14.5, 7.2), facecolor="white")
fig.text(
    0.055,
    0.93,
    f"SO-101    /    LIFT     •     EXPERT V{version}     /     A1",
    color=teal,
    weight="bold",
    fontsize=10,
)
fig.text(0.055, 0.86, "Training and validation loss", weight="bold", fontsize=23)
fig.text(
    0.055,
    0.809,
    "Masked L1 on normalized action targets. Lower is better. Validation uses the same 100 held-out expert trajectories.",
    color=text,
    fontsize=11.5,
)


def series(ax, d, c, mark=None, label=None):
    k = sorted(d)
    return ax.plot(
        k,
        [d[n] for n in k],
        lw=2.35,
        color=c,
        marker=mark,
        markersize=6 if mark == "D" else 5.5,
        markeredgewidth=0.9,
        markeredgecolor="white",
        solid_capstyle="round",
        label=label,
        clip_on=False,
        zorder=4,
    )[0]


def panel(x, title, desc):
    ax = fig.add_axes([x, 0.271, 0.247, 0.387])
    fig.text(x, 0.735, title, weight="bold", fontsize=14.3)
    fig.text(x, 0.692, desc, color=text, fontsize=10)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(visible=True, axis="y", color=grid, linewidth=0.9)
    ax.tick_params(length=0, pad=7, labelsize=9.5)
    return ax


def bc_axis(ax):
    ax.set_yscale("log")
    ax.set_xlim(0, 1020)
    ax.set_xticks([0, 250, 500, 750, 1000])
    ax.set_ylim(0.006, 0.17)
    ax.set_yticks([0.008, 0.012, 0.02, 0.04, 0.08, 0.16])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3f}".rstrip("0")))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Training trajectories seen", labelpad=11)


a = panel(0.063, "BC  ·  Original run", "One epoch, logged every 20 trajectories")
bc_axis(a)
h1 = series(a, train, teal, None, "Training")
h2 = series(a, valid, coral, "D", "Validation")
fig.legend(
    handles=[h1, h2],
    loc="upper right",
    bbox_to_anchor=(0.962, 0.914),
    ncol=2,
    frameon=False,
    fontsize=11.5,
    handlelength=2.5,
)
if rep:
    b = panel(0.388, "BC  ·  Separate repeat", f"Same seeds and order, {len(rep_valid)} validation checks")
    bc_axis(b)
    series(b, rep_train, teal)
    series(b, rep_valid, coral, "D")
else:
    b = panel(0.388, "Autonomous validation", "Three-second holds on 100 fixed seeds")
    b.set_xlim(-0.09, 10.1)
    b.set_ylim(0, 105)
    b.set_xticks(range(11))
    b.set_xlabel("DAgger round", labelpad=11)
    b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    series(b, {i: 100 * r["success_rate"] for i, r in scores.items()}, ink, "o")
c = panel(0.71, "DAgger", "Round 0 is the original BC checkpoint")
c.set_xlim(-0.09, 10.1)
c.set_xticks(range(11))
c.set_xlabel("DAgger round", labelpad=11)
c.set_ylim(0, max(0.016, 1.17 * max([*dtrain.values(), *dval.values()])))
c.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3f}"))
c.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 4, 5, 8, 10]))
series(c, dtrain, teal, "o")
series(c, dval, coral, "D")
fig.add_artist(mpl.lines.Line2D([0.055, 0.96], [0.155, 0.155], color=grid, lw=1, transform=fig.transFigure))
fig.text(
    0.055,
    0.102,
    f"Original BC finished at {train[1000]:.5f} training L1 (last block) and {valid[1000]:.5f} validation L1. Only the final BC checkpoint was validated in the original run.",
    fontsize=10.5,
)
fig.text(
    0.055,
    0.055,
    "BC loss uses a log scale. DAgger uses a linear scale and trains on 75% expert windows and 25% student-state corrections.",
    fontsize=10.5,
    color=text,
)
for ext in ["svg", "png"]:
    temp = Path("loss-curves.tmp." + ext)
    fig.savefig(temp, dpi=150)
    temp.replace("loss-curves." + ext)
fig.savefig("preview.png", dpi=90)
