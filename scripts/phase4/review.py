"""Generate strips from original recordings only. No fitted or simulated state."""

import json

import cv2
import numpy as np

from scripts.phase4.extract import OUT, read, rows

DIR = OUT / "review"


def generate():
    DIR.mkdir(exist_ok=True, parents=True)
    jaw = rows("ta-jaw-events.csv")
    labels = []
    for group, (task, side) in enumerate(
        [("lift", "right"), ("stack", "right"), ("sort", "right"), ("sort", "left")]
    ):
        pool = [r for r in jaw if r["task"] == task and r["side"] == side]
        priority = (
            [1]
            if task == "lift"
            else ([19, 63] if task == "stack" else [8, 23, 28, 29, 4, 18, 26, 54, 82])
        )
        order = list(
            dict.fromkeys(
                priority
                + [int(r["episode"]) for r in pool if int(r["episode"]) % 5 == 3]
                + list(range(len(pool)))
            )
        )
        strip = []
        for i in order[:25]:
            r = pool[i]
            view = side + "_wrist" if task == "sort" else "wrist"
            front, wrist = [read(task, i, v, True) for v in ("front", view)]
            t = int(r["jaw_start"] or len(front) // 2)
            ts = np.clip(t + np.array([-18, -4, 6, 20]), 0, len(front) - 1)
            labels.append(
                {"task": task, "episode": i, "side": side, "frames": ts.tolist()}
            )
            row = np.hstack([np.hstack((front[j], wrist[j])) for j in ts])
            row = cv2.copyMakeBorder(row, 1, 1, 38, 0, cv2.BORDER_CONSTANT)
            cv2.putText(row, str(i), (3, 39), 0, 0.55, (255, 255, 255))
            for x in [230, 422, 614]:
                row[:, x] = 255
            strip.append(row)
        for k in (0, 13):
            cv2.imwrite(str(DIR / f"{group}-{k}.png"), np.vstack(strip[k : k + 13]))
    (DIR / "samples.json").write_text(json.dumps(labels))


if __name__ == "__main__":
    generate()

# Visual interpretation of original-only strips, in review order. m = marked
# face visible, p = plain/mark illegible, e = only an edge, x = no target.
# Last character grades apparent co-motion over the whole interval (Y/?/N).
CODES = [
    "mmmm? mmmmY ppppY ppppY mmmmY ppppY ppppY ppppY pmmmY pmmmY pmmmY mmmmY mmmmY ppppY pppp? ppppY mmmmY ppppY mmmmY mmmmY ppppY ppppY ppppY mmmmY ppppY",
    "xxxxN mmmmY mmmmY mmmmY mmmmY ppppY ppppY ppppY mmmmY ppppY ppppY mmmmY mmmmY ppppY ppppY ppppY ppppY mmmmY mmmmY ppppY ppppY mmmmY mmmmY mmmmY mmmmY",
    "ppppY emmmY ppppY xxxxN ppppY mmmmY mmmmY emmmY xpppY ppppY epppY emmmY ppppY xpppY mmmmY epppY pmmmY emmmY emppY epppY epppY xpppY emmmY emmmY epppY",
    "mmpp? mmmmY ppppY xxxxN ppppY mmmmY mmmmY mmmmY ppppY mmmmY pmmmY ppppY ppee? mmppY ppppY emmmY mmmmY ppppY ppppY epppY ppppY ppppY mmmmY ppppY ppppY",
]


def annotations():
    import csv

    from scripts.phase4.extract import EV

    samples = json.loads((DIR / "samples.json").read_text())
    with (EV / "phase4-review.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "task",
                "episode",
                "side",
                "frame",
                "wrist_evidence",
                "interval_comotion",
                "reviewer",
            ]
        )
        for r, code in zip(samples, " ".join(CODES).split(), strict=True):
            for t, mark in zip(r["frames"], code[:4], strict=True):
                writer.writerow(
                    [
                        r["task"],
                        r["episode"],
                        r["side"],
                        t,
                        mark,
                        code[-1],
                        "assistant_visual",
                    ]
                )
