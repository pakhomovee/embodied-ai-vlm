"""Validate all offline calibration refits and produce the numerical appendix."""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
JOINTS = ["Pan", "Shoulder lift", "Elbow", "Wrist flex", "Wrist roll"]
rows = {}
for path in ("fits.jsonl", "alternate.jsonl"):
    for line in (HERE / path).read_text().splitlines():
        side, mode, key, r = json.loads(line)
        if isinstance(key, list):
            key = tuple(key)
        group = rows.setdefault((side, mode), {})
        assert key not in group and r["status"] > 0 and np.isfinite(r["x"]).all(), (
            side,
            mode,
            key,
        )
        group[key] = r


def num(x):
    return f"{x:+.2f}".replace("-", "−")


def table(headers, values):
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "---|" * len(headers))
    for row in values:
        lines.append("| " + " | ".join(map(str, row)) + " |")
    lines.append("")


lines = [
    "# Angular correction estimates in degrees",
    "",
    "See the [study](reliability.md) for the camera assumptions, sampling design and limits of these estimates. Intervals show the central 95% of episode resamples. Zero tests show the change in median validation error after fixing only that angle at zero and refitting the others. Positive values mean worse agreement.",
    "",
]
for s in ("right", "left"):
    lines += ["## " + s.title() + " arm", ""]
    for title, mode, baseline, profile in [
        ("Fixed camera center", "boot", "base", "profile"),
        ("Movable camera center", "boot_free", "free", "free_profile"),
    ]:
        lines += ["### " + title, ""]
        fits = rows[s, mode]
        assert set(fits) == set(range(500))
        x = np.array([fits[i]["x"] for i in range(500)])[:, :5]
        base = rows[s, baseline][0]
        lo, med, hi = np.percentile(x, [2.5, 50, 97.5], axis=0)
        values = []
        for j, joint in enumerate(JOINTS):
            zero = rows[s, profile][j, 0]
            delta = np.subtract(zero["held"], base["held"])
            values.append(
                [
                    joint,
                    num(base["x"][j]),
                    num(med[j]),
                    num(lo[j]) + " to " + num(hi[j]),
                    num(delta[0]),
                    num(delta[1]),
                ]
            )
        table(
            ["Joint", "Refit", "Median", "Resample interval", "Zero Δ mm", "Zero Δ px"],
            values,
        )
        corr = np.corrcoef(x.T)[2]
        lines += [
            f"Elbow correlations with shoulder lift and wrist flex were {num(corr[1])} and {num(corr[3])}. {sum(x[:, 2] < -11.9999)} of 500 elbow estimates reached the −12° bound.",
            "",
        ]
        values = []
        for (j, v), r in rows[s, profile].items():
            if j == 2 and v % 2 == 0:
                values.append(
                    [
                        num(v),
                        num(r["x"][1]),
                        num(r["x"][3]),
                        *(f"{a:.2f}" for a in r["held"]),
                    ]
                )
        table(
            ["Fixed elbow", "Refitted lift", "Refitted flex", "Pinch mm", "Wrist px"],
            values,
        )
    lines += ["### Separate fits", ""]
    table(
        ["Group", "Episodes", "Wrist frames", *JOINTS],
        [
            [k, r["n"], r["frames"], *map(num, r["x"][:5])]
            for k, r in rows[s, "task"].items()
        ],
    )
    table(
        ["Fitted on", "Evaluated on", "Pinch mm", "Wrist px"],
        [
            [k, d, *[f"{v:.2f}" for v in metrics]]
            for k, r in rows[s, "task"].items()
            for d, metrics in r["held"].items()
        ],
    )
    table(
        ["Assumption", *JOINTS, "Pinch mm", "Wrist px"],
        [
            [label, *map(num, r["x"][:5]), *[f"{v:.2f}" for v in r["held"]]]
            for label, k in [
                ("Fixed", "base"),
                ("Movable", "free"),
                ("No fingertip labels", "no_tips"),
                ("Wider bounds", "wide"),
            ]
            for r in rows[s, k].values()
        ],
    )
(HERE / "estimates.md").write_text("\n".join(lines))
print(sum(map(len, rows.values())), "fits checked")
