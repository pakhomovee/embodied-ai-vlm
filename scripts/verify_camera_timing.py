"""Cross-check the runtime scheduler against per-command observations from the TA archive."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from so101.simulator.timing import CameraBuffer, bootstrap, recorded_runs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/records/camera-diagnostic"


def reference():
    # The independent session audit joins command_sent to its preceding
    # measurement and input probe. No clustering of intervening checks.
    with ZipFile(Path.home() / "Downloads/ta-session-20261217.zip") as archive:
        from scripts.ta_session_audit import OUT as folder
        from scripts.ta_session_audit import timing

        folder.mkdir(exist_ok=True, parents=True)
        timing(archive)
    groups = defaultdict(list)
    with (folder / "timing.csv").open() as f:
        for r in csv.DictReader(f):
            groups[int(r["run"]), r["arm"]].append(
                [
                    float(r[k + "_s"])
                    for k in ["measurement", "front_arrival", "wrist_arrival", "sent"]
                ]
            )
    out = {}
    for run, arm in groups:
        if arm != "right_arm":
            continue
        right = np.array(groups[run, arm])
        if (run, "left_arm") in groups:
            left = np.array(groups[run, "left_arm"])
            assert np.array_equal(left[:, :2], right[:, :2])
            right = np.column_stack(
                [right[:, :2], left[:, 2], right[:, 2], left[:, 3], right[:, 3]]
            )
        out[run] = right * 1e3
    return out


def evaluate(trace):
    # A unique synthetic observation at each physics tick identifies the
    # actual raster acquisition state even if the frame metadata is wrong.
    b = CameraBuffer(trace, 240)
    tick = -1
    rows = []
    rendered = []
    for i, stop in enumerate(b.measure_ticks):
        while tick < stop:
            tick += 1
            b.capture(
                tick,
                lambda views, t=tick: {
                    v: np.array([t, trace.views.index(v)]) for v in views
                },
            )
        b.select(i)
        m = b.metadata()
        images = b.images()
        for j, v in enumerate(trace.views):
            assert images[v][1] == j and images[v][0] == m["views"][v]["render_tick"]
        rendered.append([images[v][0] for v in trace.views])
        rows.append(
            [
                m["measurement_us"],
                *[m["views"][v]["arrival_us"] for v in trace.views],
                *m["send_us"],
            ]
        )
    assert not b.pending
    return np.array(rows) / 1000, np.array(rendered) * 1000 / 240


def quantiles(x):
    return np.percentile(x, [50, 95]).tolist()


def summarize(samples, views):
    sources = [r[:, 1 : 1 + len(views)] for r in samples]
    repeated = [abs(np.diff(s, axis=0)) < 1 for s in sources]
    flags = np.vstack(repeated)
    ages = np.vstack([r[:, :1] - s for r, s in zip(samples, sources, strict=True)])
    delta = np.vstack([np.abs(s[:, 1:] - s[:, :1]) for s in sources])
    out = {}
    for j, v in enumerate(views):
        blocks = np.concatenate(
            [
                np.diff(np.r_[0, np.flatnonzero(~f[:, j]) + 1, len(f) + 1])
                for f in repeated
            ]
        )
        out[v] = {
            "repeat_count": int(flags[:, j].sum()),
            "transitions": len(flags),
            "repeat_pct": 100 * flags[:, j].mean(),
            "age_ms": quantiles(ages[:, j]),
            "streak_steps": quantiles(blocks),
            "longest_streak": int(max(blocks)),
        }
        if j:
            out[v]["top_skew_ms"] = quantiles(delta[:, j - 1])
    out["all_repeat_pct"] = 100 * flags.all(1).mean()
    out["period_ms"] = quantiles(np.concatenate([np.diff(r[:, 0]) for r in samples]))
    return out


def main():
    ref = reference()
    report = {}
    timeline = {}
    for task in ("lift", "stack", "sort"):
        runs = recorded_runs(task)
        actual = []
        expected = []
        errors = []
        ticks = []
        held = []
        folds = {}
        for run, trace in runs.items():
            n = len(trace.views)
            sim, rendered = evaluate(trace)
            raw = ref[run]
            columns = [raw[:, 0]]
            for j in range(1, n + 1):
                ids = np.r_[0, np.cumsum(np.diff(sim[:, j]) != 0)]
                columns.extend(
                    [
                        raw[:, 0] - raw[:, j],
                        sim[:, 0] - sim[:, j],
                        ids,
                        sim[:, j] - rendered[:, j - 1],
                    ]
                )
            timeline[run] = {
                "task": task.title(),
                "views": ["Top", "Left wrist", "Right wrist"]
                if n == 3
                else ["Top", "Right wrist"],
                "rows": np.column_stack(columns).round(4).tolist(),
            }
            actual.append(sim)
            expected.append(raw)
            err = abs(raw - sim)
            assert np.max(err[:, [0, *range(n + 1, 2 * n)]]) < 0.001
            errors.append(err[:, 1 : n + 1])
            assert np.array_equal(
                abs(np.diff(raw[:, 1 : n + 1], axis=0)) < 1,
                np.diff(sim[:, 1 : n + 1], axis=0) == 0,
            )
            valid = sim[:, 1 : n + 1] >= 0
            ticks.extend((sim[:, 1 : n + 1] - rendered)[valid].tolist())
            other = {k: v for k, v in runs.items() if k != run}
            held.extend(
                [
                    np.column_stack([s.clock[:, 1], s.sources]) / 1000
                    for s in (
                        bootstrap(other, run * 100 + i, len(trace.clock))
                        for i in range(32)
                    )
                ]
            )
            folds[run] = {
                "logged": summarize([raw], trace.views),
                "statistical_held_out": summarize(held[-32:], trace.views),
            }
        views = next(iter(runs.values())).views
        errors = np.vstack(errors)
        report[task] = {
            "observations": sum(map(len, actual)),
            "runs": list(runs),
            "folds": folds,
            "logged": summarize(expected, views),
            "replay": summarize(actual, views),
            "statistical_held_out": summarize(held, views),
            "max_arrival_difference_ms": dict(
                zip(views, errors.max(0).tolist(), strict=True)
            ),
            "render_lag_ms": quantiles(ticks),
            "max_render_lag_ms": max(ticks),
        }
    assert len(ref) == sum(len(r["runs"]) for r in report.values()) == 17
    output = ROOT / "runs/camera-timing"
    output.mkdir(exist_ok=True, parents=True)
    html = Path(__file__).with_name("camera_timing.html").read_text()
    (output / "index.html").write_text(html.replace("/*DATA*/", json.dumps(timeline)))
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "timing-validation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    for k, r in report.items():
        print(k, r["max_arrival_difference_ms"], r["render_lag_ms"])
        for name in ["logged", "replay", "statistical_held_out"]:
            print(
                name,
                [
                    (
                        v,
                        round(t["repeat_pct"], 3),
                        np.round(t["age_ms"], 2),
                        np.round(t.get("top_skew_ms", []), 2),
                    )
                    for v, t in r[name].items()
                    if isinstance(t, dict)
                ],
            )


if __name__ == "__main__":
    main()
