"""Paired cube center error on reserved recordings, with visibility denominators."""

import json
from collections import defaultdict

import numpy as np

from scripts.fit_policy_cameras import OUT, baseline
from scripts.reconstruct_station import ROOT
from scripts.report_walkthroughs import metric_key, rows, xy


def paired(values):
    a = np.asarray(values).reshape(-1, 2)
    common = np.isfinite(a).all(axis=1)
    report = {
        "total": len(a),
        "both": int(common.sum()),
        "visible": np.isfinite(a).sum(axis=0).tolist(),
    }
    if common.any():
        report.update(
            median=np.median(a[common], axis=0).round(2).tolist(),
            p90=np.percentile(a[common], 90, axis=0).round(2).tolist(),
        )
    return report


def summary(profile):
    base = {metric_key(r): r for r in baseline(profile)}
    starts = {
        (int(r["episode"]), r["side"]): int(r["jaw_start"])
        for r in rows(ROOT / "experiments/records/ta-jaw-events.csv")
        if r["task"] == "sort" and r["jaw_start"]
    }
    groups = defaultdict(list)
    tape = rows(ROOT / "runs/walkthroughs" / profile / "camera-replay/final-tape.csv")

    def key(r):
        return r["task"], int(r["episode"]), int(r["rail"]), float(r["fraction"])

    old = {key(r): r for r in tape}
    seen = set()
    for task in ("sort", "lift", "stack"):
        for r in rows(OUT / f"{profile}-{task}.csv"):
            k = metric_key(r)
            _, ep, t, view = k
            assert k not in seen and ep % 5 == 3
            seen.add(k)
            pair = (base[k], r)
            session = ("A" if ep < 49 else "B") if task == "sort" else task
            if view == "front":
                if t:
                    continue
                for color in ["red"] if task == "lift" else ["red", "green"]:
                    groups[f"{session}/top/{color}"].append(
                        [
                            float(
                                np.linalg.norm(
                                    xy(v, color, "sim") - xy(v, color, "real")
                                )
                            )
                            for v in pair
                        ]
                    )
            else:
                side = view.split("_")[0]
                color = "green" if side == "left" else "red"
                if t == 0 and side == "left":
                    for y in (390, 410, 430, 450):
                        groups[f"{session}/left/jaw"].append(
                            [
                                abs(
                                    float(v[f"real_edge{y}"]) - float(v[f"sim_edge{y}"])
                                )
                                for v in pair
                            ]
                        )
                if (ep, side) not in starts:
                    continue
                dt = t - starts[ep, side]
                phase = {-18: "approach", 2: "pickup"}.get(dt, "other")
                if phase == "other":
                    continue
                errors = []
                for v in pair:
                    errors.append(
                        float(
                            np.linalg.norm(xy(v, color, "sim") - xy(v, color, "real"))
                        )
                    )
                groups[f"{session}/{side}/{phase}"].append(errors)
        for r in rows(OUT / f"{profile}-{task}-tape.csv"):
            groups["tape/" + r["category"]].append(
                [float(v["center_error_px"] or "nan") for v in (old[key(r)], r)]
            )
    expected = {
        k for k in base if k[1] % 5 == 3 and (k[0] == "sort" or k[3] == "front")
    }
    if seen != expected:
        raise ValueError("Incomplete reserved view comparison")
    return {k: paired(v) for k, v in sorted(groups.items())}


def shipped_resets(profile):
    groups = defaultdict(list)
    for task in ("lift", "stack", "sort"):
        for r in rows(OUT / f"{profile}-{task}-resets.csv"):
            session = (
                ("A" if int(r["episode"]) < 49 else "B") if task == "sort" else task
            )
            for units in ("px", "mm"):
                pair = [float(r[f"{stage}_{units}"]) for stage in ("before", "after")]
                groups["all/" + units].append(pair)
                groups[f"{session}/{r['color']}/{units}"].append(pair)
    if len(groups["all/px"]) != 90:
        raise ValueError("Expected 90 paired cube detections per profile")
    return {
        key: {**paired(values), "improved": sum(v[1] < v[0] for v in values)}
        for key, values in groups.items()
    }


if __name__ == "__main__":
    result = {
        name: {"trial": summary(name), "shipped": shipped_resets(name)}
        for name in ("station_8490", "station_8491")
    }
    (OUT / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
