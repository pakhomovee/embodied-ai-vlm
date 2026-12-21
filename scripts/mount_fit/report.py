"""Summarize paired pre-contact detections, resampling whole episodes."""

import json

import numpy as np

from .evidence import OUT, ROOT


def main():
    fit = json.loads((OUT / "fit.json").read_text())
    rows = [
        a
        for f in sorted((OUT / "renders").glob("*.json"))
        for a in json.loads(f.read_text())
    ]
    assert len(rows) == 560 and all(
        (OUT / "renders" / a["file"]).exists() for a in rows
    )
    stats = {}
    rng = np.random.default_rng(42)
    for t, v in sorted({(x["task"], x["view"]) for x in rows}):
        for period in (
            ["all", "early", "late"] if t == "sort" and v != "front" else ["all"]
        ):
            r = [
                x
                for x in rows
                if (x["task"], x["view"]) == (t, v)
                and (period == "all" or (x["episode"] < 49) == (period == "early"))
            ]
            pairs = [x for x in r if None not in x["errors"]]
            a = np.array([x["errors"] for x in pairs])
            ep = np.array([x["episode"] for x in pairs])
            groups = [a[ep == e] for e in np.unique(ep)]
            draws = [
                np.diff(np.median(np.vstack([groups[i] for i in ix]), 0))[0]
                for ix in rng.integers(len(groups), size=(2000, len(groups)))
            ]
            key = f"{t}/{v}/{period}"
            stats[key] = {
                "total": len(r),
                "paired": len(pairs),
                "episodes": len(groups),
                "median_p90_max": np.percentile(a, [50, 90, 100], 0).round(3).tolist(),
                "delta_ci": np.percentile(draws, [2.5, 97.5]).round(2).tolist(),
            }
            print(key, stats[key])
            if period == "all" and "wrist" in v:
                sample = min(
                    pairs, key=lambda x: abs(x["errors"][0] - np.median(a[:, 0]))
                )
                print("example", sample["file"], sample["errors"])
    fit["centers"] = stats
    fit["reconstruction"] = {
        k: json.loads(
            (ROOT / "runs/paired-arm" / f"reconstruction{suffix}.json").read_text()
        )
        for k, suffix in [("before", ""), ("after", "-mount")]
    }
    fit["photos"] = json.loads((OUT / "evidence.json").read_text())["photos"]
    (ROOT / "experiments/records/mount-fit.json").write_text(
        json.dumps(fit, indent=2) + "\n"
    )
    html = (ROOT / "scripts/mount_fit/view.html").read_text()
    (OUT / "index.html").write_text(html.replace("/*ROWS*/", json.dumps(rows)))


if __name__ == "__main__":
    main()
