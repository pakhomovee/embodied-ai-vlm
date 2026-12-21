"""Generate the desktop viewer and machine-readable gate decisions."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.phase4.benchmark import summary

from .colliders import DIR
from .render import MEDIA, MODES
from .track import OUT, TRACK, keys, r


def records(name):
    return [json.loads(v) for v in (OUT / (name + ".jsonl")).read_text().splitlines()]


def paired(a, b):
    v = np.array([a, b], float).T
    v = v[np.isfinite(v).all(1)]
    if not len(v):
        return {"n": 0}
    d = v[:, 1] - v[:, 0]
    boot = np.median(np.random.default_rng(42).choice(d, (2000, len(d))), axis=1)
    return {
        "n": len(d),
        "base": summary(v[:, 0]),
        "candidate": summary(v[:, 1]),
        "improved": int(sum(d < 0)),
        "paired_ci": np.percentile(boot, [2.5, 50, 97.5]).round(3).tolist()
        if len(d) >= 3
        else None,
    }


def diagnostics(t, s, role, base, trial):
    def group(data):
        return [
            v
            for v in data
            if v["task"] == t
            and v["side"] == s
            and v["role"] == role
            and v["split"] == "reserved"
        ]

    a, b = group(base), group(trial)
    assert [v["episode"] for v in a] == [v["episode"] for v in b]
    w = s + "_wrist" if t == "sort" else "wrist"
    top = []
    wrist = []
    for v in a:
        with np.load(TRACK / f"{t}-{v['episode']}.npz") as f:
            top.extend(f[role + "_front"][:, 1])
            wrist.extend(f[role + "_" + w][:, 1])
    d = {
        "visible": sum(v["visible"] for v in a),
        "reliable": sum(v["reliable"] for v in a),
        "top": summary(top),
        "wrist": summary(wrist),
        "initial_jitter": summary([v["initial_jitter"][1] for v in a]),
    }
    d["coverage"] = round(d["reliable"] / d["visible"], 4)
    for k in [
        "position",
        "rotation",
        "jaw",
        "arm",
        "pre_error",
        "transport_error",
        "table_motion",
    ]:
        d[k] = paired([v[k][1] for v in a], [v[k][1] for v in b])
    d["gates"] = {
        "coverage": d["coverage"] >= 0.8,
        "top": d["top"][1] <= 3 and d["top"][2] <= 7,
        "wrist": d["wrist"][1] <= (25 if s == "left" else 12),
        "jitter": d["initial_jitter"][1] <= 1,
    }
    return d


def images(rows):
    results = {}
    coverage = {}
    for task, s, period in [
        ("sort", "left", "A"),
        ("sort", "left", "B"),
        ("sort", "right", "A"),
        ("sort", "right", "B"),
        ("lift", "right", ""),
        ("stack", "right", ""),
    ]:
        group = [
            v
            for v in rows
            if v["task"] == task
            and v["s"] == s
            and v["view"] != "front"
            and v["e"] % 5 == 3
            and v["dt"] in (-24, -18, -12, -8)
            and (not period or (v["e"] < 49) == (period == "A"))
            and not v["repeat"]
        ]
        x = np.array([v["errors"] for v in group], float)
        valid = np.isfinite(x).all(1)
        name = f"{task} {s} {period}".strip()
        results[name] = [summary(y) for y in x[valid].T]
        ep = np.array([v["e"] for v in group])[valid]
        seq = np.array([np.median(x[valid][ep == e], 0) for e in np.unique(ep)])
        coverage[name] = {
            "available": len(group),
            "matched": int(sum(valid)),
            "grade_ab": int(
                sum(v["quality"] < 2 and ok for v, ok in zip(group, valid, strict=True))
            ),
            "paired_trial": paired(seq[:, 4], seq[:, 5]),
        }
    return results, coverage


def sample(rows):
    tiles = []
    for e, i in [(8, 252), (23, 214), (28, 317)]:
        row = next(
            v
            for v in rows
            if v["task"] == "sort"
            and v["e"] == e
            and v["view"] == "left_wrist"
            and v["i"] == i
        )
        panels = np.hsplit(cv2.imread(str(MEDIA / row["file"])), 6)
        pictures = [panels[0], panels[1], panels[5], cv2.imread(str(DIR / row["file"]))]
        band = np.zeros((282, 1280, 3), np.uint8)
        for k, img in enumerate(pictures):
            text = [
                f"Sort {e} / {i}   Recording",
                "Frozen cube",
                "Free physics",
                "Lower friction",
            ][k]
            if k:
                text += "   {:.1f} px".format(row["errors"][[0, 0, 4, 5][k]])
            cv2.putText(
                band, text, (k * 320 + 8, 26), 0, 0.54, (255, 255, 255), 1, cv2.LINE_AA
            )
            band[42:, k * 320 : k * 320 + 320] = cv2.resize(
                img, (320, 240), interpolation=cv2.INTER_AREA
            )
        tiles.append(band)
    cv2.imwrite(str(OUT / "examples.jpg"), np.vstack(tiles))


def main():
    base = records("physics_metrics")
    trial = records("trial_metrics")
    runs = json.loads((OUT / "runs.json").read_text())
    episodes = {}
    rows = []
    changes = {}
    assert len(runs) == 500
    for t, e in keys():
        x, y = [v for v in runs if v["task"] == t and v["episode"] == e]
        d = {
            "base": x["terminal"],
            "trial": y["terminal"],
            "errors": [
                v["first_mismatch"]
                for v in base
                if v["task"] == t and v["episode"] == e
            ],
        }
        source = DIR / f"{t}-{e}.json"
        if source.exists():
            d.update(json.loads(source.read_text()))
            rows.extend(d["samples"])
        episodes[f"{t}-{e}"] = d
    for t in ("sort", "lift", "stack"):
        a = [
            (v["episode"], v["terminal"][0] == "success")
            for v in runs
            if v["task"] == t
        ]
        changes[t] = {
            "before": sum(x[1] for x in a[::2]),
            "after": sum(x[1] for x in a[1::2]),
            "lost": [
                x[0] for x, y in zip(a[::2], a[1::2], strict=True) if x[1] and not y[1]
            ],
            "gained": [
                x[0] for x, y in zip(a[::2], a[1::2], strict=True) if y[1] and not x[1]
            ],
        }
    results, coverage = images(rows)
    groups = {}
    for t, s, role in [
        ("sort", "left", "green"),
        ("sort", "right", "red"),
        ("stack", "right", "green"),
        ("stack", "right", "red"),
        ("lift", "right", "red"),
    ]:
        groups[f"{t}-{s}-{role}"] = diagnostics(t, s, role, base, trial)
    sample(rows)
    page = Path(__file__).with_name("viewer.html").read_text()
    (OUT / "index.html").write_text(
        page.replace(
            "__DATA__",
            json.dumps({"episodes": episodes, "results": results}, allow_nan=False),
        )
    )
    robust = {}
    if (OUT / "perturbations.jsonl").exists():
        data = records("perturbations")
        assert len(data) == 1090
        for t in changes:
            variants = [x for x in data if x["task"] == t and x["variant"] != "repeat"]
            robust[t] = {
                "n": len(variants),
                "flips": sum(v["changed"] for v in variants),
                "peak_mm": summary([v["peak_mm"] for v in variants]),
            }

    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    files = [
        *sorted((r.ROOT / "configs/unified").glob("*.yaml")),
        OUT / "runs.json",
        r.ROOT / "runs/phase4/provenance.json",
        *sorted(Path(__file__).parent.glob("*.py")),
    ]
    mat = {
        "adopt": False,
        "reasons": [
            "Reconstruction coverage and held-out projection fail",
            "Sort regressions",
        ],
        "groups": groups,
        "outcomes": changes,
        "robustness": robust,
        "image_modes": MODES + ["low_cube"],
        "images": results,
        "coverage": coverage,
        "material_static_dynamic": {"base": [0.9, 0.8], "trial": [0.63, 0.56]},
        "excursion": json.loads((OUT / "excursion.json").read_text()),
        "timing_candidates": json.loads((OUT / "timing.json").read_text()),
        "screen": json.loads((OUT / "screen.json").read_text()),
        "hashes": {p.name: digest(p) for p in files},
        "seed": 42,
        "run_seed": 9000000,
        "unverified": [
            "absolute pose",
            "first physical contact",
            "forces",
            "release and slip recall",
            "action semantics",
        ],
    }
    (r.ROOT / "experiments/records/phase4b.json").write_text(
        json.dumps(mat, indent=2, allow_nan=False)
    )
    print(len(rows), changes, robust)
    for k, v in results.items():
        print(k, [x[1] for x in v])


if __name__ == "__main__":
    main()
