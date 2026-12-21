"""Publish paired scores with episode resampling, trajectory tables and interactive overlays."""

import json
from pathlib import Path

import cv2
import numpy as np

from scripts.geometry_fit import pixels
from scripts.geometry_samples import events
from scripts.phase4.benchmark import split, summary
from scripts.phase4.tables import save
from scripts.phase4b.measure import velocity
from scripts.phase4b.track import TRACK, dist, keys, r, roles

from .frames import path, times
from .masks import OUT, ROOT, get

NEW = OUT / "v4"


def projection(x, c, t, idx):
    # Same native projection convention as Phase 4b. Only draw physically forward rays.
    name, eye, A, f, k = c
    p = r.shift(x[:, :3] * 1000, r.timing(t)[name])[idx]
    R = r.matrix(x[idx, 3:7])
    world = r.VERTICES @ R.transpose(0, 2, 1) + p[:, None]
    if name == "front":
        origin = eye[idx, None]
        rays = world - origin
        return pixels(origin + rays * (15 - origin[:, :, 2:]) / rays[:, :, 2:], k[0])
    rays = (world - eye[idx, None]) @ A[idx]
    uv = rays[:, :, :2] / np.maximum(rays[:, :, 2:], 10)
    uv = uv * f * (1 + k * np.minimum((uv * uv).sum(2, keepdims=True), 0.25)) + [
        320,
        240,
    ]
    uv[rays[:, :, 2].min(1) < 10] = np.nan
    return uv


def hull(x):
    if not np.isfinite(x).all():
        return []
    return cv2.convexHull(x.astype("f"))[:, 0].round(1).tolist()


def paired(rows, j):
    use = np.isfinite(rows[:, j : j + 2]).all(1)
    a = rows[use]
    if not len(a):
        return {}
    episodes = np.unique(a[:, -1])
    changes = np.array(
        [
            np.median(a[a[:, -1] == e, j + 1]) - np.median(a[a[:, -1] == e, j])
            for e in episodes
        ]
    )
    boots = np.random.default_rng(42).choice(changes, (2000, len(changes)))
    return {
        "n": len(a),
        "before": summary(a[:, j]),
        "after": summary(a[:, j + 1]),
        "episodes": len(changes),
        "improved": int(sum(changes < 0)),
        "paired_episode_change95": np.percentile(np.median(boots, 1), [2.5, 50, 97.5])
        .round(2)
        .tolist(),
    }


def metrics(t, role, s, episodes):
    base = []
    quality = []
    n_pair = []
    wrist = s + "_wrist" if t == "sort" else "wrist"
    for e in episodes:
        file = f"{t}-{e}.npz"
        a = np.load(TRACK / file)
        b = np.load(NEW / file)
        x = a[role]
        y = b[role]
        g = a[s]
        mask = (
            dist(x[:, :3] - g[:, :3] - r.matrix(g[:, 3:7]) @ [0.014, 0, -0.098]) < 0.085
        )
        visible = mask & a[role + "_visible"].any(1)
        quality.extend(np.c_[x[visible, 7], y[visible, 7]])
        top = b[role + "_front"]
        w = b[role + "_" + wrist]
        # Partial views use one fixed mask, defined with the previous observations.
        partial = mask & ((a[role + "_floor"][:, 4] == 0) | (w[:, 6] > 0))
        n_pair.extend(np.c_[b[role + "_visible"][visible]])
        base.append(np.c_[top, w, partial, np.full(len(x), e)])
    scores = np.vstack(base)
    Q = np.array(quality)
    actual = np.array(n_pair)
    report = {
        "visible": len(Q),
        "old_ab": int(sum(Q[:, 0] < 2)),
        "new_ab": int(sum(Q[:, 1] < 2)),
        "two_view": int(sum((actual.sum(1) >= 2) & (Q[:, 1] == 0))),
    }
    for name, v in [("all", scores), ("partial", scores[scores[:, -2] == 1])]:
        report[name] = {}
        for cam, j in [("top", 0), ("wrist", 11)]:
            report[name][cam] = {
                label: paired(v, j + k)
                for label, k in [
                    ("original", 0),
                    ("omit", 2),
                    ("blind", 4),
                    ("resegmented", 7),
                    ("blind_resegmented", 9),
                ]
            }
    return report


def export():
    index = {}
    groups = []
    ev = events()
    (OUT / "series").mkdir(exist_ok=True)
    for t, e in keys():
        file = f"{t}-{e}.npz"
        cams, _ = r.cameras(t, e, "unified")
        old = dict(np.load(TRACK / file))
        new = dict(np.load(NEW / file))
        n = len(new["red"])
        ix = np.arange(n)
        ids = np.array(times(t, e, n))
        raw = [r.read(t, e, "front"), *[get(t, e, c[0]) for c in cams[1:]]]
        data = {}
        for role in roles(t):
            s = "left" if role == "green" and t == "sort" else "right"
            v = s + "_wrist" if t == "sort" else "wrist"
            x = old[role]
            y = new[role]
            assert x.shape == y.shape and np.isfinite(y[y[:, 7] < 2]).all()
            retained = x if t == "stack" and role == "green" else y
            groups.append(
                {
                    "recommended_pose": retained[:, :7],
                    "recommended_grade": retained[:, 7],
                    "task_id": ix * 0 + ["lift", "stack", "sort"].index(t),
                    "episode": ix * 0 + e,
                    "frame": ix,
                    "time_s": ix / 30,
                    "green": ix * 0 + int(role == "green"),
                    "pose": y[:, :7],
                    "grade": y[:, 7],
                    "uncertainty": y[:, 8:10],
                    "velocity": velocity(y),
                    "previous": x[:, :7],
                    "previous_grade": x[:, 7],
                    "top": new[role + "_front"],
                    "wrist": new[role + "_" + v],
                    "blocked": new[role + "_blind"],
                }
            )
            traces = np.c_[x[:, :3] * 1000, x[:, 7], y[:, :3] * 1000, y[:, 7]]
            views = {}
            for j, c in enumerate(cams):
                a, b = [projection(track, c, t, ids) for track in (x, y)]
                vi = []
                for l, i in enumerate(ids):
                    assert path(t, e, i, c[0]).exists()
                    m = raw[j][i][1 if role == "red" else 2]
                    vi.append([hull(a[l]), hull(b[l]), m[1] if m else [], raw[j][i][0]])
                views[c[0]] = vi
            data[role] = {
                "traces": np.where(np.isfinite(traces), traces.round(2), None).tolist(),
                "views": views,
                "wrist": v,
                "start": ev.get((t, e, s), (0,))[0],
            }
        key = f"{t}-{e}"
        index[key] = list(data)
        (OUT / f"series/{key}.js").write_text(
            "display("
            + json.dumps(
                {"key": key, "frames": ids.tolist(), "objects": data}, allow_nan=False
            )
            + ")"
        )
    save(OUT / "cube_trajectories.parquet", groups)
    return index


def main():
    report = {}
    for t, role, s in [
        ("sort", "green", "left"),
        ("sort", "red", "right"),
        ("stack", "red", "right"),
        ("stack", "green", "right"),
        ("lift", "red", "right"),
    ]:
        for part in ("validation", "reserved"):
            episodes = [e for task, e in keys() if task == t and split(e) == part]
            label = f"{t}-{role}-{part}"
            entry = metrics(t, role, s, episodes)
            report[label] = entry
            if part == "reserved":
                print(
                    label,
                    entry["visible"],
                    entry["old_ab"],
                    entry["new_ab"],
                    entry["two_view"],
                    flush=True,
                )
                for c, d in entry["partial"].items():
                    print(
                        c,
                        [
                            (k, v["n"], v["before"][1], v["after"][1])
                            for k, v in d.items()
                            if v
                        ],
                        flush=True,
                    )
    (ROOT / "experiments/records/occlusion.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    index = export()
    (OUT / "index.html").write_text(Path(__file__).with_name("viewer.html").read_text())
    (OUT / "catalog.js").write_text("const catalog=" + json.dumps(index) + ";")


if __name__ == "__main__":
    main()
