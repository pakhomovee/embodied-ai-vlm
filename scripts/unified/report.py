"""Generate offline paired calibration report, graphs and native pixel overlays."""

import hashlib
import json
from functools import lru_cache

import cv2
import numpy as np

from scripts.geometry_fit import pixels, top
from scripts.geometry_samples import frame
from scripts.paired_arm.common import ROOT, TASKS, recorded, sides
from scripts.phase4.synthetic import exercise as motion
from scripts.verify_ta_cameras import target
from scripts.verify_ta_sim import angle_at

from . import synthetic
from .fit import OUT, m, r
from .validate import PROFILES, cfg, rays, world


def read(name):
    return json.loads((OUT / (name + ".json")).read_text())


@lru_cache(None)
def lines(t, s, first):
    return np.load(OUT / f"lines-{t}-{first}-{s}.npy")


@lru_cache(None)
def atlas(t, first):
    edges = np.load(OUT / f"tape-{t}-{first}.npz")["edges"]
    y, x = np.nonzero(edges)
    return np.c_[x, y, np.zeros(len(y))]


def overlay(a):
    t, e, v, i, s = [a[k] for k in ["task", "episode", "view", "t", "side"]]
    first = 49 if t == "sort" and e >= 49 else 0
    q = recorded(t, e, s)
    a["q"] = q[i].round(2).tolist()
    a["speed"] = round(float(np.max(abs(np.gradient(q[:, :5], axis=0)[i])) * 30), 1)
    actual = cv2.imread(str(frame(t, e, v, i)))
    pred = cv2.imread(str(OUT / "renders" / a["file"]))
    xy = np.array(
        [target(im, a["color"] == "green", v == "front")[:2] for im in [actual, pred]]
    )
    a["xy"] = xy.round(1).tolist() if np.isfinite(xy).all() else []
    c = r.cfg(t, "unified")["arm"]["ta"][s]
    a["lines"] = []
    if v == "front":
        cam = top(t, e < 49)
        p, A = m.w.fk(r.shift(q, r.timing(t)[v])[[i]], s, c)
        xyz = (
            np.array(c["pcb_center_mm"]) + m.SQUARE @ np.array(c["pcb_axes"])[:, 1:].T
        ) @ A[0].T + p[0]
        o = (
            cam[0]
            + np.array(r.cfg(t, "unified")["cameras"]["front_viewpoint_delta_m"]) * 1000
        )
        a["housing"] = [
            pixels(o + (xyz - o) * ((15 - o[2]) / (xyz[:, 2:] - o[2])), cam)
            .round(1)
            .tolist()
        ]
        a["tape"] = pixels(atlas(t, first), cam).round().astype(int).tolist()[::3]
        return
    l = lines(t, s, first)
    a["lines"] = l[(l[:, 0] == e) & (l[:, 1] == i), 2:].tolist()
    P, A, f, k = world(t, s, np.array([[e, i]]), "unified", 0)
    xy0 = rays(np.array([[[0.0, 0.0], [639, 0], [639, 479], [0, 479]]]), P, A, f, k, 0)[
        0, :, :2
    ]
    a["frustum"] = xy0.round(1).tolist()
    obj = atlas(t, first)
    uv = m.projection(obj, P[0], A[0], f, k)
    a["tape"] = (
        uv[((obj - P[0]) @ A[0, :, 2] > 10) & ((uv > 0) & (uv < [640, 480])).all(1)]
        .round()
        .astype(int)
        .tolist()
    )
    g = m.g
    ang = angle_at(cfg(t, False).arm, s, r.shift(q, r.timing(t)[v])[i, 5])
    turn = g.PIV[:3, :3] @ cv2.Rodrigues(np.array([0.0, 0.0, ang]))[0]
    a["housing"] = []
    for pts in [
        g.FIX[g.FIX[:, 2] < -94],
        g.MOV[g.MOV[:, 1] < -73] @ turn.T + g.PIV[:3, 3],
    ]:
        u = m.projection(pts, *g.optics(r.unpack(c), s), k)
        a["housing"].append(
            cv2.convexHull(u.astype("f")).reshape(-1, 2).round(1).tolist()
        )


def main():
    episodes = [
        json.loads(f.read_text()) for f in sorted((OUT / "renders").glob("*.json"))
    ]
    rows = [a for d in episodes for a in d["images"]]
    assert len(episodes) == 250 and len(rows) == 560
    stats = {}
    rng = np.random.default_rng(42)
    for t, v in sorted({(x["task"], x["view"]) for x in rows}):
        for period in (
            ["all", "early", "late"] if t == "sort" and v != "front" else ["all"]
        ):
            r0 = [
                a
                for a in rows
                if (a["task"], a["view"]) == (t, v)
                and (period == "all" or (a["episode"] < 49) == (period == "early"))
            ]
            a = np.array([x["errors"] for x in r0], float)
            keep = np.isfinite(a).all(1)
            ep = np.array([x["episode"] for x in r0])
            groups = [a[(ep == i) & keep] for i in np.unique(ep[keep])]
            vals = [
                np.median(np.vstack([groups[j] for j in ix]), 0)
                for ix in rng.integers(len(groups), size=(2000, len(groups)))
            ]
            key = f"{t}/{v}/{period}"
            stats[key] = {
                "total": len(a),
                "matched": int(sum(keep)),
                "episodes": len(groups),
                "counts": np.isfinite(a).sum(0).tolist(),
                "errors": np.percentile(a[keep], [50, 90, 100], 0).round(3).tolist(),
                "delta_ci": np.percentile(
                    np.array(vals)[:, 2] - np.array(vals)[:, 0], [2.5, 97.5]
                )
                .round(3)
                .tolist(),
            }
            print(key, stats[key], flush=True)
    rep = {k: read(k) for k in ["fit", "validation", "contact", "screen"]}
    rep["TA"] = json.loads(
        (ROOT / "experiments/records/right-checker.json").read_text()
    )["summary"]
    rep["coverage"] = {}
    for t in TASKS:
        for s in sides(t):
            q = np.vstack(
                [recorded(t, e, s) for e in range(50 if t == "lift" else 100)]
            )[:, :5]
            ta = json.loads(
                (ROOT / "experiments/records/right-checker.json").read_text()
            )["profile"]
            rep["coverage"][t + "-" + s] = {
                "total": len(q),
                "within": int(
                    ((q >= ta["min_deg"]) & (q <= ta["max_deg"])).all(1).sum()
                ),
                "range_deg": np.percentile(q, [0, 100], axis=0).tolist(),
            }
    rep["centers"] = stats
    from .checker import audit

    rep["corner_audit"] = audit()
    rep["synthetic"] = synthetic.exercise()
    rep["synthetic_motion"] = motion(temporal=True)
    rep["reconstruction"] = {
        p: json.loads(
            (ROOT / f"runs/paired-arm/reconstruction{suffix}.json").read_text()
        )
        for p, suffix in zip(PROFILES, ["", "-mount", "-unified"], strict=True)
    }
    rep["physics"] = {
        "success": {
            t: sum(d["actual"][0] == "success" for d in episodes if d["task"] == t)
            for t in TASKS
        },
        "changed": sum(a["terminal"] != a["actual"] for a in episodes),
        "peak": np.max([a["peak"] for a in episodes], 0).tolist(),
    }
    rep["hashes"] = {
        str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in [
            *(ROOT / "configs/unified").glob("*.yaml"),
            ROOT / "runs/phase4/provenance.json",
            ROOT / "runs/mount-fit/evidence.json",
        ]
    }
    from .gates import evaluate

    rep["gates"] = evaluate(rep)
    rep["adopt"] = all(
        x is True for group in rep["gates"].values() for x in group.values()
    )
    (ROOT / "experiments/records/unified.json").write_text(
        json.dumps(rep, indent=2, allow_nan=False) + "\n"
    )
    for a in rows:
        overlay(a)
    (OUT / "rows.json").write_text(json.dumps(rows, allow_nan=False))
    viewer()


def viewer():
    (OUT / "index.html").write_text(
        (ROOT / "scripts/unified/view.html")
        .read_text()
        .replace("/*ROWS*/", (OUT / "rows.json").read_text())
    )


if __name__ == "__main__":
    main()
