"""One fixed optical correction per Sort wrist, with no episode-dependent wrist inputs."""

import json

import cv2
import duckdb
import numpy as np
from omegaconf import OmegaConf

from scripts.geometry_samples import events, frame
from scripts.paired_arm.common import PROFILE, replay
from scripts.unified.validate import angles, m, r, rays, stat

from .extract import OUT, rows
from .overhead import pixels, top

DEST = OUT / "sessions"
DEST.mkdir(exist_ok=True, parents=True)
SIDES = ("left", "right")


def session_map():
    # Score the four dark tape strips against both camera poses without episode labels.
    pts = []
    for j, levels in enumerate(([155, 342], [212, 387])):
        for z in levels:
            line = np.zeros((100, 3))
            line[:, j] = z
            line[:, 1 - j] = (
                np.linspace(240, 360, 100) if j == 0 else np.linspace(184, 312, 100)
            )
            pts.append(line)
    coords = []
    for early in [True, False]:
        cam = top("sort", early)
        eye = (
            cam[0]
            + np.array(r.cfg("sort", "unified")["cameras"]["front_viewpoint_delta_m"])
            * 1000
        )
        coords.append(
            pixels(eye + (np.array(pts) - eye) * ((15 - eye[2]) / -eye[2]), cam).astype(
                "f"
            )
        )
    report = []
    for e in range(100):
        im = cv2.imread(str(frame("sort", e, "front", 0)), 0)
        scores = [
            float((cv2.remap(im, c, None, cv2.INTER_LINEAR) < 110).mean())
            for c in coords
        ]
        report.append(
            {
                "episode": e,
                "profile": ["sort_A", "sort_B"][np.argmax(scores)],
                "dark": scores,
            }
        )
    return report


def samples(s):
    ev = events()
    cases = replay.cases(PROFILE)
    data = []
    for e in range(100):
        if ("sort", e, s) not in ev:
            continue
        start, color = ev["sort", e, s]
        if color not in ("green", "red"):
            continue
        row = cases["sort", e]
        x, y, yaw = [float(row[color + "_" + k]) for k in ("x_m", "y_m", "yaw_rad")]
        cube = r.VERTICES @ cv2.Rodrigues(np.array([0.0, 0.0, yaw]))[0].T + [
            1000 * x,
            1000 * y,
            15,
        ]
        raw = r.read("sort", e, s + "_wrist")
        for i in range(max(start - 42, 0), min(start - 6, len(raw))):
            a = raw[i][1 if color == "red" else 2]
            if raw[i][0] or a is None or len(a[2]) < 3:
                continue
            hull = np.array(a[2], float)
            if cv2.contourArea(hull.astype("f")) < 1400:
                continue
            h = hull @ r.DIR
            pts = hull[h.argmax(0)]
            visible = ((pts > 3) & (pts < [636, 476])).all(1)
            if sum(visible) >= 5:
                data.append(np.r_[e, i, cube.ravel(), h.max(0), visible])
    return np.array(data)


def local(s, a, cal):
    return m.w.fk(angles("sort", s, a), s, cal)


def model(s):
    cal = r.cfg("sort", "unified")["arm"]["ta"][s]
    x = r.unpack(cal)
    k = cal["wrist_k1"]
    a = samples(s)
    p, A = local(s, a, cal)
    v = (a[:, 2:26].reshape(-1, 8, 3) - p[:, None]) @ A
    raw = duckdb.sql(
        f"""select episode,frame,segment_0,segment_1,segment_2,segment_3,axis,target_mm from '{OUT}/tape_observations.parquet' where task=2 and "left"={int(s == "left")} order by episode,frame,axis,target_mm"""
    ).fetchnumpy()
    tape = np.stack(list(raw.values()), 1).astype(float)
    P, B = local(s, tape, cal)
    uv = ((tape[:, 2:4] + tape[:, 4:6]) / 2)[:, None]
    g = m.g
    fixed = g.FIX[g.FIX[:, 2] < -94]
    labels = [
        q
        for q in rows("ta-wrist-landmarks.csv")
        if q["side"] == s and q["task"] == "sort"
    ]

    def coords(split):
        return np.array(
            [
                [float(q["fixed_x"]), float(q["fixed_y"])]
                for q in labels
                if q["split"] == split
            ]
        )

    anchor = np.median(coords("fit"), 0) if len(coords("fit")) else None

    def residual(z):
        u = x.copy()
        u[8:15] += z
        o, R, f = g.optics(u, s)
        h = (m.projection(v, o, R, f, k) @ r.DIR).max(1)
        d = h - a[:, 26:42]
        d = np.where(a[:, 42:58], d, np.minimum(0, d))
        xyz = rays(uv, P + B @ o, B @ R, f, k, 0)
        strip = xyz[np.arange(len(tape)), 0, tape[:, 6].astype(int)] - tape[:, 7]
        pt = m.projection(fixed, o, R, f, k)
        return d, strip, pt[(pt[:, 0] - pt[:, 1]).argmax()]

    if anchor is None:
        anchor = residual(np.zeros(7))[2]

    def metrics(z, split):
        d, b, u = residual(z)
        out = {"finger": stat(np.linalg.norm(coords("test") - u, axis=1))}
        for name, ids, y in [
            ("outline", a[:, 0], abs(d).mean(1)),
            ("tape", tape[:, 0], abs(b)),
        ]:
            for early in (True, False):
                use = (ids % 5 == split) & ((ids < 49) == early)
                out[name + ("A" if early else "B")] = stat(y[use])
        return out

    def weights(ids):
        mask = ~np.isin(ids % 5, [1, 3]) & ~np.isin(ids, [4, 8, 18, 26, 29, 54, 82])
        w = np.zeros(len(ids))
        for early in (True, False):
            use = mask & ((ids < 49) == early)
            ix, inv, n = np.unique(ids[use], return_inverse=True, return_counts=True)
            w[use] = 0.5 / len(ix) / n[inv]
        return w

    scales = np.array([1.0, 1.0, 1.0, 0.8, 0.8, 0.8, 1.0])

    def fit(strength):
        base = np.r_[
            np.repeat(weights(a[:, 0]) / 16, 16),
            weights(tape[:, 0]) * strength,
            2.0,
            2.0,
        ]

        def fun(z):
            d, b, u = residual(z * scales)
            return np.r_[d.ravel() / 16, b / 4, (u - anchor) / 5]

        z = np.zeros(7)
        for _ in range(9):
            y = fun(z)
            J = np.stack([(fun(z + h * 0.01) - y) * 100 for h in np.eye(7)], 1)
            w = base / np.hypot(1, y)
            H = J.T @ (w[:, None] * J) + np.eye(7) * 0.08
            rhs = J.T @ (w * (J @ z - y))
            for _step in range(60):
                for i in range(len(z)):
                    z[i] = np.clip(z[i] + (rhs[i] - H[i] @ z) / H[i, i], -1, 1)
        return z * scales

    models = {
        "baseline": np.zeros(7),
        "cubes": fit(0),
        "balanced": fit(0.5),
        "tape": fit(2),
    }
    val = {key: metrics(z, 1) for key, z in models.items()}

    def score(key):
        return np.mean(
            [
                val[key][name][i] / val["baseline"][name][i]
                for name in ("outlineA", "outlineB", "tapeA", "tapeB")
                for i in (1, 2)
            ]
        )

    pick = min(list(models)[1:], key=score)
    result = x.copy()
    result[8:15] += models[pick]
    return m.w.update(result), {
        "selected": pick,
        "validation": val,
        "parameters": {k: v.tolist() for k, v in models.items()},
        "reserved": {k: metrics(models[k], 3) for k in ("baseline", pick)},
    }


if __name__ == "__main__":
    mapping = session_map()
    print(
        "mismatches",
        [x for x in mapping if (x["episode"] < 49) != (x["profile"] == "sort_A")],
    )
    report = {"sessions": mapping}
    cfg = r.cfg("sort", "unified")
    for s in SIDES:
        update, report[s] = model(s)
        cfg["arm"]["ta"][s].update(update)
        print(s, report[s]["selected"], report[s]["reserved"], flush=True)
    (DEST / "fit.json").write_text(json.dumps(report, indent=2))
    (DEST / "sort.yaml").write_text(OmegaConf.to_yaml(cfg))
