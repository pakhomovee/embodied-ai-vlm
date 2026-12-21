"""Fit rigid, shared hardware on independent table anchors. All geometry in mm."""

import json

import numpy as np
from omegaconf import OmegaConf

from scripts.mount_fit import fit as m
from scripts.paired_arm.common import ROOT, TASKS, recorded, sides

from .archive import OUT, r


def load(t, s):
    return np.vstack(
        [np.load(OUT / f"{t}-{i}.npz")[s] for i in range(50 if t == "lift" else 100)]
    )


def angles(t, s, a, dt=0):
    v = s + "_wrist" if t == "sort" else "wrist"
    q = np.zeros((len(a), 6))
    for e in np.unique(a[:, 0]).astype(int):
        mask = a[:, 0] == e
        q[mask] = r.shift(recorded(t, e, s), r.timing(t)[v] + dt)[
            a[mask, 1].astype(int)
        ]
    return q


def vertices(a):
    return a[:, None, 3:6] + r.VERTICES @ a[:, 6:15].reshape(-1, 3, 3).transpose(
        0, 2, 1
    )


def inputs(tracks):
    out = []
    for (t, s), (w, b) in tracks.items():
        a = load(t, s)
        mask = ~np.isin(a[:, 0] % 5, [1, 3])
        if t == "sort":
            mask &= ~np.isin(a[:, 0], [4, 8, 18, 26, 29, 54, 82])
        if t == "stack":
            mask &= a[:, 0] != 19
        a = a[mask]
        x = m.start(t, s)
        out.append(
            (
                s,
                m.local(angles(t, s, a), vertices(a), s, x),
                a[:, 15:31],
                ~a[:, 31:47].astype(bool),
                m.board_data(b, x, ~np.isin(b.ep % 5, [1, 3]), 6),
            )
        )
    return out


def main():
    ev = json.loads((m.OUT / "evidence.json").read_text())
    lens = ev["lens"]
    depth = m.cfg("sort", "mount_fit")["arm"]["ta"]["right"]["barrel_mm"] - 2.1
    tracks = {(t, s): m.w.load(t, s) for t in TASKS for s in sides(t)}
    data = inputs(tracks)
    checks = m.checker(ev, ev["representatives"])
    original = m.prepare(tracks)
    report = {}
    for name, pool, slack, focal in [
        ("right", [v for v in data if v[0] == "right"], 0, 0),
        ("shared", data, 0, 0),
        ("tight", data, 1, 0),
        ("lens", data, 1, 2),
        ("combined", data + original, 1, 2),
    ]:
        z = m.solve(
            pool,
            checks,
            lens,
            depth,
            slack,
            focal,
            120,
            180,
            active_sides=("right",) if name == "right" else ("right", "left"),
        )
        val = {
            t + "-" + s: m.evaluate(t, s, pair, z, lens, depth, 1)
            for (t, s), pair in tracks.items()
        }
        report[name] = {"z": z.tolist(), "validation": val, "score": m.score(val)}
        print(name, m.score(val), val["sort-left"], flush=True)
    best = min(v["score"] for v in report.values())
    key = next(k for k, v in report.items() if v["score"] <= 1.05 * best)
    z = np.array(report[key]["z"])
    for t in TASKS:
        c = m.cfg(t, "wrist_fit").copy()
        c["arm"] = {"ta": {}}
        for s in sides(t):
            x = m.start(t, s)
            x[8:15], p, A = m.model(z, s, lens, depth)
            c["arm"]["ta"][s] = {
                **m.w.update(x),
                "wrist_k1": lens["k1"],
                "pcb_center_mm": p.tolist(),
                "pcb_axes": A.tolist(),
                "barrel_mm": depth + 2.1,
                "pupil_mm": float(depth + z[12]),
            }
        (ROOT / f"configs/unified/{t}.yaml").write_text(
            "# Experimental demo calibration, optical changes only.\n"
            + OmegaConf.to_yaml(c)
        )
    test = {
        t + "-" + s: m.evaluate(t, s, pair, z, lens, depth, 3)
        for (t, s), pair in tracks.items()
    }
    (OUT / "fit.json").write_text(
        json.dumps({"selected": key, "models": report, "test": test}, indent=2)
    )


if __name__ == "__main__":
    main()
