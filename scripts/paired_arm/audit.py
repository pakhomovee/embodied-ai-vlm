"""K3. Paired per-episode analysis. Report original, unclipped residuals."""

import json
from collections import defaultdict

import numpy as np

from scripts.geometry_samples import events
from scripts.phase4.physics import jobs
from scripts.phase4.reconstruct import fk, matrix
from scripts.phase4.tables import ticks

from .bench import folder
from .common import JOINTS, LIMITS, OUT, TICKS, base, recorded, specs, split


def stats(x):
    return np.percentile(x, [50, 90, 100], axis=0).round(5).tolist() if len(x) else []


def file(t, e, k, v="base"):
    return (TICKS if k == "3b" else folder) / f"{t}-{e}-{k}-{v}.npz"


def outcome(t, e, k, v):
    with np.load(file(t, e, k, v)) as f:
        return json.loads(str(f["meta"]))["terminal"][0] == "success"


def measure(t, e, k, j, s, a, q, meta, start):
    idx = np.arange(len(a))
    ref = np.stack([np.interp(idx, idx[::8], col) for col in q.T], 1)
    model = base(t, s)
    pos, axes = fk(np.rad2deg(ref[:, :5]) - model["joint_delta_deg"], s, model)
    R = matrix(a[:, 21:])
    delta = a[:, 18:21] * 1000 - pos
    err = np.linalg.norm(delta, axis=1)
    tip = np.linalg.norm(delta + (R - axes) @ [14, 0, -98], axis=1)
    theta = np.rad2deg(np.arccos(np.clip(((R * axes).sum((1, 2)) - 1) / 2, -1, 1)))
    velocity = np.gradient(ref, axis=0) * 240
    speed = np.abs(np.rad2deg(velocity[:, :5])).max(1)
    stationary = speed < 1
    dt = idx / 8 - start
    phases = {
        "stationary": stationary,
        "moving": ~stationary,
        "approach": (dt >= -30) & (dt < -8),
        "closure": abs(dt) <= 8,
        "lift": (dt > 8) & (dt <= 30),
        "late": dt > 30,
        "outside": ref[:, 1] < np.deg2rad(-100),
        "all": idx >= 0,
    }
    limits = np.vstack([LIMITS, [-10, 100]])
    for i, name in enumerate(JOINTS):
        limits[i] += np.array([-1, 1]) * specs()["B0" if k == "3b" else k][
            "travel"
        ].get(name, [0, 0])
    raw = recorded(t, e, s)
    lower, upper = meta["jaw_limits"][j]
    deg = np.rad2deg(ref)
    deg[:, 5] = np.rad2deg(
        lower + (upper - lower) * np.interp(idx, idx[::8], raw[:, 5]) / 100
    )
    outside = (deg < limits[:, 0] - 0.0001) | (deg > limits[:, 1] + 0.0001)
    streak = (
        idx[:, None]
        + 1
        - np.maximum.accumulate(np.where(outside, 0, idx[:, None] + 1), axis=0)
    )
    demand = 80 * (a[:, 12:17] - a[:, :5]) + 8 * (velocity[:, :5] - a[:, 6:11])
    channels = {
        "out": outside.sum(0).tolist(),
        "max_duration_s": (streak.max(0) / 240).tolist(),
        "ticks": len(idx),
        "cap_proxy": (abs(demand) > 10).sum(0).tolist(),
        "drive_error_deg": stats(abs(np.rad2deg(a[:, :6] - a[:, 12:18]))),
        "record_error_deg": stats(abs(np.rad2deg(a[:, :6]) - deg)),
    }
    graphs = {}
    if t == "sort" and k in ("3b", "B2"):
        graphs = {
            "ref": deg[::8],
            "drive": np.rad2deg(a[::8, 12:18]),
            "actual": np.rad2deg(a[::8, :6]),
            "outside": outside[::8].astype(int),
            "error": err[::8],
            "tip": tip[::8],
        }
    return (
        channels,
        {n: np.c_[err[m], tip[m], theta[m]] for n, m in phases.items() if m.any()},
        graphs,
    )


def main():
    ev = events()
    channels = {}
    results = defaultdict(list)
    ok = defaultdict(list)
    flags = {}
    paired = defaultdict(dict)
    for path in sorted(folder.glob("*-base.npz")):
        t, e, k, _ = path.stem.split("-")
        e = int(e)
        for profile in [k, "3b"] if k == "B2" else [k]:
            with np.load(file(t, e, profile)) as f:
                a, q, c = f["arm"], f["path"], f["cube"]
                meta = json.loads(str(f["meta"]))
            key = f"{t}-{e}-{profile}"
            if profile in ("B2", "3b"):
                if meta["terminal"][0] == "success":
                    ok[t, profile].append(e)
                if profile == "B2":
                    with np.load(file(t, e, "3b")) as old:
                        assert (
                            json.loads(str(old["meta"]))["input_hash"]
                            == meta["input_hash"]
                        )
                tab, _ = ticks(
                    t, e, profile, directory=folder if profile == "B2" else TICKS
                )
                flags[key] = [
                    int(np.bitwise_or.reduce(z["flags"]))
                    for z in tab["simulation_ticks"]
                ]
            graph = {}
            for j, s in enumerate(meta["sides"]):
                start, color = ev.get(
                    (t, e, s), (9999, "green" if s == "left" else "red")
                )
                ch, values, g = measure(
                    t, e, profile, j, s, a[:, j], q[:, j], meta, start
                )
                channels[key + "-" + s] = ch
                if g:
                    x = c[::8, meta["roles"].index(color)]
                    g.update(
                        relative=np.einsum(
                            "ni,nij->nj",
                            x[:, :3] - a[::8, j, 18:21],
                            matrix(a[::8, j, 21:]),
                        )
                        * 1000,
                        touch=(x[:, 15].astype(int) & 2) // 2,
                    )
                    graph[s] = {n: v.round(3).tolist() for n, v in g.items()}
                for phase, val in values.items():
                    for group in [split(e), "all"] + (
                        ["subset"]
                        if t == "sort" and e in [1, 51, 6, 56, 11, 61, 16, 66]
                        else []
                    ):
                        results[t, s, profile, group, phase].append(val)
                    paired[t, s, phase, e][profile] = float(np.median(val[:, 0]))
            if graph:
                (OUT / (key + ".json")).write_text(json.dumps(graph))
    report = {
        "tracking": {"/".join(k): stats(np.vstack(v)) for k, v in results.items()},
        "tasks": {},
        "matched": {},
        "delta_ci": {},
        "limits": {},
    }
    rng = np.random.default_rng(42)
    for t in ["lift", "stack", "sort"]:
        a, b = [set(ok[t, k]) for k in ["3b", "B2"]]
        report["tasks"][t] = {
            "before": len(a),
            "after": len(b),
            "lost": sorted(a - b),
            "gained": sorted(b - a),
            "new_flags": [
                (i, r, y & ~x)
                for i in range(50 if t == "lift" else 100)
                for r, (x, y) in enumerate(
                    zip(flags[f"{t}-{i}-3b"], flags[f"{t}-{i}-B2"], strict=True)
                )
                if y & ~x
            ],
        }
        for s in ["left", "right"] if t == "sort" else ["right"]:
            for k in ["3b", "B2"]:
                rows = [
                    v
                    for n, v in channels.items()
                    if n.startswith(t + "-") and n.endswith(k + "-" + s)
                ]
                report["limits"][t + "/" + s + "/" + k] = (
                    np.sum([r["out"] for r in rows], 0) / sum(r["ticks"] for r in rows)
                ).tolist()
            for phase in ["stationary", "approach", "closure", "lift", "all"]:
                d = np.array(
                    [
                        v["B2"] - v["3b"]
                        for (task, side, p, i), v in paired.items()
                        if (task, side, p) == (t, s, phase) and split(i) == "test"
                    ]
                )
                if len(d):
                    report["delta_ci"][t + "/" + s + "/" + phase] = np.percentile(
                        np.median(rng.choice(d, (2000, len(d))), 1), [2.5, 50, 97.5]
                    ).tolist()
    for m in ["free", "gravity", "workspace"]:
        v = np.vstack(
            [np.load(f)[i] for f in OUT.glob(f"matched-*-{m}.npz") for i in ["0", "1"]]
        )
        report["matched"][m] = stats(np.linalg.norm(v[:, :3] - v[:, 9:12], axis=1))
    (OUT / "channels.json").write_text(json.dumps(channels))
    (OUT / "flags.json").write_text(json.dumps(flags))
    (OUT / "audit.json").write_text(json.dumps(report, indent=2))
    print(report["tasks"], report["matched"])


def robust():
    result = {}
    for t, e, _, v in jobs("robust"):
        for k in ["3b", "B2"]:
            if outcome(t, e, k, v) != outcome(t, e, k, "base"):
                result.setdefault(f"{t}-{k}", {}).setdefault(e, []).append(v)
    (OUT / "sensitivity.json").write_text(json.dumps(result, indent=2))
    print({k: len(v) for k, v in result.items()})


if __name__ == "__main__":
    main()
