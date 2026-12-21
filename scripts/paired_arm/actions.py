"""K4 offline command hypotheses. No conversion is accepted as hardware truth."""

import json

import numpy as np

from scripts.geometry_fit import cfg
from scripts.phase4.reconstruct import DATA, matrix

from .common import JOINTS, OUT, TASKS, TICKS, base, replay, sides, split


def fit(t, s):
    data = replay.archive(t)
    span = np.array(cfg(t, False).arm.ta[s].span_ticks) * 360 / 4095
    scale = span / 200
    scale[-1] = span[-1] / 100
    buckets = {k: [] for k in ["train", "validation", "test"]}
    rt = []
    for e in range(50 if t == "lift" else 100):
        subset = data["episode_index"] == e

        def values(name, subset=subset):
            a = np.stack(data[name][subset])
            return a[:, :6] if s == "left" else a[:, -6:]

        q = values("observation.state").astype(float)
        u = values("action").astype(float)
        with np.load(TICKS / f"{t}-{e}-3b-base.npz") as replay_data:
            m = json.loads(str(replay_data["meta"]))
            j = m["sides"].index(s)
            lo, hi = m["jaw_limits"][j]
            ref = np.rad2deg(replay_data["path"][:, j]).astype(float)
            ref[:, :5] -= base(t, s)["joint_delta_deg"]
            ref[:, :5] /= scale[:5]
            ref[:, 5] = (np.deg2rad(ref[:, 5]) - lo) * 100 / (hi - lo)
            rt.append(abs(ref - q).max(0))
        with np.load(DATA / f"{t}-{e}.npz") as f:
            p = f[s]
            tip = p[:, :3] + matrix(p[:, 3:7]) @ [0.014, 0, -0.098]
            free = tip[:, 2] > 0.055
            for role in m["roles"]:
                x = f[role]
                free &= (x[:, 7] < 2) & (np.linalg.norm(tip - x[:, :3], axis=1) > 0.09)
        if t == "sort":
            hit = np.load(OUT / f"contact-{e}-B0.npz")["log"][::8, j, :3]
            free &= (hit < 0.0001).all(1)
        ix = np.flatnonzero(np.convolve(free.astype(int), np.ones(11), "same") == 11)
        if len(ix):
            buckets[split(e)].append(
                np.stack([u[ix], *[q[ix + l] for l in range(-4, 6)]])
            )
    arrays = {k: np.concatenate(v, axis=1) for k, v in buckets.items() if v}
    result = {
        "samples": {k: v.shape[1] for k, v in arrays.items()},
        "max_roundtrip_normalized": np.max(rt, 0).tolist(),
        "span_ticks": (span * 4095 / 360).round().tolist(),
    }
    if len(arrays) < 3:
        return result
    for j, key in enumerate(JOINTS + ["jaw"]):
        scores = []
        for lag in range(-3, 6):

            def inputs(k, lag=lag, j=j):
                a = arrays[k][:, :, j].astype(float)
                return a[0], a[lag + 5], a[lag + 4]

            u, y, prev = inputs("train")
            for kind in ["identity", "affine", "delta", "response"]:

                def design(u, prev, kind=kind):
                    return np.c_[
                        u, prev if kind == "response" else u * 0, np.ones(len(u))
                    ]

                coeff = (
                    np.array([1.0, 0.0, 0.0])
                    if kind == "identity"
                    else np.linalg.lstsq(
                        design(u, prev), y - prev if kind == "delta" else y, rcond=None
                    )[0]
                )
                out = {"kind": kind, "lag": lag, "coeff": coeff.tolist()}
                for part in ["validation", "test"]:
                    a, b, c = inputs(part)
                    pred = design(a, c) @ coeff + (c if kind == "delta" else 0)
                    out[part] = np.percentile(
                        abs(pred - b) * scale[j], [50, 90]
                    ).tolist()
                    if part == "test":
                        out["persistence"] = np.percentile(
                            abs(b - c) * scale[j], [50, 90]
                        ).tolist()
                scores.append(out)
        result[key] = {
            kind: min(
                (z for z in scores if z["kind"] == kind),
                key=lambda z: z["validation"][1],
            )
            for kind in ["identity", "affine", "delta", "response"]
        }
    return result


if __name__ == "__main__":
    data = {t + "-" + s: fit(t, s) for t in TASKS for s in sides(t)}
    (OUT / "actions.json").write_text(json.dumps(data, indent=2))
    for k, v in data.items():
        print(k, v["samples"], v["max_roundtrip_normalized"])
