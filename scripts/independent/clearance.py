"""Unsigned collision mesh surface clearance on previously logged loaded ticks."""

import json

import cv2
import numpy as np

from scripts.geometry_fit import c
from scripts.unified.contact import mesh
from scripts.unified.validate import OUT as OLD

from .extract import OUT


def dot(a, b):
    return np.sum(a * b, axis=-1)


def ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a), where=abs(b) > 1e-16)


def candidates(x, y, bound):
    lo, hi = x.min(1), x.max(1)
    return x[((hi >= y.min((0, 1)) - bound) & (lo <= y.max((0, 1)) + bound)).all(1)]


def distances(a, b):
    # Three kinds of minimum: vertex-face, edge-edge, edge piercing opposite face.
    best = np.full(len(a), np.inf)
    for x, y in [(a, b), (b, a)]:
        u = y[:, 1] - y[:, 0]
        v = y[:, 2] - y[:, 0]
        n = np.cross(u, v)
        for i in range(3):
            p = x[:, i] - y[:, 0]
            d = x[:, (i + 1) % 3] - x[:, i]
            t = np.clip(ratio(-dot(n, p), dot(n, d)), 0, 1)
            for h in [p, p + t[:, None] * d]:
                inside = (
                    (dot(np.cross(u, h), n) >= 0)
                    & (dot(np.cross(h, v), n) >= 0)
                    & (dot(np.cross(v - u, h - u), n) >= 0)
                    & (dot(n, n) > 1e-16)
                )
                best = np.minimum(
                    best, np.where(inside, ratio(dot(n, h) ** 2, dot(n, n)), np.inf)
                )
            for j in range(3):
                w = y[:, (j + 1) % 3] - y[:, j]
                r = x[:, i] - y[:, j]
                A = dot(d, d)
                B = dot(d, w)
                C = dot(w, w)
                D = dot(d, r)
                E = dot(w, r)
                for t in (
                    np.clip(ratio(B * E - C * D, A * C - B * B), 0, 1),
                    np.zeros(len(x)),
                ):
                    z = np.clip(ratio(E + B * t, C), 0, 1)
                    t = np.clip(ratio(B * z - D, A), 0, 1)
                    h = r + t[:, None] * d - z[:, None] * w
                    best = np.minimum(best, dot(h, h))
    return np.sqrt(best)


def clearance(a, b):
    for bound in (1.0, 3.0, 8.0, 20.0):
        x = candidates(a, b, bound)
        y = candidates(b, a, bound)
        if not len(x) or not len(y):
            continue
        lo = y.min(1)
        hi = y.max(1)
        best = np.inf
        for group in np.array_split(x, 1 + len(x) // 100):
            i, j = np.where(
                (
                    (group.max(1)[:, None] + bound >= lo)
                    & (group.min(1)[:, None] - bound <= hi)
                ).all(-1)
            )
            if len(i):
                best = min(best, distances(group[i], y[j]).min())
            if best < 1e-8:
                return 0.0
        if best <= bound:
            return float(best)
    return None


def rigid(q):
    p = np.zeros(3)
    R = np.eye(3)
    for (xyz, B), v in zip(c.BASES[1:], q[1:5], strict=True):
        p += R @ xyz
        R = R @ B @ cv2.Rodrigues(np.array([0.0, 0.0, v]))[0]
    return p, R


def main():
    data = json.loads((OLD / "contact.json").read_text())
    for k in data:
        tick = k["tick"]
        j = int(k["side"] == "right")
        with np.load(OUT.parent / f"phase4/ticks/sort-{k['episode']}-3b-base.npz") as a:
            path = a["path"][:, j]
            recorded = np.array(
                [np.interp(tick, np.arange(len(path)) * 8, y) for y in path.T]
            )
            for name, q in [("driven", a["arm"][tick, j, :6]), ("recorded", recorded)]:
                p, R = rigid(q)
                if name == "driven":
                    np.testing.assert_allclose(
                        R @ k["gripper_link"] + p, k["shoulder_link"], atol=0.01
                    )
                k[name] = clearance(
                    mesh("gripper_link") @ R.T + p, mesh("shoulder_link")
                )
        print(k["episode"], k["side"], k["driven"], k["recorded"], flush=True)
    (OUT / "clearance.json").write_text(json.dumps(data))


if __name__ == "__main__":
    main()
