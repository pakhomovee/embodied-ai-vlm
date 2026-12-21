"""Measure screened parameters without changing reference coverage."""

import json

import numpy as np

from scripts.phase4.benchmark import summary
from scripts.phase4.physics import TICKS
from scripts.phase4.validate import native

from .measure import compare, dump, signals
from .screen import PILOT, TESTS
from .track import OUT, TRACK, r


def main():
    data = []
    for e in PILOT:
        t = "sort"
        cams, _ = r.cameras(t, e, "unified")
        raw = [r.read(t, e, c[0]) for c in cams]
        truth = dict(np.load(TRACK / f"{t}-{e}.npz"))
        old, ref, c0, _ = signals(TICKS / f"sort-{e}-3b-base.npz")
        for k in TESTS:
            path = OUT / f"pilot/sort-{e}-{k}-base.npz"
            meta, a, c, pts = signals(path)
            assert (
                np.isfinite(a).all() and np.isfinite(c).all() and np.isfinite(pts).all()
            )
            assert meta["input_hash"] == old["input_hash"]
            if k == "control":
                np.testing.assert_array_equal(a, ref)
                np.testing.assert_array_equal(c, c0)
                assert meta["terminal"] == old["terminal"]
            result, _, _, _ = compare(t, e, path, tracks=truth)
            for j, s in enumerate(meta["sides"]):
                role = "green" if s == "left" else "red"
                m = next(v for v in result if v["side"] == s and v["role"] == role)
                x = c[::8, meta["roles"].index(role)]
                m.update(
                    candidate=k,
                    success=int(meta["terminal"][0] == "success"),
                    configuration=meta["config"],
                )
                for idx in [0, j + 1]:
                    cam = list(cams[idx])
                    dt = r.timing(t)[cam[0]]
                    if idx:
                        # Simulated wrist follows its actual tool pose.
                        o, R, _f = r.g.optics(
                            r.unpack(r.cfg(t, "unified")["arm"]["ta"][s]), s
                        )
                        u = a[::8, j]
                        A = r.matrix(r.shift(u[:, 21:25], dt))
                        cam[1] = 1000 * r.shift(u[:, 18:21], dt) + A @ o
                        cam[2] = A @ R
                    v = native(
                        x[:, :3] * 1000,
                        r.matrix(x[:, 3:7]),
                        cam,
                        raw[idx],
                        role,
                        30,
                        dt,
                    )
                    m["free_" + cam[0]] = summary(v)
                data.append(m)
    dump("sensitivity", data)
    report = {}
    for part in ["development", "validation"]:
        report[part] = {}
        for k in TESTS:
            d = [v for v in data if v["candidate"] == k and v["split"] == part]
            row = {"success": sum(v["success"] for v in d) // 2}
            for s in ["left", "right"]:
                row[s] = {}
                for key in [
                    "arm",
                    "jaw",
                    "pre_error",
                    "position",
                    "free_front",
                    "free_" + s + "_wrist",
                ]:
                    row[s][key] = summary([v[key][1] for v in d if v["side"] == s])
            report[part][k] = row
            print(
                part,
                k,
                row["success"],
                [
                    round(x[1], 2) if x[1] != None else None
                    for x in row["left"].values()
                ],
                flush=True,
            )
    (OUT / "screen.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
