"""One-factor-at-a-time trajectory and outcome deltas. Keep repeat runs separate."""

import json

import numpy as np

from scripts.phase4.benchmark import dist, first, sim, summary, table
from scripts.phase4.physics import OUT, jobs
from scripts.phase4.reconstruct import angle, matrix


def run():
    data = []
    manifests = []
    previous = None
    for t, e, p, v in jobs("robust"):
        if (t, e) != previous:
            ref, base, control = sim(t, e, p, "base")
            previous = t, e
        m, c, a = sim(t, e, p, v)
        manifests.append(m)
        for j, r in enumerate(m["roles"]):
            for k, s in enumerate(m["sides"]):
                if t == "sort" and (s == "left") != (r == "green"):
                    continue
                mask = c[:, j, 16 + k] > 0
                old = base[:, j, 16 + k] > 0
                diff = 1000 * dist(c[:, j, :3] - base[:, j, :3])
                turn = np.rad2deg(
                    angle(
                        matrix(c[:, j, 3:7])
                        @ matrix(base[:, j, 3:7]).transpose(0, 2, 1)
                    )
                )
                data.append(
                    {
                        "task": t,
                        "episode": e,
                        "role": r,
                        "side": s,
                        "variant": v,
                        "terminal": m["terminal"][0],
                        "reference": ref["terminal"][0],
                        "changed": (m["terminal"][0] == "success")
                        != (ref["terminal"][0] == "success"),
                        "terminal_tick_delta": m["terminal"][1] - ref["terminal"][1],
                        "position_mm": summary(diff)[1],
                        "p90_mm": summary(diff)[2],
                        "peak_mm": summary(diff)[3],
                        "final_mm": float(diff[-1]),
                        "peak_deg": float(turn.max()),
                        "grip_frame": first(mask),
                        "base_grip": first(old),
                        "grip_changed": bool(mask.any() != old.any()),
                        "contact_disagreement": int((mask != old).sum()),
                        "joint_peak_rad": float(
                            abs(a[:, :, :6] - control[:, :, :6]).max()
                        ),
                    }
                )
    table("perturbations", data)
    (OUT / "perturbation-manifest.json").write_text(json.dumps(manifests))
    for mode in ["lift", "stack", "sort"]:
        for repeat in (True, False):
            group = {
                (r["episode"], r["variant"]): r["changed"]
                for r in data
                if r["task"] == mode and (r["variant"] == "repeat") == repeat
            }
            print(mode, repeat, len(group), sum(group.values()))


if __name__ == "__main__":
    run()
