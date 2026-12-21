"""Generate a local, server-free viewer with frame-level signals and rendered keyframes."""

import json
from pathlib import Path

import numpy as np

from scripts.phase4.benchmark import DATA, LABEL, OUT, sim, split
from scripts.phase4.reconstruct import angle, matrix
from scripts.phase4.report import records


def publish():
    directory = OUT / "series"
    directory.mkdir(exist_ok=True)
    index = []
    metrics = [
        r
        for r in records("physics_metrics")
        if r["mode"] == "B3b" and r["phase"] == "all"
    ]
    events = records("interaction_events")
    for t, e in LABEL:
        key = f"{t}-{e}"
        frames = OUT / "frames" / f"{key}.json"
        seq = json.loads(frames.read_text()) if frames.exists() else []
        raw = dict(np.load(DATA / f"{key}.npz"))
        data = {}
        a, b, c = sim(t, e, "3b", "base")
        d, f, h = sim(t, e, "3b", "action")
        for j, r in enumerate(a["roles"]):
            s = "left" if r == "green" and t == "sort" else "right"
            k = a["sides"].index(s)
            m = next(
                v
                for v in metrics
                if v["task"] == t and v["episode"] == e and v["role"] == r
            )
            x = raw[r]
            lo, hi = a["jaw_limits"][k]
            series = []
            for pos, jaw in [
                (x, raw[s][:, 7]),
                (b[:, j], 100 * (c[:, k, 5] - lo) / (hi - lo)),
                (f[:, j], 100 * (h[:, k, 5] - lo) / (hi - lo)),
            ]:
                R = matrix(pos[:, 3:7])
                series.append(
                    np.c_[pos[:, :3] * 1000, np.rad2deg(angle(R @ R[0].T)), jaw]
                )
            arr = np.c_[*series, x[:, 7], b[:, j, 16 + k], f[:, j, 16 + k]].round(2)
            evt = [
                [v["start"], v["end"], v["event"], v["mode"]]
                for v in events
                if v["task"] == t
                and v["episode"] == e
                and v["role"] == r
                and v["side"] == s
                and v["mode"] != "B3a"
            ]
            data[r] = {"series": arr.tolist(), "events": evt}
            index.append(
                {
                    "key": key,
                    "role": r,
                    "side": s,
                    "task": t,
                    "e": e,
                    "split": split(e),
                    "label": LABEL[t, e]["visual_outcome"],
                    "frames": seq,
                    "end": a["terminal"][0],
                    "proxy": d["terminal"][0],
                    "div": m["first_divergence"],
                    "score": m["position_mm_p90"],
                    "cause": m["hypothesis"],
                    "clip": int(LABEL[t, e]["review_frame"])
                    if int(LABEL[t, e]["pre_intervention"])
                    else len(x) - 1,
                }
            )
        (directory / f"{key}.js").write_text(
            'window.seriesData["'
            + key
            + '"]='
            + json.dumps(data, allow_nan=False, separators=(",", ":"))
            + ";"
        )
    template = Path(__file__).with_name("viewer.html").read_text()
    (OUT / "index.html").write_text(
        template.replace("/*INDEX*/", json.dumps(index, allow_nan=False))
    )
    print(len(index), sum(bool(r["frames"]) for r in index))


if __name__ == "__main__":
    publish()
