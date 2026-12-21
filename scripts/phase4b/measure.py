"""Event candidates, optical evidence and independent 240 Hz simulator diagnostics."""

import json

import numpy as np

from scripts.geometry_samples import events
from scripts.phase4.benchmark import (
    analyze,
    bottom,
    dist,
    spans,
    split,
    summary,
    wrist_motion,
)
from scripts.phase4.physics import TICKS
from scripts.phase4.tables import db, save

from .track import OUT, TRACK, keys, r


def velocity(x):
    delta = x[2:, :3] - x[:-2, :3]
    R = r.matrix(x[:, 3:7])
    rel = r.align(R[:-2], R[2:]) @ R[:-2].transpose(0, 2, 1)
    import cv2

    omega = np.array([cv2.Rodrigues(m)[0].ravel() for m in rel])
    v = np.full((len(x), 6), np.nan)
    ok = np.lib.stride_tricks.sliding_window_view(x[:, 7] < 2, 3).all(1)
    v[1:-1][ok] = np.c_[delta, omega][ok] * 15
    return v


def contacts(meta, points, k, s, n):
    keep = [j for j, name in enumerate(meta["names"]) if name.startswith(s + "/")]
    mask = (points[:, 1] == k) & np.isin(points[:, 2], keep)
    pts = points[mask]
    idx = pts[:, 0].astype(int)
    impulse = dist(pts[:, 9:12])
    touch = np.bincount(idx, weights=impulse, minlength=n)
    ranges = []
    for lo, hi in spans(touch > 1e-5, 1):
        a = pts[(idx >= lo) & (idx <= hi)]
        norm = np.maximum(0, (a[:, 6:9] * a[:, 9:12]).sum(1))
        tan = dist(a[:, 9:12] - a[:, 6:9] * norm[:, None])
        j = int(np.argmax(dist(a[:, 9:12])))
        ranges.append(
            {
                "start_tick": lo,
                "end_tick": hi,
                "links": sorted({meta["names"][int(v)] for v in a[:, 2]}),
                "normal_ns": float(sum(norm)),
                "tangent_ns": float(sum(tan)),
                "peak_xyz": a[j, 3:6].tolist(),
                "normal": a[j, 6:9].tolist(),
                "min_separation_mm": float(a[:, 12].min() * 1000),
            }
        )
    return touch, ranges


def signals(path):
    with np.load(path) as raw:
        return json.loads(str(raw["meta"])), raw["arm"], raw["cube"], raw["points"]


def compare(t, e, path, tracks=None, detail=False):
    meta, arms, cubes, points = signals(path)
    ref = dict(np.load(TRACK / f"{t}-{e}.npz")) if tracks is None else tracks
    metrics = []
    timeline = []
    arrays = []
    curves = []
    starts = events()
    for k, role in enumerate(meta["roles"]):
        x = ref[role]
        n = len(x)
        i = np.arange(n)
        c = cubes[::8, k]
        visible = ref[role + "_visible"]
        evidence = x[:, 7] < 2
        floor = ref[role + "_floor"]
        initial = (i < 12) & (floor[:, 5] > 0)
        anchor = (
            np.median(floor[initial, :3], 0) if initial.any() else np.full(3, np.nan)
        )
        xy = dist(floor[:, :2] - anchor[:2])
        jitter = summary(xy[initial])
        delta = 1000 * dist(c[:, :3] - x[:, :3])
        turn = np.rad2deg(
            r.angle(r.matrix(c[:, 3:7]) @ r.matrix(x[:, 3:7]).transpose(0, 2, 1))
        )
        if detail:
            arrays.append(
                {
                    "task_id": i * 0 + ["lift", "stack", "sort"].index(t),
                    "episode": i * 0 + e,
                    "green": i * 0 + int(role == "green"),
                    "frame": i,
                    "time_s": i / 30,
                    "pose": x[:, :7],
                    "quality": x[:, 7],
                    "uncertainty": x[:, 8:10],
                    "velocity": velocity(x),
                    "overhead_mm": floor[:, :3],
                    "overhead_fit_px": floor[:, 3],
                    "overhead_fresh": floor[:, 4],
                    "table_candidate": floor[:, 5],
                    "sim_pose": c[:, :7],
                    "error_m": np.where(evidence, delta / 1000, np.nan),
                }
            )
        for j, s in enumerate(meta["sides"]):
            grip = ref[s]
            w = s + "_wrist" if t == "sort" else "wrist"
            sim = arms[::8, j]
            # Hand proxy follows the recorded encoders, independent of simulated reactions.
            gt = grip[:, :3] + r.matrix(grip[:, 3:7]) @ [0.014, 0, -0.098]
            gs = sim[:, 18:21] + r.matrix(sim[:, 21:25]) @ [0.014, 0, -0.098]
            tracking = dist(gt - gs) * 1000
            near = dist(gt - x[:, :3]) < 0.085
            denom = near & visible.any(1)
            lo, hi = meta["jaw_limits"][j]
            jaw = (sim[:, 5] - lo) * 100 / (hi - lo)
            loaded = c[:, 16 + j] > 0
            touch, ranges = contacts(meta, points, k, s, len(cubes))
            impulse = np.bincount(
                (np.arange(len(touch)) + 7) // 8, weights=touch, minlength=n
            )
            support = ref["green" if role == "red" else "red"] if t == "stack" else None
            raw = r.read(t, e, w)
            cue = wrist_motion(raw, grip[:, 7], grip, s, role)
            real, hold, _, _ = analyze(
                x, grip, grip[:, 7], evidence, s, role, support=support, witness=cue
            )
            sim_events, _, _, _ = analyze(
                c,
                sim[:, 18:25],
                jaw,
                np.ones(n, bool),
                s,
                role,
                loaded=loaded,
                touch=impulse > 1e-5,
                support=cubes[::8, 1 - k] if t == "stack" else None,
            )
            label = {
                "task": t,
                "episode": e,
                "side": s,
                "role": role,
                "split": split(e),
            }
            for source, seq in [("estimated", real), ("physx", sim_events)]:
                for ev in seq:
                    timeline.append({**label, "source": source, **ev})
            start = starts.get((t, e, s), (n, ""))[0]
            use = denom & evidence
            hit = next((v["start_tick"] for v in ranges), None)
            pre = (i < start) & near & evidence
            move = 1000 * dist(c[:, :3] - c[0, :3])
            # Compare projected table changes only on supported fresh observations.
            plane_ok = (floor[:, 5] > 0) & (i < start)
            shift = r.shift(c[:, :3] * 1000, r.timing(t)["front"])
            shift_err = dist(
                (shift[:, :2] - shift[0, :2]) - (floor[:, :2] - anchor[:2])
            )
            active = use & (bottom(x) > 0.003)
            mismatch = np.flatnonzero(use & (delta > np.maximum(5, x[:, 8] * 2000)))
            d = dict(
                **label,
                terminal=meta["terminal"],
                frame_count=n,
                visible=int(sum(denom)),
                reliable=int(sum(use)),
                initial_jitter=jitter,
                initial_offset=summary([dist(c[0, :3] * 1000 - anchor)]),
                pre_error=summary(delta[pre]),
                transport_error=summary(delta[active & hold]),
                table_motion=summary(shift_err[plane_ok]),
                position=summary(delta[use]),
                rotation=summary(turn[use]),
                arm=summary(tracking),
                jaw=summary(abs(jaw - grip[:, 7])),
                first_tick=hit,
                peak_displacement=float(max(move[:start], default=0)),
                peak_impulse=float(impulse.max()),
                first_mismatch=int(mismatch[0]) if len(mismatch) else None,
            )
            for view in ("front", w):
                a = ref[role + "_" + view]
                d["top" if view == "front" else "wrist"] = summary(a[:, 1])
            metrics.append(d)
            if detail:
                by_frame = np.c_[
                    x[:, 7],
                    x[:, :3] * 1000,
                    c[:, :3] * 1000,
                    grip[:, 7],
                    jaw,
                    tracking,
                    impulse,
                    delta,
                    turn,
                    loaded,
                    ref[role + "_front"][:, 0],
                    ref[role + "_" + w][:, 0],
                ]
                curves.append(
                    dict(
                        **label,
                        signals=np.where(
                            np.isfinite(by_frame), by_frame.round(4), None
                        ).tolist(),
                        contacts=ranges,
                        events=[
                            dict(source=src, **ev)
                            for src, lst in [("estimated", real), ("physx", sim_events)]
                            for ev in lst
                        ],
                    )
                )
    return metrics, timeline, arrays, curves


def dump(name, records):
    p = OUT / (name + ".jsonl")
    with p.open("w") as stream:
        for record in records:
            stream.write(
                json.dumps(record, allow_nan=False, default=lambda x: x.item()) + "\n"
            )
    db.execute(
        f"""copy (select * from read_json_auto('{p}',format='newline_delimited',sample_size=-1)) to '{OUT}/{name}.parquet' (format parquet,compression zstd)"""
    )


def main():
    all_metrics = []
    all_events = []
    groups = []
    (OUT / "series").mkdir(exist_ok=True)
    for t, e in keys():
        m, b, a, d = compare(t, e, TICKS / f"{t}-{e}-3b-base.npz", detail=True)
        all_metrics.extend(m)
        all_events.extend(b)
        groups.extend(a)
        (OUT / f"series/{t}-{e}.js").write_text(
            "loadSeries("
            + json.dumps(d, allow_nan=False, default=lambda x: x.item())
            + ")"
        )
    save(OUT / "real_trajectories.parquet", groups)
    dump("interaction_events", all_events)
    dump("physics_metrics", all_metrics)


if __name__ == "__main__":
    main()
