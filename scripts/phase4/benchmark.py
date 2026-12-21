"""Conservative episode/event comparisons. Candidate event times are interval-censored."""

import json

import numpy as np

from scripts.phase4.extract import read, rows
from scripts.phase4.physics import TICKS
from scripts.phase4.reconstruct import DATA, OUT, angle, matrix, timing
from scripts.phase4.tables import db, save

LABEL = {(r["task"], int(r["episode"])): r for r in rows("ta-visual-labels.csv")}
ROLES = ["red", "green"]


def split(e):
    return "reserved" if e % 5 == 3 else "validation" if e % 5 == 1 else "development"


def summary(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (
        [len(x), *np.percentile(x, [50, 90, 100]).round(6).tolist()]
        if len(x)
        else [0, None, None, None]
    )


def spans(mask, length=3):
    changes = np.diff(np.r_[False, mask, False].astype(int))
    return [
        (int(a), int(b - 1))
        for a, b in zip(
            np.flatnonzero(changes > 0), np.flatnonzero(changes < 0), strict=True
        )
        if b - a >= length
    ]


def first(mask):
    return int(np.argmax(mask)) if np.any(mask) else None


def dist(x):
    return np.linalg.norm(x, axis=-1)


def relative(x, grip):
    G = matrix(grip[:, 3:7]).transpose(0, 2, 1)
    return np.einsum("nij,nj->ni", G, x[:, :3] - grip[:, :3]), G @ matrix(x[:, 3:7])


def bottom(x):
    return x[:, 2] - 0.015 * abs(matrix(x[:, 3:7])[:, 2]).sum(1)


def wrist_motion(features, jaw, grip, side, role):
    # A stable color patch in a moving camera is an onset cue, not a force label.
    n = len(jaw)
    center = np.full((n, 2), np.nan)
    area = np.zeros(n)
    for i, frame in enumerate(features[:n]):
        obj = frame[1 if role == "red" else 2]
        if frame[0] or obj is None or obj[0] < 8500:
            continue
        hull = np.asarray(obj[2])
        center[i] = (hull.min(0) + hull.max(0)) / 2
        area[i] = obj[0]
    tool = grip[:, :3] + matrix(grip[:, 3:7]) @ np.array([0.014, 0, -0.098])
    band = abs(jaw - (27.8 if side == "left" else 31)) < 2.2
    hits = []
    for a, b in spans(band, 5):
        if not (a and np.max(jaw[max(0, a - 20) : a]) > jaw[a] + 2):
            continue
        ix = np.flatnonzero(area[a : b + 1]) + a
        if not len(ix) or ix[0] > a + 5:
            continue
        for first_i in ix:
            sub = ix[(ix >= first_i) & (ix <= first_i + 12)]
            if len(sub) < 3:
                continue
            travel = dist(tool[sub] - tool[first_i])
            together = (dist(center[sub] - center[first_i]) < 48) & (
                abs(np.log(area[sub] / area[first_i])) < 0.45
            )
            if together.sum() >= 3 and max(travel[together]) > 0.006:
                hits.append((a, b, int(sub[together][-1])))
                break
    return hits


def analyze(
    x,
    grip,
    jaw,
    observable,
    side,
    role,
    loaded=None,
    touch=None,
    support=None,
    witness=(),
):
    n = len(x)
    pos = x[:, :3]
    R = matrix(x[:, 3:7])
    rel, U = relative(x, grip)
    tool = grip[:, :3] + matrix(grip[:, 3:7]) @ np.array([0.014, 0, -0.098])
    gap = dist(pos - tool)
    z = bottom(x)
    if support is not None:
        above = (dist(pos[:, :2] - support[:, :2]) < 0.032) & (
            pos[:, 2] > support[:, 2] + 0.019
        )
        z = z - np.where(above, support[:, 2] + 0.015, 0)
    moving = dist(pos - pos[0]) > (
        np.maximum(0.002, x[:, 8]) if loaded is None else 0.002
    )
    speed = dist(np.diff(pos, axis=0, prepend=pos[:1]))
    rotation = angle(R @ R[0].T)
    closed = (jaw < 37) & (jaw > 23)
    co = (dist(rel - np.roll(rel, 2, axis=0)) < 0.006) & (
        dist(tool - np.roll(tool, 2, axis=0)) > 0.002
    )
    co[:2] = False
    proximity = gap < 0.035
    possible = proximity & closed & (co | ((z > 0.003) & (gap < 0.02)))
    grasp = possible if loaded is None else loaded
    near = gap < 0.085
    events = []
    prior = np.maximum.accumulate(np.where(observable, np.arange(n), 0))

    def add(kind, a, b, confidence="candidate"):
        events.append(
            {
                "event": kind,
                "start": a,
                "end": b,
                "lower": int(prior[max(0, a - 1)]) if loaded is None else a,
                "upper": min(n - 1, a + 1) if loaded is None else a,
                "censored": b == n - 1,
                "confidence": confidence if loaded is None else "simulation",
            }
        )

    def record(kind, mask, length=3, visual=True):
        for a, b in spans(mask & (observable if visual else True), length):
            add(kind, a, b)

    record("approach", near & (np.gradient(gap) < -0.0003))
    record("jaw_closure", np.gradient(jaw) < -0.15, 2, False)
    contact = (
        (proximity & ((speed > 0.001) | co) & observable) if touch is None else touch
    )
    record("first_contact", contact, 1 if touch is not None else 2)
    record("rotation", rotation > np.deg2rad(10))
    record("liftoff", z > (0.003 + x[:, 8] if loaded is None else 0.003))
    record("transport", grasp & (z > 0.003))
    held = spans(grasp & observable)
    # Keep these interval-censored 2D cues separate from 3D event and slip scores.
    for a, b, hi in witness:
        add("visual_carry_cue", a, b, "jaw_and_wrist_motion")
        events[-1].update(lower=max(0, a - 2), upper=hi)
    close_at = held[0][0] if held else n
    record("pre_grasp_displacement", moving & near & (np.arange(n) < close_at))
    for j, (a, b) in enumerate(held):
        add("grasp", a, b)
        if j and np.any(jaw[held[j - 1][1] : a] > 37):
            add("retry", a, a)
        delta = dist(rel[a : b + 1] - rel[a])
        turn = angle(U[a : b + 1] @ U[a].T)
        for u, v in spans(
            ((delta > 0.003) | (turn > np.deg2rad(10))) & closed[a : b + 1]
        ):
            add("slip", a + u, a + v)
        if b + 1 < n and observable[b + 1]:
            if jaw[b + 1] > jaw[b] or np.any(jaw[b : b + 6] > 37):
                add("release", b + 1, b + 1)
            elif z[b] > 0.008 and np.nanmin(z[b : b + 7]) < z[b] - 0.006 and closed[b]:
                add("drop", b, b + 1)
    record("impact", (z < 0.002) & (np.r_[0, np.diff(z)] < -0.003), 1)
    record("settling", (speed < 0.001) & (z < 0.003) & moving & ~grasp)
    return events, grasp, near, rel


def table(name, records):
    path = OUT / (name + ".jsonl")
    with path.open("w") as f:
        for record in records:
            f.write(
                json.dumps(record, allow_nan=False, default=lambda v: v.item()) + "\n"
            )
    db.execute(
        f"copy (select * from read_json_auto('{path}',format='newline_delimited',sample_size=-1,maximum_depth=2)) to '{OUT}/{name}.parquet' (format parquet,compression zstd)"
    )


def sim(t, e, p, variant):
    with np.load(TICKS / f"{t}-{e}-{p}-{variant}.npz") as raw:
        m = json.loads(str(raw["meta"]))
        step = 8 // m["stride"]
        return m, raw["cube"][::step], raw["arm"][::step]


def trajectory(t, e, raw, r):
    x = raw[r]
    n = len(x)
    idx = np.arange(n)
    v = 3 if t == "sort" else 2
    a = {
        "task_id": idx * 0 + ["lift", "stack", "sort"].index(t),
        "episode": idx * 0 + e,
        "role_id": idx * 0 + int(r == "green"),
        "frame": idx,
        "time_s": idx / 30,
        "pose": x[:, :7],
        "quality": x[:, 7],
        "position_proxy_m": x[:, 8],
        "angle_proxy_rad": x[:, 9],
    }
    for s in ("right", "left"):
        a[s + "_gripper"] = raw[s] if s in raw else np.full((n, 8), np.nan)
    for i, view in enumerate(["front", "left_wrist", "right_wrist"]):
        j = i if v == 3 or i == 0 else (1 if i == 2 else None)
        if j is None:
            a[view] = np.full((n, 4), np.nan)
        else:
            name = "wrist" if v == 2 and i else view
            a[view] = np.c_[
                x[:, 10 + j],
                x[:, 10 + j + v],
                x[:, 10 + j + 2 * v],
                (idx + timing(t)[name]) / 30,
            ]
    return a


def label_row(t, e, side, role):
    return {"task": t, "episode": e, "side": side, "role": role, "split": split(e)}


def benchmark():
    allposes = []
    metrics = []
    eventlist = []
    summaries = []
    traces = {}
    for (t, e), label in LABEL.items():
        raw = dict(np.load(DATA / f"{t}-{e}.npz"))
        sides = ["left", "right"] if t == "sort" else ["right"]
        roles = ROLES if t != "lift" else ["red"]
        stop = (
            int(label["review_frame"]) + 1
            if int(label["pre_intervention"])
            else len(raw["red"])
        )
        for r in roles:
            allposes.append(trajectory(t, e, raw, r))
        evidence = {
            s: read(t, e, s + "_wrist" if t == "sort" else "wrist") for s in sides
        }
        for mode, p, v in [
            ("B3b", "3b", "base"),
            ("B3a", "3a", "base"),
            ("C_proxy", "3b", "action"),
        ]:
            meta, c, a = sim(t, e, p, v)
            summaries.append(
                {
                    "task": t,
                    "episode": e,
                    "mode": mode,
                    "split": split(e),
                    "terminal": meta["terminal"][0],
                    "tick": meta["terminal"][1],
                    "label": label["visual_outcome"],
                    "cutoff": stop - 1,
                }
            )
            for j, r in enumerate(roles):
                x = raw[r][:stop]
                y = c[:stop, j]
                valid = x[:, 7] < 2
                n = len(x)
                for k, s in enumerate(sides):
                    keys = label_row(t, e, s, r)
                    ref = raw[s][:stop]
                    jaw = ref[:, 7]
                    lo, hi = meta["jaw_limits"][k]
                    sj = (a[:stop, k, 5] - lo) * 100 / (hi - lo)
                    sup = roles[1 - j] if t == "stack" else None
                    real, grasp, near, rel = analyze(
                        x,
                        ref,
                        jaw,
                        valid,
                        s,
                        r,
                        witness=wrist_motion(evidence[s], jaw, ref, s, r)
                        if mode == "B3b"
                        else (),
                        support=raw[sup][:stop] if sup else None,
                    )
                    touch = np.zeros(n, bool)
                    # Label opposing contacts separately from aggregate hand touch.
                    if mode == "B3b":
                        eventlist.extend({**keys, "mode": "real", **ev} for ev in real)
                    contacts = (
                        contacts_by_arm.get((t, e, p, r, s), [])
                        if mode != "C_proxy"
                        else []
                    )
                    for tick in contacts:
                        if tick // 8 < n:
                            touch[tick // 8] = True
                    if mode == "C_proxy":
                        touch = y[:, 16 + k] > 0
                    pred, held, _, local = analyze(
                        y,
                        a[:stop, k, 18:],
                        sj,
                        np.ones(n, bool),
                        s,
                        r,
                        y[:, 16 + k] > 0,
                        touch,
                        c[:stop, 1 - j] if sup else None,
                    )
                    eventlist.extend({**keys, "mode": mode, **ev} for ev in pred)
                    if t == "sort" and (s == "left") != (r == "green"):
                        continue
                    delta = dist(x[:, :3] - y[:, :3]) * 1000
                    ang = np.rad2deg(
                        angle(matrix(x[:, 3:7]) @ matrix(y[:, 3:7]).transpose(0, 2, 1))
                    )
                    dz = abs(x[:, 2] - y[:, 2]) * 1000
                    slip = dist(local - rel) * 1000
                    drift = np.full(n, np.nan)
                    for left, right in spans(grasp & valid):
                        drift[left : right + 1] = (
                            dist(
                                (local[left : right + 1] - local[left])
                                - (rel[left : right + 1] - rel[left])
                            )
                            * 1000
                        )
                    movement = (
                        dist((x[:, :3] - x[0, :3]) - (y[:, :3] - y[0, :3])) * 1000
                    )
                    onset = next(
                        (v["start"] for v in real if v["event"] == "grasp"), None
                    )
                    tool = 1000 * dist(ref[:, :3] - a[:stop, k, 18:21])
                    contact = first(touch)
                    visible = (x[:, 10 + len(sides) + 1] > 360) | (
                        x[:, 10 + len(sides) + 2 + k] > 1800
                    )
                    visible &= near
                    failure = spans(valid & (delta > 5))
                    d = failure[0][0] if failure else None
                    cause = "no_sustained_error"
                    if d is not None:
                        if d < 3:
                            cause = "initial_placement_or_reconstruction"
                        elif tool[d] > 5 and (contact is None or d < contact):
                            cause = "actuator_tracking"
                        elif contact is None or d < contact:
                            cause = "unresolved_precontact"
                        elif ang[d] > 20:
                            cause = "rotation_or_orientation_ambiguity"
                        elif held[d]:
                            cause = "grasp_or_slip"
                        else:
                            cause = "contact_or_release"
                    if mode == "B3b":
                        traces[f"{t}-{e}-{r}"] = {
                            "divergence": d,
                            "cause": cause,
                            "confidence": "hypothesis",
                            "contact": contact,
                            "cutoff": stop - 1,
                        }
                    for phase, mask in [
                        ("all", valid),
                        (
                            "before_contact",
                            valid
                            & (np.arange(n) < (n if contact is None else contact)),
                        ),
                        ("interaction", valid & near),
                        ("pregrasp", valid & near & (np.arange(n) < (onset or 0))),
                        ("transport", valid & grasp & (bottom(x) > 0.003)),
                        ("final", valid & (np.arange(n) == n - 1)),
                    ]:
                        item = dict(
                            **keys,
                            mode=mode,
                            phase=phase,
                            frames=n,
                            visible=int(visible.sum()),
                            covered=int((valid & visible).sum()),
                            first_divergence=d,
                            hypothesis=cause,
                            certainty="low",
                            sim_grasp=bool(held.any()),
                            sim_transport=bool(np.any(held & (bottom(y) > 0.003))),
                            sim_grasp_frame=first(held),
                            contact_frame=contact,
                        )
                        for name, values in [
                            ("position_mm", delta),
                            ("angle_deg", ang),
                            ("height_mm", dz),
                            ("relative_mm", slip),
                            ("slip_change_mm", drift),
                            ("displacement_mm", movement),
                            ("jaw_pp", abs(sj - jaw)),
                            ("tool_mm", tool),
                        ]:
                            count, med, p90, peak = summary(values[mask])
                            item.update(
                                {name: med, name + "_p90": p90, name + "_worst": peak}
                            )
                        item["usable"] = count
                        metrics.append(item)
    save(OUT / "real_trajectories.parquet", allposes)
    for name, data in [
        ("interaction_events", eventlist),
        ("physics_metrics", metrics),
        ("outcomes", summaries),
    ]:
        table(name, data)
    (OUT / "divergence.json").write_text(json.dumps(traces))
    print(len(metrics), len(eventlist), len(summaries))


def read_contacts():
    # Nominal contacts have stable numeric IDs within each episode, recorded in nominal.json.
    m = {
        (r["task"], r["episode"], r["profile"]): r
        for r in json.loads((OUT / "nominal.json").read_text())
    }
    result = {}
    for ti, e, p, j, other, ts in db.sql(
        f"""select task_id,episode,profile,cube_id,other_id,list(distinct tick::integer) from '{OUT}/contacts.parquet' where other_id>0 and (normal_ns>1e-8 or separation_m<=1e-5) group by all"""
    ).fetchall():
        t = ["lift", "stack", "sort"][int(ti)]
        key = t, int(e), "3b" if p else "3a"
        name = m[key]["names"][int(other)]
        if name.endswith(("/gripper_link", "/moving_jaw_so101_v1_link")):
            result.setdefault((*key, ROLES[int(j)], name.split("/")[0]), []).extend(ts)
    return result


if __name__ == "__main__":
    contacts_by_arm = read_contacts()
    benchmark()
