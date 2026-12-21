"""Refit the TA archive geometry using the original trial.py measurements and objective."""

import json
import sys
from multiprocessing import get_context
from pathlib import Path

import geometry as model
import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent

SIGMA = np.array([4, 5, 6, 4, 3, 5, 5, 1, 6, 22, 38, 6, 6, 6, 38, 1.0])
LIMIT = np.array([10, 10, 12, 10, 7, 13, 13, 3, 22, 46, 82, 18, 18, 18, 115, 2.8])
SEED = 12162026


def fit(rows, side, start, fixed=None, free=False, tips=True, wide=False):
    # Fixed camera center matches the published "seat" fit.
    use = [j for j in range(16) if (free or j not in (8, 9, 10)) and j != fixed]
    contact = model.closure(rows, side)
    samples = model.samples(rows, side)
    lm = LANDMARKS[side]
    x = start.copy()

    def residual(z):
        x[use] = z
        parts = [
            np.tile(x[use] / SIGMA[use], 10),
            np.tile(contact(x).ravel(), 4),
            (model.projection(x, side, samples)[:, ::2] / 35).ravel(),
        ]
        if tips:
            parts.append(np.tile(model.finger(x, side, lm).ravel() / 9, 5))
        return np.concatenate(parts)

    bounds = LIMIT.copy()
    if wide:
        bounds[:7] = 25
    result = least_squares(
        residual,
        x[use],
        bounds=(-bounds[use], bounds[use]),
        loss="soft_l1",
        max_nfev=60,
        x_scale="jac",
        ftol=1e-5,
    )
    x[use] = result.x
    # Compare data loss separately, including no prior on the profiled axis.
    r = residual(result.x)[10 * len(use) :]
    return {
        "x": x.tolist(),
        "cost": float(result.cost),
        "data": float((np.hypot(1, r) - 1).sum()),
        "status": result.status,
        "iterations": result.nfev,
        "n": len(rows),
        "frames": len(samples[0]),
    }


def score(rows, side, params):
    x = np.array(params)
    q = np.stack([d["q"][d["t"], :5] for d in rows])
    cube = np.stack([d["v"][:2] for d in rows])
    p, r = model.fk(q + x[:5], side)
    xy = (p + x[5:8] + r @ [7.1, 0.0, -90.0])[:, :2]
    samples = model.samples(rows, side)
    err = model.projection(x, side, samples)
    return [
        float(np.median(np.linalg.norm(xy - cube, axis=1))),
        float(np.median(np.mean(abs(err), axis=1))),
    ]


def run(job):
    side, mode, key = job
    train, test = SPLITS[side]
    start = START[side].copy()
    opts = {}
    if mode in ("boot", "boot_free"):
        if mode == "boot_free":
            opts["free"] = True
            start = FREE[side].copy()
        rng = np.random.default_rng(SEED + key)
        train = [
            group[i]
            for group in GROUPS[side]
            for i in rng.integers(len(group), size=len(group))
        ]
    elif mode == "task":
        train = GROUPS_TASK[key]
        # Independent neutral arm and base, same assumed camera center and initial focal.
        start[:] = 0
        start[8:11] = [2, 28, 60]
        start[14] = 80
        opts["tips"] = False
    elif mode == "profile":
        j, value = key
        start[j] = value
        opts["fixed"] = j
    elif mode == "free_profile":
        opts["free"] = True
        start = FREE[side].copy()
        j, value = key
        if j is not None:
            start[j] = value
            opts["fixed"] = j
    elif mode == "no_tips":
        opts["tips"] = False
    elif mode == "wide":
        opts["wide"] = True
    elif mode == "free":
        opts["free"] = True
    result = fit(train, side, start, **opts)
    if not mode.startswith("boot"):
        result["held"] = (
            score(test, side, result["x"])
            if mode != "task"
            else {
                k: score(v, side, result["x"])
                for k, v in GROUPS_TASK.items()
                if v[0]["side"] == side and k != key
            }
        )
    return [side, mode, key, result]


def initialize():
    global FREE, LANDMARKS, SPLITS, START, GROUPS, GROUPS_TASK
    FREE = {}
    rows = model.read()
    LANDMARKS, SPLITS, START, GROUPS, GROUPS_TASK = {}, {}, {}, {}, {}
    for side in ("right", "left"):
        LANDMARKS[side] = tuple(model.data[f"{side}_lm{i}"] for i in range(3))
        START[side] = model.data[side + "_start"]
        sub = [d for d in rows if d["side"] == side]
        train = [d for d in sub if not d["hold"]]
        SPLITS[side] = train, [d for d in sub if d["hold"]]
        FREE[side] = np.array(fit(train, side, START[side], free=True)["x"])

        def label(d, side=side):
            if side == "right":
                return d["task"]
            return "left_A" if d["i"] < 49 else "left_B"

        groups = sorted(set(map(label, sub)))
        GROUPS[side] = [
            [d for d in train if label(d) == k]
            for k in groups
            if any(label(d) == k for d in train)
        ]
        GROUPS_TASK.update({k: [d for d in sub if label(d) == k] for k in groups})


if __name__ == "__main__":
    initialize()
    jobs = []
    for side, start in START.items():
        jobs += [(side, "base", 0), (side, "free", 0)]
        jobs += [
            (side, "task", k) for k, v in GROUPS_TASK.items() if v[0]["side"] == side
        ]
        for j in range(5):
            values = {0.0, *[round(start[j] + d, 3) for d in (-4, -2, -1, 1, 2, 4)]}
            if j == 2:
                values.update(range(-12, 1))
            jobs += [
                (side, "profile", (j, float(v)))
                for v in sorted(values)
                if abs(v) <= LIMIT[j]
            ]
    jobs += [(side, "boot", i) for i in range(500) for side in START]
    extra = []
    for side in START:
        for j in [None, 0, 1, 2, 3, 4]:
            for v in range(-12, 1, 2) if j == 2 else [0]:
                extra.append((side, "free_profile", (j, v)))
        extra.extend([(side, "no_tips", None), (side, "wide", None)])
    extra += [(side, "boot_free", i) for i in range(500) for side in START]
    with get_context("spawn").Pool(4, initializer=initialize) as pool:
        for filename, batch in [("alternate", extra), ("fits", jobs)]:
            if "--alternate-only" in sys.argv and filename == "fits":
                continue
            with (HERE / (filename + ".jsonl")).open("w") as f:
                for i, record in enumerate(pool.imap(run, batch)):
                    print(json.dumps(record), file=f, flush=True)
                    if i % 100 == 0:
                        print(filename, i, flush=True)
