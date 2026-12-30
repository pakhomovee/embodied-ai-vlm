"""Seeded selection of informative student states for the calibrated ensemble."""

import os

import numpy as np

from so101.data.supervision import wrist_chain

from .sampling import STRIDE, recovery_signals

HEAVY = os.environ.get("SO101_HEAVY_REPLAY") == "1"
VERSION = 5 if HEAVY else 4
LABELS = ("uniform", "phase", "disagreement", "recovery", "stall")
FRACTIONS = np.array([0.20, 0.25, 0.25, 0.20, 0.10])


def allocation(rows, total):
    """Water-fill from a ten-window floor. Preserve a pool of distinct decisions."""
    cap = np.minimum([r["queries"] for r in rows], 30)
    counts = np.minimum(cap, 10)
    if counts.sum() > total or cap.sum() < total:
        raise ValueError("Insufficient episode capacity or invalid block budget")
    weight = np.array([r["priority"] for r in rows])
    for _ in range(int(total - counts.sum())):
        counts[np.argmax(np.where(counts < cap, weight / (1 + counts - np.minimum(cap, 10)), -1))] += 1
    return counts.tolist()


def hand_pose(chain, q):
    """Batched FK for the pinching point and orientation of commanded poses."""
    p = np.zeros((*q.shape[:-1], 3))
    r = np.eye(3)
    for angle, (offset, basis, axis) in zip(np.moveaxis(np.deg2rad(q), -1, 0), chain, strict=True):
        p += r @ offset
        x, y, z = axis
        skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        a = angle[..., None, None]
        r = r @ basis @ (np.eye(3) + np.sin(a) * skew + (1 - np.cos(a)) * (skew @ skew))
    return p + r @ np.array([0.018, 0, -0.094]), r


def disagreement(env, actual, target, bits, desired, start):
    """Compare feasible commands. A large outlier cannot dominate a trajectory."""
    delta = np.minimum(abs(actual - target) / 5, 1).mean(-1)
    score = 0.30 * delta + 0.30 * (bits != desired)
    for i, side in enumerate(env.arms):
        chain = wrist_chain(env.station.arm, camera=False, side=side)
        p, r = hand_pose(chain, actual[..., i, :])
        goal, rotation = hand_pose(chain, target[..., i, :])
        origin, _ = hand_pose(chain, start[..., i, :])
        gap = np.linalg.norm(p - goal, axis=-1)
        angle = np.linalg.norm(r - rotation, axis=(-1, -2))
        away = gap > np.linalg.norm(origin - goal, axis=-1) + 0.002
        score[..., i] += (
            0.20 * np.minimum(gap / 0.025, 1) + 0.10 * np.minimum(angle / 0.30, 1) + 0.10 * away
        )
    return score.max(-1)


def signals(student, cmd, centers, score):
    """Detect stalled motion per arm. Park and intentional holds do not count."""
    phases = student[::STRIDE]
    n, arms = phases.shape
    blocks = np.full((n, STRIDE, arms), "", dtype=student.dtype)
    tags = recovery_signals(student, blocks)
    blocks.reshape(-1, arms)[: len(student)] = student
    stall = np.zeros(n, bool)
    span = 6
    if n > span:
        q = cmd[::STRIDE].reshape(n, arms, 6)
        for a in range(arms):
            active = ~np.isin(phases[:, a], ("park", "hold", "done", "retreat"))
            role = arms - 1 - a
            xyz = centers[:, role]
            quiet = np.linalg.norm(xyz[span:] - xyz[:-span], axis=1) < 0.003
            repeated = np.max(abs(q[span:, a, :5] - q[:-span, a, :5]), axis=1) < 5
            stuck = quiet & repeated & active[span:] & active[:-span] & (score[span:] > 0.075)
            stall[span:] |= stuck
            stall[:-span] |= stuck
    return blocks, tags, stall


def choose(seed, windows, tags, stall, scores, features, budget, available=None, *, reserved=(), quarter_picks=None, heavy=HEAVY):
    """Use temporal strata, phase entries, pre/post failures, and capped errors."""
    rng = np.random.default_rng([seed, 1281, budget])
    n, _, arms = windows.shape
    free = np.ones(n, bool) if available is None else available.copy()
    budget = min(int(free.sum()), budget)
    quotas = np.floor(FRACTIONS * budget).astype(int)
    quotas[np.argsort(quotas - FRACTIONS * budget, kind="stable" if heavy else "quicksort")[: budget - sum(quotas)]] += 1
    picked = np.full(n, "", dtype="U12")
    diversity = np.ones(n)
    times = np.arange(n)

    def take(k, candidates, weight=None):
        ids = np.flatnonzero(free & candidates)
        if not len(ids) or not quotas[k]:
            return False
        w = np.ones(len(ids)) if k == 0 else diversity[ids].copy()
        if weight is not None:
            w *= weight[ids]
        i = rng.choice(ids, p=w / w.sum())
        picked[i] = LABELS[k]
        free[i] = False
        quotas[k] -= 1
        gap = np.max(abs(features - features[i]), axis=1).astype(float)
        if heavy:
            gap[~(windows[:, 0] == windows[i, 0]).all(axis=1)] = np.inf
        diversity[:] = np.minimum(
            diversity, np.where(gap < 1, 0.025, np.where(abs(times - i) < 3, 0.25, 1.0))
        )
        return True

    if heavy:
        # Carry exactly the four quarter picks through both stages.
        if budget >= 4:
            extra = max(0, int(quotas[0]) - 4)
            quotas[0] = 4
            if not extra and quotas.sum() > budget:
                for _ in range(quotas.sum() - budget):
                    quotas[1 + np.argmax(quotas[1:])] -= 1
            for j, group in enumerate(np.array_split(times, 4)):
                candidates = (times >= group[0]) & (times <= group[-1])
                if len(reserved):
                    candidates &= times == reserved[j]
                if not take(0, candidates):
                    raise ValueError("Missing reserved quarter pick")
                if quarter_picks is not None:
                    quarter_picks.append(int(group[np.flatnonzero(picked[group] == "uniform")[0]]))
            quotas[0] = extra
        while take(0, free):
            pass
    else:
        for group in np.array_split(times, max(1, quotas[0])):
            take(0, (times >= group[0]) & (times <= group[-1]))
    # Allocate before and after each event, alternating arms on Sort.
    for a in rng.permutation(arms):
        events = np.flatnonzero(tags[:, a] != "")
        events = rng.permutation(events)
        for i in events:
            if not quotas[3]:
                break
            offsets = (0, -1) if arms == 2 else (0, -1, -3, 1)
            for off in offsets:
                take(3, times == i + off)
            if arms == 2:
                break
    for i in np.flatnonzero(stall & ~np.r_[False, stall[:-1]]):
        take(4, times == i)
    while take(4, stall):
        pass
    phases = (
        ["close", "release", "lower", "carry", "raise", "descend", "approach"]
        if np.isin(windows, ["raise", "carry", "release", "lower"]).any()
        else ["close", "descend", "lift", "hold", "approach"]
    )
    for phase in phases:
        for a in rng.permutation(arms):
            match = windows[:, :, a] == phase
            entry = (match[:, 1:] & ~match[:, :-1]).any(1)
            entry[1:] |= match[1:, 0] & ~match[:-1, 0]
            take(1, match.any(1), 1.0 + 6 * entry)
    while take(2, free, 0.01 + scores**2):
        pass
    # Reassign unavailable categories without duplication.
    quotas[2] = quotas.sum()
    while take(2, free, 0.20 + scores):
        pass
    ids = np.flatnonzero(picked != "")
    if len(ids) != budget:
        raise RuntimeError("Selection budget mismatch")
    return ids, picked[ids]


def shortlist(env, seed, student, commands, refs, centers, bits, desired, budget, initial):
    cmd = np.stack(commands).reshape(len(commands), len(env.arms), 6)
    start = np.concatenate((initial[None], cmd[:-1]))[::STRIDE, :, :5]
    error = disagreement(
        env,
        cmd[::STRIDE, :, :5],
        np.stack(refs)[..., :5],
        np.stack(bits)[::STRIDE],
        np.stack(desired),
        start,
    )
    centers = np.stack(centers)
    windows, tags, stall = signals(student, cmd, centers, error)
    features = np.column_stack(
        (
            start.reshape(len(start), -1) / 3,
            centers.reshape(len(start), -1) / 0.004,
            cmd[::STRIDE, :, 5] / 6,
        )
    )
    reserved = []
    ids, _ = choose(seed, windows, tags, stall, error, features, budget, quarter_picks=reserved)
    return ids, (features, stall, np.stack(bits), start[ids], reserved)


def stage(
    path,
    env,
    result,
    data,
    student,
    ids,
    history,
    states,
    cmd,
    rows,
    actions,
    close,
    mask,
    phases,
    tags,
    a,
    b,
    trace,
):
    """Keep candidate metadata until the entire task block has its allocation."""
    import json

    features, stall, bits, start, reserved = data
    steps = ids[:, None] * STRIDE + np.arange(STRIDE)
    valid = (steps < len(cmd)) & mask[:, :STRIDE]
    steps = np.minimum(steps, len(cmd) - 1)
    actual = cmd.reshape(len(cmd), len(env.arms), 6)[steps, :, :5]
    target = actions[:, :STRIDE] * a + b
    diff = disagreement(env, actual, target, bits[steps], close[:, :STRIDE], start[:, None])
    scores = np.zeros(len(tags))
    scores[ids] = (diff * valid).sum(1) / valid.sum(1)
    novelty = len(np.unique(np.rint(features[ids]), axis=0)) / len(ids)
    result.update(
        sampler=VERSION,
        queries=len(ids),
        priority=float(
            (0.5 + novelty)
            * (
                1
                + 0.65 * (result["reason"] != "success")
                + min(0.5, 0.08 * np.count_nonzero(tags))
                + scores[ids].mean()
            )
        ),
    )
    with path.with_suffix(".writing").open("wb") as f:
        np.savez(
            f,
            row=json.dumps(result),
            ids=ids,
            reserved=np.asarray(reserved, int),
            student=student,
            history=history,
            states=states,
            commands=cmd,
            pairs=trace['pairs'],
            issued=trace['issued'],
            observations=trace['readings'],
            initial=trace['initial'],
            xy=np.stack([row[2] for row in rows]),
            vis=np.stack([row[3] for row in rows]),
            held=np.stack([row[4] for row in rows]),
            actions=actions,
            close=close,
            mask=mask,
            phases=phases,
            tags=tags,
            a=a,
            b=b,
            scores=scores,
            stall=stall,
            features=features,
        )
    path.with_suffix(".writing").replace(path.with_suffix(".pool"))
    return result


def finalize(path, count):
    import json

    from so101.data.multitask_windows import make_windows, save_windows

    pool = path.with_suffix(".pool")
    pending = path.with_suffix(".pending")
    with np.load(pool) as z:
        result = json.loads(str(z["row"]))
        ids, tags, phases = z["ids"], z["tags"], z["phases"]
        available = np.zeros(len(tags), bool)
        available[ids] = True
        windows = np.full((len(tags), STRIDE, tags.shape[1]), "", dtype=phases.dtype)
        windows[ids] = phases[:, :STRIDE]
        selected, categories = choose(
            result["seed"], windows, tags, z["stall"], z["scores"], z["features"], count, available,
            reserved=z["reserved"] if HEAVY else ()
        )
        ix = np.searchsorted(ids, selected)
        used, h = np.unique(z["history"][ix], return_inverse=True)
        h = h.reshape(-1, 4)
        states = z["states"]
        samples = make_windows(
            result["task"],
            h,
            states[used][h],
            z["actions"][ix],
            z["close"][ix],
            z["mask"][ix],
            z["xy"][ix],
            z["vis"][ix],
            z["held"][ix],
        )
        frames = np.memmap(
            pending, dtype=np.uint8, mode="r", shape=(len(states), tags.shape[1] + 1, 144, 192, 3)
        )
        result["saved"] = len(ix)
        samples["motor"] = z["pairs"][ix]
        samples["bias"] = np.asarray(result['motor']['bias'])
        samples["delay"] = result['motor']['delay']
        samples["gain"] = z['a']
        samples["cal_offset"] = z['b']
        samples["limits"] = np.asarray(result['motor']['limits'])[:, :5]
        prev = np.concatenate([z["initial"][None],z["issued"]],axis=0)
        samples["previous"] = prev[selected * STRIDE,:,:5]
        np.savez(
            path.with_suffix(".npz"),
            row=json.dumps(result),
            steps=selected * STRIDE,
            phases=phases[ix],
            recovery=tags[selected],
            commands=z["commands"],
            issued=z["issued"],
            observations=z["observations"],
            initial=z["initial"],
            student_phases=z["student"],
            a=z["a"],
            b=z["b"],
            candidates=ids * STRIDE,
            categories=categories,
            reserved=z["reserved"] if HEAVY else [],
            disagreement=z["scores"][selected],
            stall=z["stall"][selected],
        )
        save_windows(path, samples, frames[used].transpose(0, 1, 4, 2, 3))
    pool.unlink()
    pending.unlink()
    return result
