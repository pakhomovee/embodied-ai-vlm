"""Multi-view cube support fitting. Internal lengths mm. No simulated trajectory inputs."""

import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import numpy as np
from omegaconf import OmegaConf

from scripts.fit_arm_geometry import DIR, VERTICES, g, unpack
from scripts.fit_demo_motion import REPORT
from scripts.geometry_fit import PROFILE, fk, joints, replay, source_pixels, top
from scripts.phase4.extract import OUT, ROOT, read
from so101.simulator.front import rebase_rays

DATA = OUT / "trajectory_v2"
AXES = np.eye(3)
SYM = np.stack(
    [
        m
        for perm in itertools.permutations(AXES)
        for signs in itertools.product([-1, 1], repeat=3)
        if np.linalg.det(m := np.array(perm) * signs) > 0
    ]
)


def angle(R):
    return np.arccos(
        np.clip((np.max(np.einsum("...ij,kij->...k", R, SYM), axis=-1) - 1) / 2, -1, 1)
    )


def rot(v):
    a = np.linalg.norm(v, axis=-1)[..., None, None]
    x, y, z = np.moveaxis(v, -1, 0)
    zero = x * 0
    K = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=-1).reshape(
        *x.shape, 3, 3
    )
    return AXES + K * np.sinc(a / np.pi) + 0.5 * (K @ K) * np.sinc(a / (2 * np.pi)) ** 2


def quat(R):
    vec = np.stack([cv2.Rodrigues(m)[0][:, 0] for m in R])
    a = np.linalg.norm(vec, axis=1, keepdims=True)
    return np.c_[np.cos(a * 0.5), 0.5 * vec * np.sinc(a * 0.5 / np.pi)]


def matrix(q):
    q = q.astype(float)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w = q[..., 0, None, None]
    x, y, z = np.moveaxis(q[..., 1:], -1, 0)
    o = x * 0
    K = np.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(*x.shape, 3, 3)
    return AXES + 2 * (w * K + K @ K)


@lru_cache(None)
def cfg(task, profile):
    return OmegaConf.to_container(
        OmegaConf.load(ROOT / f"configs/{profile}/{task}.yaml")
    )


@lru_cache(None)
def timing(task):
    return {
        v: r["timing"]["frames"]
        for v, r in json.loads(REPORT.read_text())[task].items()
    }


def shift(a, d):
    ix = np.clip(np.arange(len(a)) + d, 0, len(a) - 1)
    i = ix.astype(int)
    return a[i] + (ix - i).reshape(-1, *([1] * (a.ndim - 1))) * (
        a[np.minimum(i + 1, len(a) - 1)] - a[i]
    )


def cameras(task, ep, profile="wrist_fit", delay=0):
    c = cfg(task, profile)
    q = joints(task)[ep]
    front = top(task, ep < 49)
    p, R, K, _D, _r = front
    delta = np.array(c["cameras"]["front_viewpoint_delta_m"]) * 1000
    cams = [
        (
            "front",
            np.tile(p + delta, (len(q), 1)),
            np.tile(R, (len(q), 1, 1)),
            K[0, 0],
            (front, delta),
        )
    ]
    arms = {}
    for side in ("left", "right") if task == "sort" else ("right",):
        view = side + "_wrist" if task == "sort" else "wrist"
        model = c["arm"]["ta"][side]
        angles = q[:, :6] if side == "left" else q[:, -6:]
        gp, gr = fk(angles, side, model)
        arms[side] = (gp, gr, angles[:, 5])
        P, A = fk(shift(angles, timing(task)[view] + delay), side, model)
        origin, axes, f = g.optics(unpack(model), side)
        cams.append((view, P + A @ origin, A @ axes, f, model.get("wrist_k1", 0)))
    return cams, arms


def observation(camera, features, role, *, center=(320, 240)):
    view, P, A, f, lens = camera
    n = len(features)
    obs = np.zeros((n, 16))
    valid = np.zeros_like(obs, bool)
    area = np.zeros(n)
    repeated = np.array([r[0] for r in features])
    for i, r in enumerate(features):
        a = r[1 if role == "red" else 2]
        if a is None or len(a[2]) < 3:
            continue
        uv = np.array(a[2], float)
        if view == "front":
            (p, R, K, D, radius), delta = lens
            ray = rebase_rays(source_pixels(uv, K, D, radius), R, p[2], delta, plane=15.0)
        else:
            d = (uv - center) / f
            ray = d
            for _ in range(6):
                ray = d / (1 + lens * (ray**2).sum(1, keepdims=True))
        support = (ray * f) @ DIR
        obs[i] = support.max(0)
        pts = uv[support.argmax(0)]
        valid[i] = ((pts > 2) & (pts < [637, 477])).all(1)
        area[i] = a[0]
    return (P, A, f, obs, valid, area, repeated)


def predict(x, R, cam, size):
    p, A, f = cam[:3]
    local = ((VERTICES * (size / 30)) @ R.swapaxes(-1, -2) + (x - p)[..., None, :]) @ A
    return ((local[..., :2] * f / np.maximum(local[..., 2:], 10)) @ DIR).max(-2)


def project_centers(obs, z):
    p, A, f, h = obs[:4]
    ray = np.c_[
        (h[:, 0] - h[:, 8]) / (2 * f), (h[:, 4] - h[:, 12]) / (2 * f), np.ones(len(h))
    ]
    ray = np.einsum("nij,nj->ni", A, ray)
    return p + ray * ((z - p[:, 2]) / ray[:, 2])[:, None]


def planar(obs, size, z):
    x = project_centers(obs, z)
    a = np.arange(18) * np.pi / 36
    R = rot(np.c_[a * 0, a * 0, a])
    p, A, f, h = obs[:4]
    pred = predict(x[:, None], R[None], (p[:, None], A[:, None], f), size)
    e = np.mean(abs(pred - h[:, None]), axis=2)
    U = R[e.argmin(1)]
    # Correct perspective bias of bounding-box centers with an XY-only support fit.
    for _ in range(2):
        hit = predict(x, U, obs, size)
        J = np.stack([predict(x + d, U, obs, size) - hit for d in AXES[:2]], -1)
        rhs = np.einsum("nji,nj->ni", J, h - hit)
        x[:, :2] += np.clip(
            np.linalg.solve(
                J.transpose(0, 2, 1) @ J + np.eye(2) * 0.01, rhs[..., None]
            )[..., 0],
            -2,
            2,
        )
    return x, U, np.mean(abs(predict(x, U, obs, size) - h), axis=1)


def align(a, b):
    # Equivalent orientation of b closest to a.
    ix = np.argmax(np.einsum("nij,kij->nk", b.transpose(0, 2, 1) @ a, SYM), 1)
    return b @ SYM[ix]


def solve(obs, arms, size=30, stack=False, omit=-1, delay=0.4, *, temporal=False):
    n = len(obs[0][0])
    table, flat, err = planar(obs[0], size, np.full(n, size / 2))
    clean = (obs[0][5] > 1300) & (err < 4.2) & (omit != 0)
    # Choose the closest arm by independent top projection and visible wrist support.
    tools = np.stack(
        [p + R @ np.array([14, 0, -98]) for p, R, j in arms.values()], axis=1
    )
    jaws = np.stack([a[2] for a in arms.values()], 1)
    rotations = np.stack([a[1] for a in arms.values()], 1)
    use = np.stack(
        [(a[5] > 1800) & (idx != omit) for idx, a in enumerate(obs[1:], 1)], axis=1
    )
    ids = np.arange(n)
    dist = np.linalg.norm(tools - table[:, None], axis=2)
    if omit == 0:
        dist[:] = 0
    choice = (dist - 200 * use + np.maximum(jaws - 36, 0) * 3).argmin(1)
    tool = tools[ids, choice]
    gr = rotations[ids, choice]
    closed = (jaws[ids, choice] < 36) & (jaws[ids, choice] > 24) & use.any(1)
    near = (np.linalg.norm(tool - table, axis=1) < 85) | ~clean
    substantial = np.stack([a[5] > 12000 for a in obs[1:]], 1)[ids, choice]
    held = closed & near & substantial & (tool[:, 2] > size / 2 + 4)
    if stack and omit != 1:
        # The supporting cube can enter the wrist only after the carried cube
        # reaches it. Such late visibility is not evidence that it rose with the jaw.
        band = (jaws[:, 0] > 24) & (jaws[:, 0] < 36)
        edge = np.diff(np.r_[False, band, False].astype(int))
        for a, b in zip(
            np.flatnonzero(edge == 1), np.flatnonzero(edge == -1), strict=True
        ):
            initial = slice(max(0, a - 3), min(b, a + 6))
            if not np.any((obs[1][5][initial] > 12000) & ~obs[1][6][initial]):
                held[a:b] = False
    if omit > 0:
        # Without a wrist, only initialize raised hypotheses from measured jaw
        # motion near an independently observed cube. No held-out pixels used.
        relevant = (jaws[:, omit - 1] > 24) & (jaws[:, omit - 1] < 35)
        loc = tools[:, omit - 1]
        plane = project_centers(obs[0], np.maximum(size / 2, loc[:, 2]))
        supported = (np.linalg.norm(plane - loc, axis=1) < 42) & (obs[0][5] > 360)
        use_tool = relevant & supported & (loc[:, 2] > size / 2 + 5) & ~use.any(1)
        tool[use_tool] = loc[use_tool]
        held |= use_tool
    if stack and omit != 0:
        high, rh, eh = planar(obs[0], size, np.full(n, size * 1.5))
        stacked = clean & (eh + 0.4 < err) & (ids > n * 0.55) & ~held
        table[stacked] = high[stacked]
        flat[stacked] = rh[stacked]
    else:
        stacked = np.zeros(n, bool)
    p = table.copy()
    R = flat.copy()
    usable = clean | held
    p[held] = tool[held]
    if held.any():
        start = np.flatnonzero(held & ~np.r_[False, held[:-1]])
        for i in start:
            j = i + 1
            while j < n and held[j] and choice[j] == choice[i]:
                j += 1
            prior = np.flatnonzero(clean[:i])
            yaw = flat[prior[-1]] if len(prior) else AXES
            R[i:j] = gr[i:j] @ gr[i].T @ yaw
    wrist = use.any(1)
    if omit == 0:
        # Without the overhead view an isolated wrist supports only a local hypothesis.
        R[:] = AXES
        p[wrist] = tool[wrist]
        usable = wrist
    if not usable.any():
        return (
            np.full_like(p, np.nan),
            np.tile(AXES, (n, 1, 1)),
            np.full(n, 3),
            np.full((n, len(obs)), np.nan),
            np.full((n, 2), np.nan),
        )
    anchors = ids[usable]
    for j in range(3):
        p[:, j] = np.interp(ids, anchors, p[usable, j])
    R[~usable] = R[np.maximum.accumulate(np.where(usable, ids, anchors[0]))[~usable]]
    seed = p.copy()
    # Initialize missing overhead intervals near the approaching jaw only when supported by a wrist.
    close = (~usable) & wrist & (np.linalg.norm(tool - p, axis=1) < 90)
    p[close, :2] = 0.6 * p[close, :2] + 0.4 * tool[close, :2]
    seed[close] = p[close]
    # When a wrist sees opposite edges, triangulate against a support plane
    # or an independently estimated height. Compare several absolute yaw seeds.
    for j, c in enumerate(obs[1:], 1):
        if j == omit:
            continue
        selected = (choice == j - 1) & use[:, j - 1] & ~clean & ~c[6]
        if not selected.any():
            continue
        z = np.where(held, tool[:, 2], size / 2)
        p0 = project_centers(c, z)
        good = (
            selected
            & (np.linalg.norm(p0 - tools[:, j - 1], axis=1) < 92)
            & (c[4].sum(1) >= 5)
        )
        for candidate in [p0, seed]:
            for yaw in [0, 0.38, -0.38, 0.77]:
                U = rot(np.array([0.0, 0.0, yaw])) @ R

                def score(loc, orient, c=c):
                    diff = predict(loc, orient, c, size) - c[3]
                    return np.mean(
                        abs(np.where(c[4], diff, np.minimum(0, diff))), axis=1
                    )

                accept = good & (score(candidate, U) + 1 < score(p, R))
                p[accept] = candidate[accept]
                R[accept] = U[accept]
    seed = p.copy()
    weight = []
    for i, c in enumerate(obs):
        ok = (c[5] > (360 if i == 0 else 1800)) & ~c[6] & (i != omit)
        if i:
            ok &= np.linalg.norm(tools[:, i - 1] - seed, axis=1) < 145
            # Ignore distant false positives, especially red wiring near the camera.
            initial = predict(seed, R, c, size)
            ok &= ~clean | held | (np.mean(abs(initial - c[3]), 1) < 160)
        elif omit == 0:
            ok[:] = False
        weight.append(ok)
    floor = np.where(stacked, size * 1.5, size * 0.5)
    scale = np.array([1.0, 1.0, 1.0, 0.04, 0.04, 0.04])

    def projected(x, U, i):
        # Align the curve to the camera's observation time, keeping duplicate frames out of the fit.
        return predict(x, U, obs[i], size)

    for it in range(7):
        H = np.tile(np.diag([0.035, 0.035, 0.02, 0.055, 0.055, 0.055]), (n, 1, 1))
        grad = np.zeros((n, 6))
        for i, c in enumerate(obs):
            if not weight[i].any():
                continue
            noise = 2.3 if i == 0 else (24 if len(obs) == 3 and i == 1 else 12)
            q = shift(p, delay if not i else (-0.1 if i == len(obs) - 1 else 0))
            pred = projected(q, R, i)
            diff = pred - c[3]
            valid = c[4] | (diff < 0)
            if i == 0:
                valid &= clean[:, None] | (diff < 4)
            wt = weight[i][:, None] * valid / (noise**2 + diff**2 * 0.18)
            J = np.stack(
                [
                    (projected(q + v[:3], rot(v[3:]) @ R, i) - pred) * 10
                    for v in np.diag(scale * 0.1)
                ],
                -1,
            )
            H += J.transpose(0, 2, 1) @ (J * wt[:, :, None])
            grad += np.einsum("nij,ni->nj", J, wt * diff)
        accel = np.gradient(np.gradient(p, axis=0), axis=0)
        smooth = 0.08 if it < 3 else 0.18
        grad[:, :3] += (
            smooth * (-accel) + (p - seed) / np.where(held[:, None], 14, 8) ** 2
        )
        if temporal:
            # Robust two-sided motion prior, gated by sustained independent visibility.
            local = ((p-tool)[:, None] @ gr)[:,0]
            supported = held & np.roll(held,1) & np.roll(held,-1) & (choice==np.roll(choice,1)) & (choice==np.roll(choice,-1))
            supported[[0,-1]]=False
            innovation = local - (np.roll(local,1,axis=0)+np.roll(local,-1,axis=0))/2
            influence = 0.06*supported/(1+(np.linalg.norm(innovation,axis=1)/3)**2)
            grad[:,:3]+=influence[:,None]*(gr@innovation[...,None])[...,0]
            H[:,:3,:3]+=AXES*influence[:,None,None]
        H[:, :3, :3] += AXES * smooth
        ground = np.where(clean & ~held, 1.3, 0.005)
        H[:, 2, 2] += ground
        grad[:, 2] += ground * (p[:, 2] - floor)
        step = np.linalg.solve(H, -grad[..., None])[..., 0]
        p += np.clip(step[:, :3], -8, 8)
        R = rot(0.04 * np.clip(step[:, 3:], -2, 2)) @ R
        # Dampen single-frame orientation flips without penalizing cube symmetries.
        prev = align(R, np.roll(R, 1, axis=0))
        nxt = align(R, np.roll(R, -1, axis=0))
        delta = (prev + nxt) @ R.transpose(0, 2, 1)
        turn = (delta - delta.transpose(0, 2, 1))[:, [2, 0, 1], [1, 2, 0]] * 0.07
        turn[[0, -1]] = 0
        R = rot(turn) @ R
        p[:, 2] = np.maximum(p[:, 2], size / 2 * np.sum(abs(R[:, 2, :]), 1))
    errors = []
    for i, c in enumerate(obs):
        pred = predict(
            shift(p, delay if not i else (-0.1 if i == len(obs) - 1 else 0)), R, c, size
        )
        errors.append(
            np.where(
                (c[5] > 0) & ~c[6],
                np.mean(
                    abs(np.where(c[4], pred - c[3], np.minimum(0, pred - c[3]))), 1
                ),
                np.nan,
            )
        )
    errors = np.stack(errors, 1)
    consistent = np.stack(weight, 1) & (
        errors < np.array([5] + ([32, 19] if len(obs) == 3 else [19]))
    )
    front = consistent[:, 0] & clean
    multi = (consistent.sum(1) >= 2) & (obs[0][5] > 950)
    quality = np.where(
        multi, 0, np.where(front | ((consistent.sum(1) >= 2) & held), 1, 3)
    )
    # Single-view partial silhouettes stay predictions. Require all four
    # opposing sides and consistent support for the single wrist B class.
    for j, c in enumerate(obs[1:], 1):
        well_seen = c[4][:, [0, 4, 8, 12]].all(1) & (c[4].sum(1) >= 12) & (c[5] > 12000)
        coherent = well_seen & consistent[:, j] & (errors[:, j] < 10)
        quality[
            (quality > 1)
            & coherent
            & np.r_[False, coherent[:-1]]
            & np.r_[coherent[1:], False]
        ] = 1
    gap = ids - np.maximum.accumulate(np.where(quality < 2, ids, -10))
    quality[(quality == 3) & ((gap <= 5) | consistent.any(1))] = 2
    # Conditional uncertainty proxies with explicit evidence floors, not calibrated CIs.
    diag = np.sqrt(np.maximum(0, np.diagonal(np.linalg.inv(H), axis1=1, axis2=2)))
    uncertainty = np.c_[
        np.linalg.norm(diag[:, :3], axis=1), 0.04 * np.linalg.norm(diag[:, 3:], axis=1)
    ]
    uncertainty[quality == 3] = np.nan
    return p, R, quality, errors, uncertainty


def reconstruct(key):
    task, ep = key
    dest = DATA / f"{task}-{ep}.npz"
    if dest.exists():
        return
    cams, arms = cameras(task, ep)
    raw = [read(task, ep, c[0]) for c in cams]
    out = {}
    for side, (p, R, j) in arms.items():
        out[side] = np.c_[p / 1000, quat(R), j]
    for role in ["red"] if task == "lift" else ["red", "green"]:
        obs = [observation(c, a, role) for c, a in zip(cams, raw, strict=True)]
        p, R, qual, err, sig = solve(
            obs, arms, stack=task == "stack", delay=timing(task)["front"]
        )
        out[role] = np.c_[
            p / 1000,
            quat(R),
            qual,
            sig[:, 0] / 1000,
            sig[:, 1],
            err,
            np.stack([a[5] for a in obs], 1),
            np.stack([a[6] for a in obs], 1),
        ]
    tmp = dest.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(dest)
    print(task, ep, flush=True)


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(2) as pool:
        list(
            pool.map(
                reconstruct,
                [
                    (t, i)
                    for t, i in replay.cases(PROFILE)
                    if all(
                        (OUT / f"observations/{t}-{i}-{v}.npz").exists()
                        for v in (
                            ["front", "left_wrist", "right_wrist"]
                            if t == "sort"
                            else ["front", "wrist"]
                        )
                    )
                ],
            )
        )
