"""Partial-support fusion. Lengths in mm and time in recording frames."""

import itertools

import numpy as np

from scripts.phase4b.track import bridge, dist, r
from scripts.phase4b.track import solve as seed


def hide(obs, j, blocked):
    mask = blocked if j is None else np.ones(len(blocked), bool)
    return (
        *obs[:3],
        np.where(mask[:, None], 0, obs[3]),
        obs[4] & ~mask[:, None],
        np.where(mask, 0, obs[5]),
        obs[6] | mask,
    )


def edge_support(c, raw, role):
    # Long boundary tangents supply more precise plane orientation than sampled
    # directions. Ignore the image border and short jagged segmentation edges.
    _, _, _, f, k = c
    normals = np.zeros((len(raw), 6, 2))
    hits = np.zeros((len(raw), 6))
    weight = np.zeros((len(raw), 6))
    for i, rec in enumerate(raw):
        a = rec[1 if role == "red" else 2]
        if rec[0] or a is None or a[0] < 1800:
            continue
        hull = np.asarray(a[2], float)
        u = (hull - [320, 240]) / f
        v = u
        for _ in range(6):
            v = u / (1 + k * (v * v).sum(1, keepdims=True))
        uv = v * f
        delta = np.roll(uv, -1, axis=0) - uv
        lengths = dist(delta)
        j = 0
        for h in np.argsort(-lengths):
            if lengths[h] < 45 or j >= 6:
                break
            mid = (hull[h] + hull[(h + 1) % len(hull)]) / 2
            if (mid < [12, 12]).any() or (mid > [627, 467]).any():
                continue
            normal = np.array([delta[h, 1], -delta[h, 0]]) / lengths[h]
            if normal @ (uv[h] - uv.mean(0)) < 0:
                normal = -normal
            normals[i, j] = normal
            hits[i, j] = uv[h] @ normal
            weight[i, j] = min(3, lengths[h] / 60)
            j += 1
    return normals, hits, weight


def linearize(p, R, c, edges=None):
    # Jacobian of each extremal vertex along sixteen silhouette normals.
    eye, A, f = c[:3]
    offsets = r.VERTICES @ R.transpose(0, 2, 1)
    local = (p[:, None] + offsets - eye[:, None]) @ A
    z = local[:, :, 2].clip(10)
    uv = local[:, :, :2] / z[:, :, None]
    axes = np.broadcast_to(r.DIR.T, (len(p), 16, 2)) if edges is None else edges[0]
    h = uv @ axes.transpose(0, 2, 1)
    idx = h.argmax(1)
    rows = np.arange(len(p))[:, None]
    mx = h[rows, idx, np.arange(axes.shape[1])]
    d = np.concatenate((axes, -mx[..., None]), 2)
    d = (d @ A.transpose(0, 2, 1)) * (f / z[rows, idx])[..., None]
    return mx * f - (c[3] if edges is None else edges[1]), np.concatenate(
        (d, np.cross(offsets[rows, idx], d) * 0.04), 2
    )


def surrounding(v):
    return (
        v[np.maximum(0, np.arange(len(v)) - 1)]
        + v[np.minimum(len(v) - 1, np.arange(len(v)) + 1)]
    ) / 2


def refine(t, obs, arms, omit=-1, edges=None):
    p, A, q, sig, floor = seed(obs, arms, t, omit)
    if not np.isfinite(p).all():
        return p, A, q, sig
    n = len(p)
    i = np.arange(n)
    eyes = list(arms.values())
    tools = np.stack([g + B @ [12, 0, -103] for g, B, _ in eyes], 1)
    jaw = np.stack([a[2] for a in eyes], 1)
    areas = np.stack([c[5] * (~c[6]) for c in obs[1:]], 1)
    # A missing wrist leaves weak top-only constraints. Use the independent
    # development-set median grip center as a bounded prior, never as evidence.
    absent = np.stack(
        [np.full(n, not np.any(areas[:, j] > 1800)) for j in range(len(eyes))], 1
    )
    # Choose the active wrist by image support, falling back to proximity.
    choice = (np.minimum(areas / 12000, 1) * 200 - dist(tools - p[:, None])).argmax(1)
    tool = tools[i, choice]
    large = areas[i, choice] > 12000
    grip = tools.copy()
    for j, (g, R, _) in enumerate(eyes):
        offset = [8, -2.7, -96] if list(arms)[j] == "left" else [6, -0.4, -97]
        grip[:, j] = g + R @ offset
    nearest = dist(grip - p[:, None]).argmin(1)
    missing = absent[i, nearest] & ((areas < 1800).all(1))
    choice[missing] = nearest[missing]
    tool[missing] = grip[i, choice][missing]
    G = np.stack([a[1] for a in eyes], 1)[i, choice]
    active = (jaw[i, choice] > 22) & (jaw[i, choice] < 36)
    patch = active & large & (dist(p - tool) < 75)
    # Do not let a missing view erase a short, visually supported carry interval.
    carry = (np.convolve(patch.astype(float), np.ones(7), "same") >= 3) & active
    # A lifted object projects away from the table center. Test its center ray at
    # jaw height before accepting a table solution under a closed moving hand.
    at_height = r.project_centers(obs[0], np.maximum(15, tool[:, 2]))
    possible = active & (dist(at_height - tool) < 42) & (obs[0][5] > 280) & ~obs[0][6]
    carry |= (
        (np.convolve(possible.astype(float), np.ones(7), "same") >= 3) & active & ~large
    )
    table = (floor[:, 5] > 0) & ~carry
    clean = (floor[:, 4] > 0) & ~carry
    angle = r.timing(t)
    offsets = [angle["front"]] + [
        angle[s + "_wrist" if t == "sort" else "wrist"] for s in arms
    ]
    enabled = [(c[5] > (100 if j == 0 else 1450)) & ~c[6] for j, c in enumerate(obs)]
    for j in range(len(eyes)):
        enabled[j + 1] &= (choice == j) & (dist(p - tool) < 155)
    wrist = np.logical_or.reduce(enabled[1:])
    top = enabled[0]
    # The observed patch must fit inside the projected object. A hidden silhouette
    # edge need not coincide with an edge of the occluder.
    partial = (~clean) & (obs[0][5] < 1650)

    def residual(d, j):
        if j == 0:
            return np.where(d > 0, d * np.where(partial[:, None], 0.09, 0.95), d)
        return np.where(obs[j][4] | (d < 0), d, 0.0)

    def cost(x, U):
        value = np.zeros(n)
        for j, c in enumerate(obs):
            y = r.predict(r.shift(x, offsets[j]), U, c, 30) - c[3]
            v = residual(y, j) / (3 if j == 0 else 14)
            value += enabled[j] * np.log1p(v * v).mean(1)
        return value + np.where(
            carry, 0.001 * dist(x - tool) ** 2, 0.0007 * (x[:, 2] - 15) ** 2
        )

    best = cost(p, A)
    for cand in [at_height, tool]:
        score = cost(cand, G)
        use = carry & ~wrist & (score < best)
        best[use] = score[use]
        p[use] = cand[use]
        A[use] = G[use]
    # Rigidly oriented, table and unconstrained hypotheses compete on image evidence.
    for j, c in enumerate(obs[1:]):
        z = np.where(carry, np.maximum(15, tool[:, 2]), 15)
        on_plane = r.project_centers(c, z)
        for cand, rotation in [(on_plane, A), (tool, G), (p, G), (on_plane, G)]:
            for yaw in [0, 0.38, -0.38, 0.77]:
                U = rotation @ r.rot(np.array([0.0, 0.0, yaw]))
                score = cost(cand, U)
                use = (
                    enabled[j + 1]
                    & (dist(cand - tool) < 95)
                    & (score + 0.03 < best)
                    & ~table
                )
                best[use] = score[use]
                p[use] = cand[use]
                A[use] = U[use]
    no_patch = missing & active & (dist(p - tool) < 40) & (t == "sort")
    anchor = p.copy()
    single = top & ~wrist
    # A small overhead patch has little depth information.
    anchor[single & carry, 2] = np.maximum(tool[single & carry, 2], 15)
    # Joint temporal refinement. No constraint attaches the cube to the fingers.
    for iteration in range(10):
        H = np.zeros((n, 6, 6))
        b = np.zeros((n, 6))
        err = []
        for j, c in enumerate(obs):
            d, J = linearize(r.shift(p, offsets[j]), A, c)
            y = residual(d, j)
            scale = 2.5 if j == 0 else 12
            w = enabled[j][:, None] / (scale**2 + 0.13 * y * y)
            if j == 0:
                w *= np.where(d > 0, np.where(partial[:, None], 0.09, 0.95), 1.0)
            else:
                w *= c[4] | (d < 0)
            H += J.transpose(0, 2, 1) @ (w[..., None] * J)
            b += np.einsum("nki,nk->ni", J, w * d)
            err.append(np.mean(abs(y), 1))
            if j and edges and j != omit:
                de, Je = linearize(r.shift(p, offsets[j]), A, c, edges[j])
                we = enabled[j][:, None] * edges[j][2] / (9**2 + 0.09 * de**2)
                H += Je.transpose(0, 2, 1) @ (we[..., None] * Je)
                b += np.einsum("nki,nk->ni", Je, we * de)
        # Image-only information, before adding regularization or kinematic priors.
        info = H[:, :3, :3].copy()
        I = np.eye(3)
        H += np.diag([0.035] * 3 + [0.14] * 3)
        ref = np.where(carry[:, None], tool, p * 0)
        local = np.einsum("nji,nj->ni", G, p - ref)
        stable = carry & np.roll(carry, 1) & np.roll(carry, -1)
        stable[[0, -1]] = False
        local_diff = np.einsum("nij,nj->ni", G, local - surrounding(local))
        diff = np.where(stable[:, None], local_diff, p - surrounding(p))
        w = 0.14 / np.hypot(1, dist(diff) / 4)
        H[:, :3, :3] += I * w[:, None, None]
        b[:, :3] += w[:, None] * diff
        b[:, :3] += (p - anchor) / 225.0
        pull = carry * 0.011 / (1 + (dist(p - tool) / 18) ** 2)
        H[single, 2, 2] += 0.35
        b[single, 2] += 0.35 * (p[single, 2] - anchor[single, 2])
        H[:, :3, :3] += I * pull[:, None, None]
        b[:, :3] += pull[:, None] * (p - tool)
        ground = np.where(
            table,
            3.0,
            np.where(~carry & (tool[:, 2] < 40) & (t != "stack"), 0.13, 0.001),
        )
        H[:, 2, 2] += ground
        b[:, 2] += ground * (p[:, 2] - 15)
        step = np.linalg.solve(H, -b[..., None])[..., 0]
        update = (wrist | top) & ~table
        p[update] += np.clip(step[update, :3], -5, 5)
        U = r.rot(0.04 * np.clip(step[:, 3:], -1, 1)) @ A
        A[update] = U[update]
        p[update, 2] = np.maximum(p[update, 2], 15 * abs(A[update, 2]).sum(1))
    # Bound single-camera updates when depth is unconstrained. Blend toward
    # a plausible grasp only for nearby, closed jaws. Do not assign new grades.
    prior = tool.copy()
    prior[:, 2] = np.maximum(prior[:, 2], 15)
    p[no_patch] = p[no_patch] * 0.42 + 0.58 * prior[no_patch]
    # Preserve the old confidence requirements for single-view fits. Additional
    # multi-view evidence requires two fresh observations and informative normals.
    wr = np.stack(err[1:], 1)[i, choice]
    nvis = np.stack([c[4].sum(1) for c in obs[1:]], 1)[i, choice]
    sufficient = (nvis >= 6) & (np.linalg.eigvalsh(info)[:, 0] > 0.06)
    agreement = top & wrist & sufficient & (err[0] < 4) & (wr < 15) & (obs[0][5] > 360)
    q[agreement] = 0
    q[(q == 0) & ~(wrist & top)] = 1
    q[(q < 2) & wrist & (wr > 32) & ~clean] = 3
    q[(q < 2) & top & (err[0] > 7) & ~table] = 3
    q[no_patch | ~(wrist | top)] = 3
    sig[agreement, 0] = np.maximum(
        2, np.sqrt(np.trace(np.linalg.inv(info[agreement]), axis1=1, axis2=2))
    )
    sig[agreement, 1] = np.deg2rad(10)
    # Keep visual hypotheses for partial observations. Bridge only complete blackouts.
    blank = ~(wrist | top)
    temp = q.copy()
    temp[~blank] = 1
    before_gap = p.copy()
    bridge(p, A, temp)
    # Interpolate short gaps in tool space only between two visually consistent
    # endpoints. Do not assign observed status to any interpolated pose.
    ix = np.flatnonzero(~blank)
    for a, b in itertools.pairwise(ix):
        if not (
            1 < b - a <= 6
            and wrist[a]
            and wrist[b]
            and active[a : b + 1].all()
            and choice[a] == choice[b]
        ):
            continue
        u = (before_gap[a] - tool[a]) @ G[a]
        v = (before_gap[b] - tool[b]) @ G[b]
        if dist(u - v) > 12:
            continue
        local = np.linspace(u, v, b - a + 1)
        p[a + 1 : b] = tool[a + 1 : b] + np.einsum(
            "nij,nj->ni", G[a + 1 : b], local[1:-1]
        )
    q[q >= 2] = 3
    q[blank & (temp == 2)] = 2
    p[:, 2] = np.maximum(p[:, 2], 15 * abs(A[:, 2]).sum(1))
    sig[q >= 2] = np.nan
    return p, A, q, sig
