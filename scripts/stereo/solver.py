"""Refine one rigid pose against visible support planes and a CAD occluder."""

import itertools
from functools import lru_cache

import cv2
import numpy as np

from scripts.independent.jaw import baseline
from scripts.lift_reset_path import jaws as get_jaws
from scripts.occlusion.fusion import linearize
from scripts.occlusion.report import r
from scripts.phase4.validate import native
from scripts.unified.contact import mesh

jaws = lru_cache(None)(get_jaws)


@lru_cache(None)
def parts():
    # Slice along the fingers. A single convex hull fills the opening.
    out = []
    for name in ["gripper_link", "moving_jaw_so101_v1_link"]:
        v = mesh(name).reshape(-1, 3)
        axis = 2 if name == "gripper_link" else 1
        bins = np.floor(v[:, axis] / 6)
        out.append(
            [
                v[bins == b][:: max(1, int(sum(bins == b) // 120))]
                for b in np.unique(bins)
                if b <= -3
            ]
        )
    return out


def occluder(arm, angle, cam, depth):
    p, G = arm
    P, A, f = cam
    fixed, mobile = parts()
    _, _, T, axis, _ = jaws()
    U = T[:3, :3] @ cv2.Rodrigues(axis * np.deg2rad(angle))[0]
    masks = []
    for v in fixed + [x @ U.T + T[:3, 3] for x in mobile]:
        d = (v @ G.T + p - P) @ A
        d = d[(d[:, 2] > 10) & (d[:, 2] < depth + 5)]
        if len(d) > 2:
            masks.append(cv2.convexHull((d[:, :2] * f / d[:, 2:]).astype("f")))
    return masks


def evidence(cam, raw, role, frames, shapes=None):
    v, _P, _A, f, lens = cam
    # Uniform support directions plus long, observed contour tangents.
    phi = np.arange(32) * np.pi / 16
    axes = np.c_[np.cos(phi), np.sin(phi)]
    N = np.zeros((len(frames), 40, 2))
    h = np.zeros((len(frames), 40))
    wt = h.copy()
    valid = h.copy()
    samples = np.zeros((len(frames), 24, 2))
    active = np.zeros((len(frames), 24))
    for row, i in enumerate(frames):
        a = raw[i][1 if role == "red" else 2]
        if raw[i][0] or a is None or len(a[2]) < 3:
            continue
        uv = np.array(a[2], float)
        if v == "front":
            (o, R, K, D, radius), delta = lens
            xy = (
                r.rebase_rays(
                    r.source_pixels(uv, K, D, radius), R, o[2], delta, plane=15
                )
                * f
            )
        else:
            d = (uv - [320, 240]) / f
            xy = d
            for _ in range(8):
                xy = d / (1 + lens * (xy * xy).sum(1, keepdims=True))
            xy = xy * f
        u = np.roll(xy, -1, 0) - xy
        length = np.linalg.norm(u, axis=1)
        arc = np.r_[0, length.cumsum()]
        dist = arc[-1] * (np.arange(24) + 0.5) / 24
        z = np.searchsorted(arc, dist) - 1
        frac = ((dist - arc[z]) / length[z])[:, None]
        samples[row] = xy[z] + frac * u[z]
        native = uv[z] + frac * (uv[(z + 1) % len(xy)] - uv[z])
        active[row] = ((native > 5) & (native < [635, 475])).all(1)
        ix = np.argsort(-length)[:8]
        ix = ix[length[ix] > (7 if v == "front" else 42)]
        n = np.c_[u[ix, 1], -u[ix, 0]] / length[ix, None]
        n[((xy[ix] - xy.mean(0)) * n).sum(1) < 0] *= -1
        normal = np.vstack([axes, n])
        k = len(normal)
        pos = np.argmax(xy @ normal.T, 0)
        N[row, :k] = normal
        h[row, :k] = (xy[pos] * normal).sum(1)
        mid = xy[pos].copy()
        pts = uv[pos].copy()
        mid[32:] = xy[ix] + u[ix] / 2
        pts[32:] = (uv[ix] + uv[(ix + 1) % len(xy)]) / 2
        valid[row, :k] = ((pts > 4) & (pts < [635, 475])).all(1)
        wt[row, :32] = 1
        wt[row, 32:k] = np.clip(length[ix] / (6 if v == "front" else 40), 1, 6)
        if shapes is not None:
            # Positive residuals are only strong evidence on a clear background.
            for j, pt in enumerate(mid + normal * 5):
                if any(
                    cv2.pointPolygonTest(poly, tuple(pt), True) > -3
                    for poly in shapes[row]
                ):
                    valid[row, j] = 0.035
    return N, h, wt, valid, samples, active


def stack(a, n):
    return np.repeat(a, n, axis=0)


def polish(t, side, role, cams, arms, raw, old, blocked=None):
    j = list(arms).index(side) + 1
    x = old[:, :3] * 1000
    R = r.matrix(old[:, 3:7])
    o, G, q = arms[side]
    delay = r.timing(t)
    dt = delay["front"]
    views = [0, j]
    areas = np.array(
        [
            [
                a[1 if role == "red" else 2][0]
                if not a[0] and a[1 if role == "red" else 2]
                else 0
                for a in raw[v]
            ]
            for v in views
        ]
    )
    use = (
        (areas[0] > 100)
        & (areas[1] > 3000)
        & (np.linalg.norm(o + G @ [10, 0, -98] - x, axis=1) < 108)
    )
    if blocked is not None:
        use &= ~blocked
    ids = np.flatnonzero(use)
    out = old.copy()
    if not len(ids):
        return out
    # Use the same exposure translation as the native comparison viewer.
    top = cams[0]
    lo, k, bounds = baseline(t, side)
    shapes = [
        occluder(
            (r.shift(o, dt)[i], r.shift(G, dt)[i]),
            lo + k * np.clip(r.shift(q, dt)[i], *bounds),
            (top[1][i], top[2][i], top[3]),
            ((x[i] - top[1][i]) @ top[2][i])[2],
        )
        for i in ids
    ]
    seed = [R[ids], G[ids], r.rot(np.zeros((len(ids), 3)))]
    for yaw in [0.35, -0.35, 0.76]:
        seed.append(G[ids] @ r.rot(np.array([0.0, 0.0, yaw])))
    seed = seed * 2
    gain = np.tile(np.repeat([0.65, 1.7], len(seed) // 2), len(ids))
    count = len(seed)
    U = np.stack(seed, 1).reshape(-1, 3, 3)
    origin = stack(x[ids], count)
    p = origin.copy()
    times = []
    for v in views:
        c = cams[v]
        ev = evidence(c, raw[v], role, ids, shapes if v == 0 else None)
        dims = tuple(stack(a, count) for a in ev)
        times.append(
            (
                (stack(c[1][ids], count), stack(c[2][ids], count), c[3]),
                dims,
                stack((r.shift(x, delay[c[0]]) - x)[ids], count),
            )
        )
    best = np.full(len(p), np.inf)
    saved = p.copy()
    rot = U.copy()
    for _ in range(12):
        H = np.tile(np.diag([0.04] * 3 + [0.08] * 3), (len(p), 1, 1))
        grad = np.zeros((len(p), 6))
        loss = []
        for v, (c, ev, shift) in enumerate(times):
            d, J = linearize(p + shift, U, c, ev)

            scale = 1.85 if not v else 10.0
            w = ev[2] * np.where(d > 0, ev[3], 1.0)
            err, jac = boundary(p + shift, U, c, ev[4])
            d = np.column_stack([d, err])
            J = np.concatenate([J, jac], 1)
            w = np.column_stack([w, ev[5] * 3 * np.where(err > 0, 0.65, 1)])
            loss.append((w * np.log1p((d / scale) ** 2)).sum(1))
            if not v:
                w *= gain[:, None]
            w /= scale**2 + d * d
            H += J.transpose(0, 2, 1) @ (w[:, :, None] * J)
            grad += np.einsum("nki,nk->ni", J, w * d)
        loss[1] *= 1.6
        value = sum(loss) + 0.65 * np.maximum(*loss)
        value += ((p - origin) ** 2).sum(1) / 16
        grad[:, :3] += (p - origin) / 16
        H[:, :3, :3] += np.eye(3) / 16
        better = (value < best) & (p[:, 2] >= 15 * abs(U[:, 2]).sum(1) - 0.01)
        best[better] = value[better]
        saved[better] = p[better]
        rot[better] = U[better]
        step = np.linalg.solve(H, -grad[..., None])[..., 0]
        p += step[:, :3].clip(-4, 4)
        U = r.rot(0.04 * step[:, 3:].clip(-2, 2)) @ U
        p[:, 2] = np.maximum(p[:, 2], 15 * abs(U[:, 2]).sum(1))
    take = sequence(ids, best, saved, rot, origin, count)
    out[ids, :3] = saved[take] / 1000
    out[ids, 3:7] = r.quat(rot[take])
    # Veto large regressions using only unblocked observations.
    reject = np.zeros(len(ids), bool)
    for v, limit in zip(views, [2.0, 6.0], strict=True):
        c = cams[v]
        data = (
            raw[v]
            if blocked is None
            else [
                [True, None, None] if skip else a
                for skip, a in zip(blocked, raw[v], strict=True)
            ]
        )
        before, after = [
            native(
                track[:, :3] * 1000,
                r.matrix(track[:, 3:7]),
                c,
                data,
                role,
                30,
                delay[c[0]],
            )[ids]
            for track in (old, out)
        ]
        reject |= after > before + limit
    out[ids[reject]] = old[ids[reject]]
    # Interpolate corrections across short missing stretches only.
    for left, right in itertools.pairwise(ids):
        if not 1 < right - left <= 4:
            continue
        indexes = np.arange(left + 1, right)
        alpha = ((indexes - left) / (right - left))[:, None]
        corr = out[[left, right], :3] - old[[left, right], :3]
        out[indexes, :3] += (1 - alpha) * corr[0] + alpha * corr[1]
        ends = r.matrix(out[[left, right], 3:7])
        rv = cv2.Rodrigues(ends[0].T @ r.align(ends[:1], ends[1:])[0])[0].reshape(3)
        mats = ends[0] @ r.rot(alpha * rv)
        out[indexes, 3:7] = r.quat(mats)
        out[indexes, 2] = np.maximum(out[indexes, 2], 0.015 * abs(mats[:, 2]).sum(1))
    return out


# Distances to actual silhouette edges, with derivatives at the matching
# surface point. A line touching one corner alone doesn't establish yaw.
a, b = np.where(
    np.triu(np.isclose(np.linalg.norm(r.VERTICES[:, None] - r.VERTICES, axis=2), 30))
)


def boundary(p, U, c, points):
    P, A, f = c
    xyz = r.VERTICES @ U.transpose(0, 2, 1)
    ray = (xyz + (p - P)[:, None]) @ A
    z = ray[:, :, 2].clip(10)
    uv = ray[:, :, :2] * f / z[..., None]
    delta = uv[:, b] - uv[:, a]
    normal = np.stack([delta[:, :, 1], -delta[:, :, 0]], 2)
    normal /= np.maximum(1e-8, np.linalg.norm(normal, axis=2, keepdims=True))
    normal *= np.sign(
        ((uv[:, a] - uv.mean(1, keepdims=True)) * normal).sum(2, keepdims=True)
    )
    limit = (uv[:, a] * normal).sum(2)
    valid = (uv @ normal.transpose(0, 2, 1)).max(1) < limit + 1e-5
    gap = limit[:, None] - points @ normal.transpose(0, 2, 1)
    gap = np.where(valid[:, None], gap, 1e5)
    idx = gap.argmin(2)
    row = np.arange(len(p))[:, None]
    d = gap.min(2)
    u, v = a[idx], b[idx]
    seg = delta[row, idx]
    t = (((points - uv[row, u]) * seg).sum(2) / np.maximum((seg**2).sum(2), 1e-8)).clip(
        0, 1
    )
    mix = t * z[row, u] / ((1 - t) * z[row, v] + t * z[row, u])
    x = xyz[row, u] + mix[..., None] * (xyz[row, v] - xyz[row, u])
    grad = np.concatenate(
        [normal[row, idx] * f, -limit[row, idx, None]], 2
    ) @ A.transpose(0, 2, 1)
    grad /= ((1 - mix) * z[row, u] + mix * z[row, v])[..., None]
    return d, np.concatenate([grad, np.cross(x, grad) * 0.04], 2)


def sequence(ids, best, saved, rot, origin, count):
    # Penalize abrupt changes in the correction and symmetry-aware rotation.
    cost = best.reshape(len(ids), count).copy()
    prev = np.zeros_like(cost, int)
    dp = (saved - origin).reshape(len(ids), count, 3)
    R = rot.reshape(len(ids), count, 3, 3)
    for i, dt in enumerate(np.diff(ids), 1):
        turn = r.angle(R[i - 1, :, None].swapaxes(-1, -2) @ R[i, None])
        dist = np.linalg.norm(dp[i - 1, :, None] - dp[i, None], axis=2)
        loss = (
            cost[i - 1, :, None]
            + np.minimum(45, (dist / 1.6) ** 2 + (turn / 0.06) ** 2) / dt
        )
        prev[i] = loss.argmin(0)
        cost[i] += loss.min(0)
    take = [cost[-1].argmin()]
    for row in prev[:0:-1]:
        take.append(row[take[-1]])
    return np.arange(len(ids)) * count + take[::-1]
