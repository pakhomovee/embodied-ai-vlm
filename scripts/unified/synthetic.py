"""Known targets with imperfect observations. Recover lens, joint and timing perturbations."""

import numpy as np

from scripts.paired_arm.common import recorded

from .fit import m, r


def exercise():
    rng = np.random.default_rng(42)
    q = recorded("sort", 51, "right")
    model = r.cfg("sort", "unified")["arm"]["ta"]["right"]
    o, R, f = m.g.optics(r.unpack(model), "right")

    def camera(z):
        a = r.shift(q, z[-1]).copy()
        a[:, 1] += z[0]
        p, A = m.w.fk(a, "right", model)
        return (
            p + A @ (o + z[1:4]),
            A @ R @ m.rot(z[4:7]),
            f + z[7],
            model["wrist_k1"] + z[8],
        )

    p, A, _, _ = camera(np.zeros(10))
    pts = rng.uniform([-0.19, -0.12, 0.10], [0.19, 0.12, 0.25], (len(q), 12, 3))
    pts[:, :, :2] *= pts[:, :, 2:]
    xyz = p[:, None] + pts @ A.transpose(0, 2, 1) * 1000

    def project(z):
        p, A, f, k = camera(z)
        v = (xyz - p[:, None]) @ A
        return m.w.optics_projection(v[:, :, :2] / v[:, :, 2:], k) * f + [320, 240]

    actual = np.array([0.3, 0.7, -0.5, 0.9, 0.4, -0.3, 0.1, 10.0, 0.02, 0.45])
    obs = project(actual) + rng.normal(0, 0.65, (len(q), 12, 2))
    valid = rng.random(obs.shape[:2]) > 0.25
    valid[50:80] = False
    obs[1::5] = obs[::5][: len(obs[1::5])]
    valid[1::5] = False
    z = np.zeros(10)
    for _ in range(7):
        y = project(z)
        J = (
            np.array(
                [((project(z + h) - y)[valid]).ravel() for h in np.eye(10) * 0.0001]
            ).T
            * 10000
        )
        z += np.linalg.lstsq(J, (obs - y)[valid].ravel(), rcond=None)[0]
    return {
        "injected": actual.tolist(),
        "recovered": z.tolist(),
        "median_px": float(
            np.median(np.linalg.norm(project(z) - project(actual), axis=2))
        ),
    }
