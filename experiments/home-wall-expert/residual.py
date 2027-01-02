"""Causal tracking disturbance observer for the unloaded arm.

The five FIR kernels approximate the response of the native PILOT drive to
past targets at each additional transfer latency. No seeded noise, future
joint readings, meter internals or network are used in control. We correct only
the predictable portion of the residual, including during an empty pinch.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

from params import ARM_HI, ARM_LO


# PILOT load compliance and nominal unloaded offsets, in follower degrees.
def sag(gravity):
    _, b, c, d, _ = gravity
    return np.array(
        [0.056, 3.388 * b - 0.291 * c + 0.005, 3.19 * c - 0.463 * d + 0.124, 4.977 * d + 0.082, 0.054]
    )


@lru_cache(None)
def kernels():
    with np.load(Path(__file__).with_name("plant_fir.npz")) as data:
        return {i: data[str(i)] for i in range(2, 7)}


def disturbance(v, scale=1.0):
    d = v.params.dynamics
    if not d.rho or len(v.history) < d.delay + 12 or v.e.grip >= 0 or scale == 0:
        return np.zeros(5)
    k = kernels()[d.servo_ticks]
    sent = np.array([v.history[-(1 + d.delay + j)][0] for j in range(12)])
    expected = (sent + d.bias).clip(ARM_LO, ARM_HI)
    response = (k * expected[None, :, :]).sum(1)
    e = v.q + sag(v.gravity) - response[0]
    rate = v.dq / 30 - response[1]
    # AR drift is partially predictable through position and velocity.
    # Reduce confidence around contacts, joint stops and long queues.
    velweight = np.array([2.18, 2.25, 2.36, 2.38, 1.89])
    pred = 0.79 * e + velweight * rate
    bound = np.asarray(d.sigma) * 1.6
    if v.e.touched or v.e.hand_table:
        pred = 0.5 * e
    return pred.clip(-bound, bound) * (scale * d.rho ** (1 + d.delay))


@lru_cache(None)
def drift_weights(latency, rho, n):
    """Linear least-squares forecast for temporally correlated command errors."""
    h = kernels()[latency]
    ind = np.arange(h.shape[1])
    corr = rho ** abs(ind[:, None] - ind[None, :])
    shifted = rho ** abs(n - ind[:, None] + ind[None, :])
    weights = []
    for j in range(5):
        u = h[:, :, j]
        c = u @ corr @ u.T + np.diag([0.009, 0.005])
        weights.append(u[0] @ shifted @ u.T @ np.linalg.inv(c))
    return np.asarray(weights).T


def anticipate(v, issue, steps):
    """Predict follower angles from causal observations and a proposed next issue.

    Innovation samples and the private queue are not needed. Marginalized
    AR noise updates decay to zero when the forecast is far into the future.
    """
    d = v.params.dynamics
    if len(v.history) < d.delay + 12:
        return v.q.copy()
    k = kernels()[d.servo_ticks]
    sent = np.array([h[0] for h in v.history[-(12 + d.delay) :]] + [issue] * steps)
    sent = (sent + d.bias).clip(ARM_LO, ARM_HI)
    early = np.sum(k * sent[11::-1][None, :, :], axis=1)
    expect = np.sum(k[0] * sent[steps : steps + 12][::-1], axis=0)
    load = sag(v.gravity)
    correction = np.array([v.q + load - early[0], v.dq / 30 - early[1]])
    w = drift_weights(d.servo_ticks, d.rho, steps)
    return expect - load + np.sum(w * correction, axis=0)


@lru_cache(None)
def innovation_scale(latency, rho, horizon):
    """Follower-angle spread from hypothetical future innovations only.

    Even exact knowledge of past drift does not determine future arrivals.
    Marginalize the unknown samples of the stationary AR process through
    the calibrated free-space response. This is an estimate near contact.
    """
    kernel = kernels()[latency][0]
    n = min(horizon, len(kernel))
    steps = horizon - np.arange(n)
    corr = rho ** np.abs(steps[:, None] - steps[None, :]) - rho ** (steps[:, None] + steps[None, :])
    return np.sqrt(np.maximum(0.0, np.einsum("ki,kl,li->i", kernel[:n], corr, kernel[:n])))


def pad_uncertainty(d, q, tip, axis):
    """Linearized standard deviations in mm along/across the push and in Z."""
    from geometry import fk

    sigma = np.asarray(d.sigma) * innovation_scale(d.servo_ticks, d.rho, d.delay + 4)

    def point(angle):
        m = fk(d.base, angle)
        return m[:3, 3] + m[:3, :3] @ tip

    jac = np.array([(point(q + step) - point(q - step)) / 0.1 for step in np.eye(5) * 0.05])
    x, y = axis
    basis = np.array([[x, y, 0.0], [-y, x, 0.0], [0.0, 0.0, 1.0]])
    return np.linalg.norm((jac @ basis.T) * sigma[:, None], axis=0)
