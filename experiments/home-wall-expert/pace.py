"""Budget time for unfinished cells while keeping the terminal test intact."""

import numpy as np

from scoring import DWELL


def pressured(v, checked):
    # Reserve the complete three-second score interval plus time to
    # withdraw. This is a scheduling estimate and never a stop criterion.
    remaining = max(1, v.params.n - checked)
    available = v.remaining - DWELL - 8 * (22 + v.params.dynamics.delay)
    sigma = max(v.params.dynamics.sigma)
    nominal = 460 if sigma < 7.0 else 550
    return sigma > 1.0 and available < 8 * nominal * remaining


def steady_hold(v, body):
    """Look past the transport delay before accepting an approach as settled."""
    d = v.params.dynamics
    window = max(5, d.delay + 2)
    e = v.e
    if (
        len(v.history) < window
        or e.grip != body
        or e.opposed_ticks < 24
        or v.recent_hits & ~(1 << body)
        or np.max(abs(v.dq)) > 5.0
        or np.linalg.norm(e.vel[body]) > 15.0
    ):
        return False
    # Slow motion alone may mean a stalled or loaded finger. Check for a
    # persistent grasp and a short finite window of low position change.
    for issued, _, closed, grip, _, pos, hits, _ in v.history[-window:]:
        if grip != body or not closed or hits & ~(1 << body):
            return False
        if max(abs(issued - v.last)) > 0.48 or np.linalg.norm(pos[body] - e.pos[body]) > 1.1:
            return False
    return True
