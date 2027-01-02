"""Stateless expert for wall copying.

Only the State passed to decide is used. No continuation object, stored
phase, timer, controller integrator or expert-side history is required.
"""

from dataclasses import dataclass, replace

import numpy as np

from approach import acquire, closing
from clearance import avoid, compact_departure
from decision import Decision, move, opened, protect, stopped
from delivery import deliver
from geometry import fk
from motion import bearing, norm, target
from pad import displaced
from reacquire import after_open, in_place_grasp
from revision import EXPERIMENTAL
from revision import VERSION as VERSION
from scoring import WallGeometry
from seat_top import reseat


def withdrawal(v, g):
    """Infer the actual opening and its support from the command/contact window."""
    n = opened(v)
    if not n or n >= len(v.history) or n > 43:
        return
    previous = v.history[-n - 1]
    old = next(
        (h for h in reversed(v.history[max(0, len(v.history) - n - 6) : -n]) if h[2] and h[3] >= 0),
        None,
    )
    if old is None:
        if n < 8 and (v.jaw < 29.0 or v.e.hand[2, 3] < 44):
            hand = fk(v.params.dynamics.base, previous[1])
            goal = target(hand[:3, 3], max(65.0, hand[2, 3] + 42))
            return Decision(
                move(v, goal, bearing(hand), (0.0, 0.0, 0.0), False, 0.60),
                "recover",
                reason="rise after empty closure",
            )
        return
    i = old[3]
    p = old[5][i]
    k = int(np.linalg.norm(g.sites - p, axis=1).argmin())
    on_site = norm(g.sites[k] - p) < 17.0
    e = v.e
    hand = fk(v.params.dynamics.base, old[1])
    yaw = bearing(hand)
    # On a transverse top release, an opening delay and residual
    # motion can leave the fixed pad at the level of the next support.
    # Once contact is lost, start gaining height before the delayed arm
    # command arrives. Never move a still-opposed lateral grasp away.
    if (
        EXPERIMENTAL
        and on_site
        and g.sites[k, 2] > 120
        and abs(np.sin(yaw)) > 0.80
        and max(v.params.dynamics.sigma) > 1.0
        and v.params.dynamics.delay >= 2
        and n >= 3
        and n <= 12
        and e.grip == -1
        and v.jaw >= 18.0
        and (
            e.pos[i, 2] > g.sites[k, 2] + 0.65
            or any(
                h[3] == -1 and h[1][5] >= 18.0 and h[5][i, 2] > g.sites[k, 2] + 0.65
                for h in v.history[-n:]
            )
        )
    ):
        delta = v.last.copy() - old[0]
        if delta[1] > -22.0:
            q = v.last.copy()
            away = np.sign(np.sin(yaw)) * 2.6
            q[0] = old[0][0] + away
            q[4] = old[0][4] + away
            q[1] -= 3.35
            q[2] -= 1.20
            return Decision(
                v.action(q, False), "withdraw", i, k, "clear fourth layer after a tilted release"
            )
    if v.jaw <= 28 or e.grip == i or n < 4:
        if n > 28 and e.grip == i:
            return Decision(v.action(v.last, True), "secure", i, k, "release still opposed")
        return Decision(
            v.action(v.last, False),
            "release" if on_site else "putaside",
            i,
            k,
            "unload with stationary arm",
        )
    if not on_site:
        if n < 10:
            return Decision(
                move(
                    v,
                    target(hand[:3, 3], max(65.0, hand[2, 3] + 42)),
                    yaw,
                    (0.0, 0.0, 0.0),
                    False,
                    0.60,
                ),
                "recover",
                i,
                k,
                "lift after set-down",
            )
        return
    proposal = after_open(v, g, i, k, n)
    if proposal is not None:
        return proposal
    noisy = max(v.params.dynamics.sigma) > 1
    goal = g.sites[k]
    origin = old[4]
    high = target(origin, max(origin[2] + 84.0, goal[2] + 89.0) if noisy else origin[2] + 54.0)
    high[0] -= 23.0 if noisy and goal[2] < 59 else 14.0 if noisy else 9.0
    relief = target(origin, origin[2] + 3.5)
    relief[0] -= 8.0
    if abs(np.sin(yaw)) > 0.7:
        relief[0] += 8.0
        relief[1] -= 7.5 * np.sin(yaw)
        high[1] -= 8.0 * np.sin(yaw)
        high[0] += 7.0
    elapsed = trailing_clear(v, i, n)
    if elapsed < 1 and n < 34:
        if n < 14 and goal[2] >= 70 and norm(e.hand[:2, 3] - relief[:2]) > 2:
            cmd = move(v, relief, yaw, (0.0, 0.0, 0.0), False, 0.32)
        else:
            cmd = move(v, high, yaw, (0.0, 0.0, 0.0), False, 0.98 if noisy else 0.43, fine=True)
        return Decision(cmd, "withdraw", i, k, "withdraw after unloading")
    # Leave one full control with a verified quiet result before a new
    # pickup. A high level can keep moving after the wrist has cleared.
    if n < 43 and (elapsed < 5 or not e.settled([i], v.tol.settle + 8)):
        cmd = v.last.copy()
        if noisy and elapsed < 6:
            cmd[1] -= 2.3
        status = g.inspect(e)
        check = (i, k, status) if e.settled([i], v.tol.settle) else None
        return Decision(
            v.action(cmd, False), "inspect", i, k, "recheck every occupied cell", check=check
        )


def trailing_clear(v, i, n):
    # The wrist must have moved away after a genuine release. Use the
    # actual measurements since opening, never a saved completion flag.
    h = v.history[-n:]
    for j in range(9, n):
        if not h[j][6] & (1 << i) and norm(h[j][4] - h[j][5][i]) > 50.0:
            return n - j
    return 0


def decide(v):
    e = v.e
    if np.max(v.pad_peak) * 240 > 250 or not np.isfinite(e.pos).all() or not np.isfinite(v.q).all():
        return stopped(v, "excessive load or nonfinite state")
    g = WallGeometry(v.params, v.tol)
    if e.grip == -1 and max(v.params.dynamics.sigma) < 1.0:
        correction = displaced(v, g, g.inspect(e, quiet=False))
        if correction is not None:
            return correction
    if v.close:
        local = in_place_grasp(v, g)
        if local is not None:
            return local
        if e.grip == -2:
            return Decision(v.action(v.last, False), "unwedge", reason="ambiguous jaw contacts")
        if e.grip >= 0:
            return deliver(v, g, e.grip)
        return closing(v, g)
    departure = withdrawal(v, g)
    if departure is not None:
        return departure
    valid = g.inspect(e)
    if valid.complete:
        return Decision(protect(v), "finish", reason="withdraw for stability")
    if "support" in {reason for issue in valid.issues for reason in issue}:
        seat = reseat(v, g, g.inspect(e, quiet=False))
        if seat is not None:
            return seat
    for color in set(v.params.target):
        if sum(
            c == color and e.pos[j, 2] >= -45.0 for j, c in enumerate(v.params.colors)
        ) < v.params.target.count(color):
            return stopped(v, "lost required color")
    if any("moving" in q for q in valid.issues) and not any(
        e.touched & (1 << b) for b in valid.ids if b >= 0
    ):
        return Decision(protect(v), "wait", reason="reinspect moving work")
    return acquire(v, g, g.inspect(e, quiet=False))


@dataclass(frozen=True, slots=True)
class Expert:
    """A reusable pure mapping. Keeping or replacing this object has no effect."""

    def decide(self, v):
        result = decide(v)
        if not result.stop and not result.action.close and v.close:
            climb = compact_departure(v)
            if climb is not None:
                action, detail = climb
                return Decision(
                    action,
                    "withdraw",
                    reason="rise before opening toward reference",
                    check=result.check,
                    report=(detail,),
                )
        if not result.stop and result.phase in (
            "launch",
            "transit",
            "approach",
            "descend",
            "close",
            "recover",
        ):
            action, warning = avoid(v, result.action)
            if warning is not None:
                return replace(result, action=action, report=(warning,))
        return result

    def act(self, v):
        return self.decide(v).action
