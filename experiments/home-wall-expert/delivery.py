"""Closed-loop delivery based on the measured grasp and present wall geometry."""

from dataclasses import replace

import numpy as np

from allocation import held_site, obstruction
from angled import stationary_load
from coupled import translate
from decision import Decision, grip_run, move, trailing
from geometry import face_angle
from motion import bearing, norm, rel, release_offset, target, turn
from reacquire import raised_here
from revision import UPPER_REPAIR
from scoring import face_gap
from side_press import correct, overlap_risk, target_base
from soft_land import increment
from staging import riding
from tilted_patch import solution
from upper_shift import correction as recenter_rider


def tilted_stage(v, g, s, i, off, others):
    # For a high grip the straight fingertips may touch down well
    # before the cube. Evaluate a tilted patch against the actual jaws.
    e = v.e
    p = e.pos[i]
    room = min(norm(p[:2] - e.pos[j, :2]) for j in others)
    above = p[2] - 14.5 * abs(e.rot[i, 2]).sum()
    wall = min(norm(p[:2] - o[:2]) for o in g.sites)
    if (
        above < 4.0
        and room > 50.0
        and wall > 80.0
        and e.opposed_ticks >= 32
        and not v.recent_hits & ~(1 << i)
    ):
        history = v.history[-(v.params.dynamics.delay + 6) :]
        still = all(h[3] == i and norm(h[5][i] - p) < 0.8 for h in history)
        if norm(e.vel[i]) < 30.0 or (still and above < 3.9):
            return Decision(
                v.action(v.last, False), "putaside", i, reason="low corner over clear table"
            )
        return Decision(
            v.action(v.last, True), "angled_stage", i, reason="settle low corner before opening"
        )
    plan = solution(v, i)
    if plan is None:
        return
    distance = norm(plan.xyz[:2] - p[:2])
    lateral = abs(np.sin(plan.angle - bearing(e.hand)))
    high = max([84.0] + [e.pos[b, 2] + 42.0 for b in s.ids if b in others])
    point = plan.xyz.copy()
    pitch = plan.tip
    if distance > 14.0 or lateral > 0.27:
        point[2] = min(162.0, high)
        pitch = min(0.70, plan.tip)
    if p[2] < 54.0 and distance > 50.0 and room < 68.0:
        point = target(p, min(114.0, high))
        return Decision(
            move(v, point, bearing(e.hand), off, True, 0.34, fine=True),
            "angled_stage",
            i,
            reason="lift before changing inclination",
        )
    if distance < 9.0 and above > 4.0 and stationary_load(v, i):
        point[2] -= min(1.2, 0.22 * (above - 3.0))
    return Decision(
        move(v, point, plan.angle, off, True, 0.26, tip=pitch, fine=True),
        "angled_stage",
        i,
        reason="set down high grip at a tilt",
    )


def stage(v, g, s, i, why):
    e = v.e
    p = e.pos[i]
    riders = riding(e, i)
    others = [j for j in range(len(e.pos)) if j != i and j not in riders and e.pos[j, 2] > 0.0]
    offset = rel(v, i)
    if not riders and offset[2] < -15.5:
        tilted = tilted_stage(v, g, s, i, offset, others)
        if tilted:
            return tilted
    candidates = np.array(
        [
            [x, y]
            for x in (173.0, 211.0, 135.0, 252.0)
            for y in (130.0, -130.0, 178.0, -178.0, 95.0, -95.0)
        ]
    )
    stock = np.array(v.params.layout.stock[i][1:3])
    xy = np.vstack((stock, candidates))
    radius = np.linalg.norm(xy - v.params.dynamics.base[:2], axis=1)
    clearance = np.linalg.norm(xy[:, None] - e.pos[None, others, :2], axis=2).min(1)
    dist = np.linalg.norm(xy[:, None] - g.sites[None, :, :2], axis=2).min(1)
    legal = (radius > 145) & (radius < 254) & (clearance > 48.0) & (dist > 68.0)
    if not legal.any():
        return Decision(v.action(v.last, True), "stage", i, reason=why, stop="no free stage")
    a = np.argmin(np.where(legal, np.linalg.norm(xy - stock, axis=1) - 0.20 * clearance, np.inf))
    place = xy[a]
    near = norm(p[:2] - place)
    above = p[2] - 14.5 * abs(e.rot[i, 2]).sum()
    room = np.linalg.norm(e.pos[others, :2] - p[:2], axis=1).min()
    if (
        near < 12
        and room > 40
        and p[2] < 23
        and above < (1.7 if riders else 6.0)
        and e.opposed_ticks >= 16
    ):
        return Decision(v.action(v.last, False), "putaside", i, reason="stage above free table")
    height = max([68.0] + [e.pos[b, 2] + 38.0 for b in s.ids if b in others])
    arrived = near < 18.0 and room > 40.0
    dest = np.r_[place, (14.75 if riders else 16.5) if arrived else height]
    yaw = turn(bearing(e.hand) - turn(face_angle(e.rot[i])))
    return Decision(move(v, dest, yaw, rel(v, i), True, 0.32, fine=True), "stage", i, reason=why)


def low_crossing(v, s, i, center, duration):
    """Keep lifting a retained cube when its path crosses a lower neighbor.

    A loaded wrist can move laterally before clearing the source. A change
    in XY does not prove that the payload has reached a safe height.
    """
    if duration >= 54 or max(v.params.dynamics.sigma) <= 1:
        return False
    p = v.e.pos[i]
    u = center[:2] - p[:2]
    span = u @ u
    if span < 36.0**2 or p[2] > 157.0:
        return False
    for j in s.ids:
        if j < 0 or i == j:
            continue
        other = v.e.pos[j]
        if p[2] - other[2] >= 38.0:
            continue
        r = other[:2] - p[:2]
        if r @ u < -0.02 * span:
            continue
        line = r - np.clip((r @ u) / span, 0.0, 1.0) * u
        if line @ line < 39.0**2:
            return True
    return False


def approach_height(g, s, e, site):
    above = site.point[2] + 39.0
    for j in s.ids:
        if j < 0:
            continue
        z = e.pos[j, 2]
        if z > site.point[2] + 6 or z > 90 and z > site.point[2] - 9.0:
            above = max(above, z + 46.0)
    return min(184.0, above)


def release_angle(v, i, z):
    a = turn(bearing(v.e.hand) - turn(face_angle(v.e.rot[i]))) if z < 4 else turn(release_offset(v, i))
    if z == 4 and max(v.params.dynamics.sigma) > 1:
        a += np.copysign(np.pi / 2, np.sin(bearing(v.e.hand)))
    return a


def landing_point(v, i, site, z):
    """Aim behind the lower edge of a tilted cube as it rolls upright."""
    r = v.e.rot[i]
    axis = int(abs(r[2]).argmax())
    skew = -14.5 * np.sign(r[2, axis]) * r[:2, axis]
    excess = 14.5 * (abs(r[2]).sum() - 1.0)
    p = site.anchor.copy()
    if z >= 3:
        w = v.params.dynamics.wood
        scale = min(1.08, 0.98 + 0.58 * (w - 1.0)) if z >= 4 else 0.61
        if z == 3 and max(v.params.dynamics.sigma) < 1.0:
            # At a steep angle the exposed bottom edge can act as a
            # rolling pivot. The horizontal travel for a rigid square is
            # a*(sin(theta)+1-cos(theta)). Blend in this bound gradually
            # and allow for partial slip at the wood interface.
            sine = min(1.0, abs(skew[0]) / 14.5)
            cosine = np.sqrt(max(0.0, 1.0 - sine * sine))
            rolling = 1.0 + sine / (1.0 + cosine)
            blend = np.clip((sine - 0.36) / 0.09, 0.0, 1.0)
            scale += blend * (0.87 * rolling - scale)
        if z == 4 and max(v.params.dynamics.sigma) > 1.0:
            # At a transverse grip the opening fingers can let the bottom
            # edge slide rather than pivot in place. Limit the compensation
            # for that roll, especially when gripping below the center.
            depth = rel(v, i)[2]
            pivot = np.clip((-depth + 2.0) / 10.0, 0.0, 1.0)
            steep = np.clip((abs(skew[0]) - 5.6) / 1.4, 0.0, 1.0)
            roll = 0.67 + 0.13 * pivot + 0.12 * (w - 1.0)
            blend = np.clip((abs(skew[0]) - 2.5) / 1.5, 0.0, 1.0)
            scale += blend * ((1 - steep) * roll + steep * 1.11 - scale)
        p[:2] -= skew * [scale, 0.73]
    elif max(v.params.dynamics.sigma) > 1:
        p[:2] -= np.clip(skew, [-1.8, -2], [1.8, 2]) * [0.54, 0.75]
    if z == 0 and site.neighbor >= 0 and site.opposite < 0 and max(v.params.dynamics.sigma) > 1:
        # Preserve the pre-contact line while closing the seam. A target
        # tied to the current peer position chases it across the table.
        j, sg = site.neighbor, site.sign
        here = v.e.pos[j, 1]
        offset = max(
            (
                sg * (h[5][j, 1] - here)
                for h in v.history[-72:]
                if h[3] == i and abs(h[5][j, 1] - here) < 3.0 and h[5][j, 2] < 17.0
            ),
            default=0.0,
        )
        # Project the tilted load along the wall. A sloping side can
        # make contact more than 2 mm before the centers reach 29 mm.
        protrusion = max(0.0, 14.5 * (abs(r[1]).sum() - 1.0))
        aim = 28.96 + min(2.85, 0.78 * protrusion)
        p[1] = here + sg * (aim + max(0.0, offset))
    return p, excess


def final_approach(v, site, i, off, level, height, age):
    """Set a tilted upper load down before its fingers can hit the support."""
    d = v.params.dynamics
    e = v.e
    if (
        level < 3
        or site.neighbor >= 0
        or max(d.sigma) <= 1.0
        or off[2] >= -7.0
        or max(abs(e.rot[i, 2])) > np.cos(np.deg2rad(9.0))
        or age >= 84
        or v.remaining < 8 * 150
        or e.grip != i
        or e.opposed_ticks < 24
        or e.support(i, site.support)
        or not 0.11 < height < 1.2
        or max(abs(e.rot[i, 2])) < np.cos(np.deg2rad(22.0))
        or any(abs(h[5][i, 2] - e.pos[i, 2]) > 0.70 for h in v.history[-7:])
    ):
        return
    if v.recent_hits & ~(1 << i) or max(v.pad_peak[i]) * 240 > 18.0:
        return
    history = v.history[-(d.delay + 5) :]
    if any(h[3] != i or h[6] & ~(1 << i) for h in history):
        return
    # Do not accumulate more motion while the preceding commands are
    # in flight. Only measure the height once the support is steady.
    if (
        any(norm(e.pos[site.support] - h[5][site.support]) > 0.25 for h in history)
        or np.max(np.ptp([h[0] for h in history], axis=0)) > 0.09
        or any(norm(e.pos[i] - h[5][i]) > 0.31 for h in history)
    ):
        return Decision(
            v.action(v.last, True), "soft_land", i, site.k, "wait for loaded command window"
        )
    change = increment(v, i, -min(0.50, height + 0.08))
    if change is None:
        return
    return Decision(
        v.action(v.last + change, True), "soft_land", i, site.k, "lower tilted edge to support"
    )


def unload_side(v, site, i, level, height, gap, window):
    """Cut lateral loading of an upper neighbor before its support slips."""
    j = site.neighbor
    if level not in (1, 2) or j < 0 or site.opposite >= 0 or len(window) < 9:
        return
    if not -0.5 < height < 3.35 or gap > 0.12 or v.e.opposed_ticks < 24 or v.recent_hits & ~(1 << i):
        return
    pair = tuple(sorted((i, j)))
    force = v.side_loads.get(pair, 0.0)
    if force < 0.014:
        return
    e = v.e
    lateral = max(site.sign * (h[5][j, 1] - e.pos[j, 1]) for h in window[-18:])
    if lateral < 0.48:
        return
    b = e.pos[i]
    rot = e.rot[i]
    axis = abs(rot[2]).argmax()
    skew = -14.5 * np.sign(rot[2, axis]) * rot[:2, axis]
    predicted = b[:2] + skew * 0.64
    grid = norm(predicted - site.point[:2])
    layer = norm(predicted - e.pos[site.support, :2])
    if (
        grid > 2.78
        or layer > 1.92
        or norm(b[:2] - site.point[:2]) > 3.0
        or norm(e.vel[i]) > 75.0
        or abs(skew[1]) > 1.8
        or abs(skew[0]) > 1.4
    ):
        return
    # Recheck physical support of both adjoining columns before
    # unloading. A successful landing still needs the independent check.
    if not e.on[site.support] or not e.on[j]:
        return
    report = dict(
        operation="relieve lateral load",
        control=v.i,
        body=i,
        peer=j,
        peer_motion_mm=lateral,
        force_N=force,
        level=level + 1,
        clearance_mm=height,
        predicted_layer_mm=layer,
    )
    return Decision(
        v.action(v.last, False),
        "release",
        i,
        site.k,
        "stop shifting supported neighbor",
        report=(report,),
    )


def settle_corner(v, site, i, age, height, gap, supported, offset):
    """Gently lower an inclined base before opening next to a neighbor."""
    e = v.e
    r = e.rot[i]
    up = abs(r[2]).argmax()
    lean = -14.5 * np.sign(r[2, up]) * r[1, up]
    if abs(lean) < 0.68 or height > 3.5 or height < -0.48 or norm(offset) > 2.25:
        return
    from level_base import pad_floor

    if pad_floor(v) < 1.25 or abs(gap) > 1.05 or abs(e.vel[i, 1]) > 45.0:
        return
    d = v.params.dynamics
    length = d.delay + 5
    h = v.history[-length:]
    moved = max(norm(t[5][site.neighbor] - e.pos[site.neighbor]) for t in h)
    if moved > 0.46:
        return
    if max(np.ptp([t[0] for t in h], axis=0)) > 0.35 or norm(e.vel[i]) > 15.0:
        return Decision(v.action(v.last, True), "place", i, site.k, "let corner approach settle")
    if supported and age >= 48:
        return
    under = 14.5 - e.pos[i, 2]
    if supported and under > -0.6:
        return
    # Allow the gripped cube to rotate about the jaw line on the
    # tabletop. Stop feeding if the finger itself could contact wood.
    mu = 0.225 * (d.table + d.wood)
    step = min(0.24 if height > 0.4 else 0.10, 0.21 * (0.45 / mu) * (5.0 / length) ** 0.5)
    step = min(step, max(0.025, pad_floor(v) - 1.22))
    change = increment(v, i, -step)
    if change is None:
        return
    return Decision(
        v.action(v.last + change, True),
        "place",
        i,
        site.k,
        "settle inclined base on table",
        report=(
            dict(
                operation="lower corner",
                control=v.i,
                body=i,
                mm=step,
                height=height,
                lean=lean,
                supported=bool(supported),
            ),
        ),
    )


def deliver(v, g, i):
    e = v.e
    p = e.pos[i]
    off = rel(v, i)
    dur = grip_run(v, i)
    s = g.inspect(e, quiet=False, exclude=i)
    site = held_site(v, g, s, i)
    if site is None and e.loaded_on is not None and any(y == ("support",) for y in s.issues):
        # A substep can show actual upward load but momentarily lose
        # contact at the scorer's 10-micron separation bound. Hold the
        # grasp over the cell and recheck before continuing to lower.
        loaded = g.inspect(replace(e, on=e.loaded_on), quiet=False, exclude=i)
        viable = held_site(v, g, loaded, i)
        if viable and norm(viable.point[:2] - p[:2]) < 16.0:
            return Decision(v.action(v.last, True), "place", i, viable.k, "verify intermittent support")
    side = target_base(v, g, s, i, dur)
    if side is not None:
        site = side[0]
    k = site.k if site else -1

    def result(act, phase, reason):
        return Decision(act, phase, i, k, reason)

    if e.opposed_ticks < 24 or dur < 4:
        return result(v.action(v.last, True), "secure", "wait for retained grasp")
    if riding(e, i):
        return stage(v, g, s, i, "set down supported pair")
    if UPPER_REPAIR and (site is None or side is not None):
        upper = recenter_rider(v, g, s, i, dur, release_angle(v, i, 0))
        if upper is not None:
            return upper
    adjustment = translate(v, g, s, i)
    if adjustment is not None:
        return adjustment
    if not site:
        return stage(v, g, s, i, "no available supported cell")
    z = g.cells[k][1]
    goal = site.point
    horizontal = norm(p[:2] - goal[:2])
    dz = p[2] - goal[2]
    high = approach_height(g, s, e, site)
    # A pickup above an already built layer may start close to its own
    # target. The hand must actually lift it before replacing it.
    samples = v.history[-dur:] if dur else ()
    cleared = any(h[5][i, 2] > goal[2] + 11.0 for h in samples)
    # A descending wrist can bow outward under a high crossing. Once
    # a retained load has passed above the cell, do not request the full
    # overflight again for a momentary excursion at the entry distance.
    overhead = horizontal < 28.0 and any(
        h[5][i, 2] > goal[2] + 10.0 and norm(h[5][i, :2] - goal[:2]) < 13.8 for h in samples[-28:]
    )
    approaching = (
        (horizontal < 14 or overhead)
        and (cleared or dur > 55 or raised_here(v, i, goal))
        and dz < high - goal[2] + 14
    )
    yaw = release_angle(v, i, z)
    if side and overlap_risk(v, i, side, yaw):
        return stage(v, g, s, i, "avoid jaw contact with loaded neighbor")
    if not approaching:
        near_origin = max((norm(p[:2] - h[5][i, :2]) for h in samples), default=0.0) < 16
        crossing = not near_origin and low_crossing(v, s, i, goal, dur)
        if (near_origin and p[2] < max(62.0, goal[2] + 26) and dur < 52) or crossing:
            # Rise along the current vertical until clear, limiting radius
            # so the wrist can still reach the required altitude.
            a = p[:2] - v.params.dynamics.base[:2]
            r = max(1.0, norm(a))
            dest = target(p, max(68.0, high - 4.0))
            if crossing:
                crest = max(e.pos[b, 2] for b in s.ids if b >= 0)
                dest[2] = min(181.0, max(dest[2], crest + 54.0))
            dest[:2] = v.params.dynamics.base[:2] + a * np.clip(r, 146.0, 249.0) / r
            return result(
                move(v, dest, bearing(e.hand), off, True, 0.44, fine=True),
                "lift",
                "lift clear of source",
            )
        if abs(off[1]) > (12.0 if z >= 3 else 14.0) or not 11.8 < -off[0] < 17.8 or abs(off[2]) > 10.8:
            return stage(v, g, s, i, "grip near edge")
        if obstruction(e, s.ids, i, goal, off[1]) is not None:
            return stage(v, g, s, i, "opening path obstructed")
        above = target(goal, high)
        if site.neighbor >= 0 and site.opposite < 0:
            above[1] += (5.0 + (side[-1] if side else 0.0)) * site.sign
        return result(move(v, above, yaw, off, True, 0.53, fine=True), "carry", "align above cell")
    if side:
        cmd = correct(v, g, i, side, yaw)
        if cmd is not None:
            return cmd
    point, extra = landing_point(v, i, site, z)
    height = dz - extra
    j = site.neighbor
    if height > 9.0:
        aim = point.copy()
        aim[2] += max(5.0, extra + 2.4)
        if j >= 0 and site.opposite < 0:
            aim[1] += 4.0 * site.sign
        return result(move(v, aim, yaw, off, True, 0.19, fine=True), "lower", "lower beside wall")
    delta = p[:2] - point[:2]
    n = trailing(
        samples, lambda r: r[5][i, 2] - goal[2] < extra + 9 and norm(r[5][i, :2] - goal[:2]) < 15.0
    )
    settled = trailing(samples, lambda r: norm(p - r[5][i]) < 0.36, limit=12)
    landed = e.support(i, site.support)
    gap = face_gap(e.pos, e.rot, i, j) if j >= 0 else 0.0
    if (
        z == 0
        and j >= 0
        and site.opposite < 0
        and max(v.params.dynamics.sigma) > 1.0
        and 6 <= n < 65
        and not v.recent_hits & ~(1 << i)
        and not v.recent_table
        and max(v.pad_peak[i]) * 240 < 17.0
    ):
        level = settle_corner(v, site, i, n, height, gap, landed, delta)
        if level is not None:
            return level
    if n >= 8 and j >= 0 and z >= 1:
        relieve = unload_side(v, site, i, z, height, gap, samples)
        if relieve is not None:
            return relieve
    if j >= 0 and gap > 0.38 and height < 3 and n > 8:
        point[1] -= site.sign * min(1.25, 0.045 * (n - 8))
    centered = abs(delta[0]) < 0.62 and abs(delta[1]) < (0.42 if j >= 0 else 0.55)
    placed = abs(height) < 2.65 and centered and settled >= 4 and norm(e.vel[i]) < 11
    supported = landed and n >= 8 and norm(delta) < 2.15 and abs(height) < 3.0
    stable = n > 49 and norm(delta) < 3 and abs(height) < 3.8 and settled > 3
    if (
        (placed or supported or stable)
        and (j < 0 or gap < 0.47 or n >= 48)
        and horizontal < 10.75
        and height < 4.75
    ):
        contact = final_approach(v, site, i, off, z, height, n)
        if contact is not None:
            return contact
        return result(v.action(v.last, False), "release", "open over checked support")
    if n >= 95:
        return stage(v, g, s, i, "landing did not settle")
    point[2] += extra + (0.46 if n > 33 else 1.4)
    return result(move(v, point, yaw, off, True, 0.12, fine=True), "place", "align measured load")
