"""Plan a side correction with the still-available inventory of a partial wall."""

import numpy as np

from motion import norm
from scoring import face_gap, pose_angles


def sequence(gaps):
    """Bound a bottom-up sequence. Only the first stroke is authorized here."""
    if not 2 <= len(gaps) <= 3 or gaps[0] <= 0.65 or min(gaps) < 0.38 or max(gaps) > 3.8:
        return
    # Moving any level moves all its riders. A level with a smaller
    # opening limits every earlier stroke. Preserve independent clearance
    # for a second pass if the upper levels need greater displacement.
    goals = np.asarray(gaps)

    def plan(level, prior):
        if level == len(goals):
            return []
        limit = float(min(goals[level:])) - 0.035
        need = goals[level] - 0.60
        if prior > limit + 0.001 or need > limit:
            return
        if level and prior >= need:
            sol = plan(level + 1, prior)
            if sol is not None:
                return [prior, *sol]
        lo = max(prior + 0.48, need)
        if limit < lo:
            return
        for step in np.linspace(limit, lo, 9):
            sol = plan(level + 1, step)
            if sol is not None:
                return [step, *sol]

    return plan(0, 0.0)


def options(v, g, state):
    e = v.e
    ids = state.ids
    if (
        v.remaining < 8 * 650
        or -1 not in ids
        or state.extra
        or max(v.params.dynamics.sigma) <= 1.0
        or not e.settled(ids, v.tol.settle)
        or any(set(r) - {"empty", "gap"} for r in state.issues)
    ):
        return
    # Associate the error with both sides of its seam. The geometry
    # reports each separation only once, on the right-hand cell.
    affected = [(g.side[k], k) for k, q in enumerate(state.issues) if "gap" in q]
    if not affected or any(u < 0 or ids[u] < 0 or ids[t] < 0 for u, t in affected):
        return
    scores = []
    for k, (col, z) in enumerate(g.cells):
        if ids[k] < 0 or col not in (0, len(v.params.wall) - 1) or z > 2:
            continue
        edge = 1.0 if col == 0 else -1.0
        cells = [a for a in g.upper[k] if ids[a] >= 0]
        if not all(a in cells or b in cells for a, b in affected):
            continue
        if len(cells) > 3:
            continue
        occupied = tuple(ids[a] for a in cells)
        positions = e.pos[list(occupied), :2]
        if np.max(pose_angles(e.rot[list(occupied)])[0]) > 1.6:
            continue
        if len(cells) > 1 and np.max(np.linalg.norm(np.diff(positions, axis=0), axis=1)) > 1.85:
            continue
        adjacent = None
        gaps = []
        for cell in cells:
            level = g.cells[cell][1]
            other = (col + int(edge), level)
            if other not in g.cells:
                continue
            peer = ids[g.cells.index(other)]
            if peer < 0:
                continue
            if cell == k:
                adjacent = peer
            gaps.append(face_gap(e.pos, e.rot, ids[cell], peer))
        if adjacent is None or not gaps or min(gaps) < 0.38 or max(gaps) > 4.8:
            continue
        # A translation cannot force one interface through a closed one.
        # Prefer the height that can close all measured gaps in one stroke.
        low = max(0.48, max(gaps) - 0.53)
        high = min(gaps) + 0.06
        stages = None
        if high < low:
            if v.remaining < 8 * 1080 or len(cells) != len(gaps):
                continue
            stages = sequence(gaps)
            if stages is None:
                continue
            final = positions.copy()
            final[:, 1] -= edge * np.asarray(stages)
            if (
                np.linalg.norm(final - g.sites[cells, :2], axis=1).max() > 2.7
                or np.linalg.norm(np.diff(final, axis=0), axis=1).max() > 1.80
            ):
                continue
            travel = float(stages[0])
        else:
            travel = float(np.clip(min(gaps) - 0.045, low, high))
        target = positions.copy()
        target[:, 1] -= travel * edge
        grid = np.linalg.norm(target - g.sites[cells, :2], axis=1)
        if max(grid) > 2.7:
            continue
        if z:
            support = ids[g.below[k]]
            if support < 0 or norm(target[0] - e.pos[support, :2]) > 1.7:
                continue
        errors = positions - g.sites[cells, :2]
        # Shift the end currently farthest from its own grid if both fit.
        score = max(grid) + 0.1 * len(cells) - 0.4 * np.mean(errors[:, 1] * edge)
        if stages is not None:
            score += 4.0
        scores.append((score, k, occupied, adjacent, edge, travel))
    return [r[1:] for r in sorted(scores)]


def correction(v, g, state, *, cell=None):
    return next((r for r in (options(v, g, state) or ()) if cell is None or r[0] == cell), None)
