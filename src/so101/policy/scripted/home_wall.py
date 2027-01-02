"""Home Wall: read a wall of adjacent piles, copy it row by row, and repair it on the way.

After every move the phone view is measured again. Three things can then follow:

- a standing cube off its place by more than ``OFF_M`` or ``TURN`` is gripped again and shifted into place, with the
  cube on top of it if there is one. Cubes that cannot be reached this way are first taken off,
- a cube that fell off is an ordinary loose cube, however close to the wall, and is fetched again,
- otherwise the next cube is added.

Cubes up to the third level are held front and back by a vertical tool, so neighbours do not matter. With the jaw
wide open the moving finger is above the cube, and the hand leaves towards the robot. The vertical tool does not
reach the fourth level: cubes for it are held at their sides by a tilted tool, as in Home Copy.
"""
from functools import lru_cache

import numpy as np

from .home_copy import (ABOVE_M, CARRY_M, DROP_M, FOLD, GRASP_DZ, HELD, HOVER_M, OPEN, READ_OPEN, READ_TALL, REACH_LEAST,
                        REACH_MOST, REACH_TILTS, SLOW_M, SQUARE, STEP_M, TILT_FROM, TILTS, Failed, HomeCopyPolicy)
from .home_vision import CUBE, REFERENCE, SPOT, Seen
from .home_wall_vision import WallPhone, WallWrist, label_image
from .kinematics import GRASP_OFFSET, ROTATION_WEIGHT_M, ArmKinematics, down_rotation, wrap

PITCH = .0305            # between piles: 1.5 mm of air, as no placement is exact
OFF_M, TURN = .0035, np.deg2rad(6)   # a standing cube farther off than this is put right
TWIST = np.deg2rad(15)   # most the wrist turns a cube to square it up on the fourth level
TALL_PITCH = .0325       # between two piles of four: a finger has to get in between on top
PRESS_M = .0028          # pushed this much too far, as the arm gives way
ASIDE_M = (.0105, .012)  # the second of two neighbours on the fourth level is set down this far outwards, then pushed in
MOST_SHIFT_M = .005      # the copy as a whole may stand this far from its marked place
NEAR_CUBE_M = .018
MOST_WAIT = 300          # control steps the hand waits for its joints in one move
WIDEST_M = .0035         # a wider gap between standing neighbours is closed
ROOM_M = .0009           # least air to a neighbour when setting down
WIDE = 85.0              # jaw opening that lifts the moving finger over a cube and the one on top
READ_PANS = (-22.0, -26.0, -18.0)
FRONT = np.pi            # jaw yaw with the fixed finger on the robot's side of the wall
STANDOFF_M = .055        # how far in front of the wall the hand comes down and leaves
TOUCH_M = .0015          # air left between the fixed finger and the cube it slides up to
ROW_LIMIT_M = .0885      # highest grasp of the vertical tool
NEAR_M = .007            # bring the fixed finger this much closer than centred for a pick off the table
# The hand as slabs around the grasp centre, tool frame (x towards the fixed finger, z down), in millimetres, from
# the SO-101 collision meshes. The moving finger is given at 16 % open and turns about PIVOT.
FIXED = [((26, 34), (-6, 6), (-1, 10)), ((28, 39), (-7, 8), (-11, -1)), ((30, 42), (-8, 9), (-21, -11)),
         ((30, 46), (-8, 9), (-31, -21)), ((31, 50), (-12, 13), (-43, -31)), ((31, 53), (-14, 15), (-57, -43)),
         ((-12, 33), (-19, 21), (-83, -58)), ((5, 53), (-24, 36), (-70, -56)), ((-5, 53), (-24, 58), (-80, -70)),
         ((-12, 53), (-24, 80), (-91, -80)), ((-8, 46), (-12, 90), (-110, -91))]
MOVING = [((-11, -2), (-6, 6), (0, 12)), ((-15, -2), (-7, 7), (-10, 2)), ((-15, 0), (-10, 11), (-45, -9)),
          ((-14, 8), (-24, 24), (-81, -43))]
PIVOT, DEG_PER_PERCENT = np.array([1.3, -74.0]), 1.112   # x and z, millimetres (fit to the meshes within 1.5 mm)


def grid(box, step=6):
    axes = [np.linspace(lo, hi, max(2, int(np.ceil((hi - lo) / step)) + 1)) for lo, hi in box]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


@lru_cache(maxsize=None)
def hand(percent):
    """Points on the hand with the jaw ``percent`` open, metres."""
    points = np.vstack([grid(b, 6 if b[2][1] - b[2][0] < 30 else 9) for b in MOVING])
    a = np.deg2rad((percent - 16) * DEG_PER_PERCENT)
    x, z = points[:, 0] - PIVOT[0], points[:, 2] - PIVOT[1]
    points = np.stack([PIVOT[0] + x * np.cos(a) - z * np.sin(a), points[:, 1], PIVOT[1] + x * np.sin(a) + z * np.cos(a)], 1)
    return np.vstack([grid(b, 6 if b[2][0] > -56 else 11) for b in FIXED] + [points]) / 1000


# The joints trail their commands: whole control steps of delay, then a first-order approach (measured).
DELAY, FOLLOW = (2, 2, 1, 0, 1), np.array([.60, .55, .30, .25, .40])


def trailing(path, rest=10):
    """Where the joints really are while ``path`` is commanded, one row per control step, and as they come to rest."""
    path = np.asarray(path, float)
    path = np.vstack([path, np.repeat(path[-1:], rest, 0)])
    wanted = np.stack([path[np.maximum(np.arange(len(path)) - d, 0), j] for j, d in enumerate(DELAY)], 1)
    out = wanted.copy()
    for i in range(1, len(out)):
        out[i] = out[i - 1] + (wanted[i] - out[i - 1]) * FOLLOW
    return out


BEHIND = 1.5             # degrees the arm may hang behind its expected place near cubes
SWEEP = (60, 45, 32)     # openings the moving finger passes on its way
BLOCK = grid([(-13.5, 13.5)] * 3, 9) / 1000   # a held cube


class QuickArm(ArmKinematics):
    """The same arm model, computed several times faster: planning between many cubes asks for it very often."""

    def __init__(self, kin):
        self.__dict__.update(kin.__dict__)
        self.fixed, before = [], np.eye(4)
        for _, kind, origin, axis in self.chain:
            before = before @ origin
            if kind != "fixed":
                x, y, z = axis
                skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0.]])
                self.fixed.append((before[:3, :3], before[:3, 3], np.array(axis, float), skew, skew @ skew))
                before = np.eye(4)
        self.last = before

    def _frames(self, joints_deg):
        angles = np.deg2rad(np.asarray(joints_deg[:5], dtype=float) + self.offset_deg)
        turn, at, axes, origins = self.root[:3, :3], self.root[:3, 3], [], []
        for (rotation, shift, axis, skew, square), c, s in zip(self.fixed, np.cos(angles).tolist(), np.sin(angles).tolist()):
            at = at + turn @ shift
            turn = turn @ rotation
            axes.append(turn @ axis)
            origins.append(at)
            turn = turn + turn @ (s * skew + (1 - c) * square)
        out = np.eye(4)
        out[:3, :3], out[:3, 3] = turn @ self.last[:3, :3], at + turn @ self.last[:3, 3]
        return out, axes, origins

    def poses(self, joints):
        """Tool rotations and grasp centres for many rows of joints at once."""
        angles = np.deg2rad(np.asarray(joints, float)[:, :5] + self.offset_deg)
        turn, at = np.broadcast_to(self.root[:3, :3], (len(angles), 3, 3)), np.broadcast_to(self.root[:3, 3], (len(angles), 3))
        for i, (rotation, shift, _, skew, square) in enumerate(self.fixed):
            c, s = np.cos(angles[:, i])[:, None, None], np.sin(angles[:, i])[:, None, None]
            at = at + turn @ shift
            turn = turn @ rotation
            turn = turn + turn @ (s * skew + (1 - c) * square)
        return turn @ self.last[:3, :3], at + turn @ (self.last[:3, 3] + self.last[:3, :3] @ GRASP_OFFSET)

    def _solve(self, target, q):
        weight = np.r_[np.ones(3), np.full(3, ROTATION_WEIGHT_M)]
        for _ in range(100):
            current, axes, origins = self._frames(q)
            error = self._error(current, target)
            if np.linalg.norm(error[:3]) < 1e-5 and np.linalg.norm(error[3:]) < 1e-4:
                break
            a, d = np.array(axes), current[:3, 3] - np.array(origins)
            jacobian = np.stack([a[:, 1] * d[:, 2] - a[:, 2] * d[:, 1], a[:, 2] * d[:, 0] - a[:, 0] * d[:, 2],
                                 a[:, 0] * d[:, 1] - a[:, 1] * d[:, 0], *a.T])
            jw, ew = jacobian * weight[:, None], error * weight
            delta = jw.T @ np.linalg.solve(jw @ jw.T + 1e-6 * np.eye(6), ew)
            q = q + np.clip(np.rad2deg(delta), -20, 20)
            if np.max(np.abs(delta)) < 1e-7:
                break
        return q


class HomeWallPolicy(HomeCopyPolicy):
    repair_offset_m = OFF_M
    repair_turn_rad = TURN
    repair_gap_m = None  # Default spacing depends on the wall pitch.
    repair_attempts = 4

    def __init__(self, kin, trace=None, wrist_mount=None):
        kin = QuickArm(kin)
        super().__init__(kin, trace, wrist_mount)
        self.phone, self.wrist = WallPhone(), WallWrist(kin, wrist_mount)
        self.piles, self.loose, self.target = [], [], []
        self.twisted, self.pitch = False, PITCH
        self.shift = np.zeros(2)   # of the whole wall: only the places of the piles relative to each other matter
        self.known = {}
        self.fixes, self.fresh = 0, []   # fresh: set down since the last picture

    # ---- geometry ---------------------------------------------------------------------------------
    def slot(self, column):
        return SPOT + self.shift + [0.0, ((len(self.target) - 1) / 2 - column) * self.pitch]

    def rises(self, up, cube):
        """Whether a held cube can be lifted: clear of the walls, at most rubbing along another loose cube."""
        loose = [(c.xy, c.yaw, 0) for c in self.loose if c is not cube]
        others, self.loose = self.loose, []
        walls, self.loose = self.solids([cube]), others
        return self.clear(up, 16, walls, cargo=True, margin=.0) and self.clear(up, 16, loose, cargo=True, margin=-.004)

    def solids(self, skip=()):
        """Known cubes as (xy, yaw, level), and the reference."""
        out = [(c.xy, c.yaw, z) for p in self.piles for z, c in enumerate(p) if not any(c is s for s in skip)]
        out += [(c.xy, c.yaw, 0) for c in self.loose if not any(c is s for s in skip)]
        out += self.fresh
        n = len(self.target)
        out += [(REFERENCE + [0, ((n - 1) / 2 - i) * CUBE], 0.0, z) for i, p in enumerate(self.target) for z in range(len(p))]
        return out

    def clear(self, joints, percent, solids, cargo=False, margin=.001):
        """Whether the hand, and the cube in it, stay out of the known cubes and the table along a path."""
        if not solids:
            return True
        points = hand(percent)
        centre = np.array([[*xy, (z + .5) * CUBE] for xy, _, z in solids])
        turn = np.array([[[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1.]] for _, a, _ in solids])
        joints = np.asarray(joints, float)
        if len(joints) > 1:
            joints = np.vstack([joints, trailing(joints)])
        middle = points.mean(0)
        reach = max(np.linalg.norm(points - middle, axis=1).max(), .10 if cargo else 0) + CUBE * .87 + margin
        order = np.concatenate([np.arange(len(joints))[k::4] for k in (0, 2, 1, 3)])   # most hits are found early
        for rotation, grasp in zip(*self.kin.poses(joints[order])):
            near = np.linalg.norm(centre - (rotation @ middle + grasp), axis=1) < reach
            if not near.any():
                continue
            world = points @ rotation.T + grasp
            if cargo:   # the held cube stays upright when the tool is tilted
                side = rotation[:2, 0] / np.linalg.norm(rotation[:2, 0])
                upright = np.array([[side[0], -side[1], 0], [side[1], side[0], 0], [0, 0, 1.]])
                world = np.vstack([world, BLOCK @ upright.T + rotation @ HELD + grasp])
            local = (world[None] - centre[near][:, None]) @ turn[near].transpose(0, 2, 1)
            if (np.abs(local) < CUBE / 2 + margin).all(-1).any():
                return False
        return True

    def straight(self, q, stops, yaw, tilt=0.0, step=STEP_M):
        """Joint path along straight lines through world points."""
        out, yaws = [], yaw if isinstance(yaw, list) else [yaw] * len(stops)
        for a, b, ya, yb in zip(stops, stops[1:], yaws, yaws[1:]):
            a, b = np.asarray(a, float), np.asarray(b, float)
            n = max(1, int(np.ceil(1.3 * max(np.linalg.norm(b - a), .04 * abs(wrap(yb - ya))) / step)))
            for i in range(1, n + 1):
                s = i / n
                s = s * s * (3 - 2 * s)
                nxt = self.reach(self.polar(a + (b - a) * s, ya + wrap(yb - ya) * s, tilt), q)
                if nxt is None or np.max(np.abs(nxt - q)) > 14:
                    return None
                q = nxt
                out.append(q)
        return out

    def slide(self, q, goal, step=SLOW_M):
        """Straight move of the grasp centre that keeps the wrist's roll and the tool's slope (four joints)."""
        q, goal = np.array(q, float), np.asarray(goal, float)
        start = self.kin.grasp_center(q)

        def measure(v):
            matrix = self.kin._matrix(np.r_[v, q[4]])
            return np.r_[1000 * self.kin.grasp_center(np.r_[v, q[4]]), np.degrees(np.arcsin(np.clip(matrix[2, 2], -1, 1)))]

        slope, out, n = measure(q[:4])[3], [], max(1, int(np.ceil(1.3 * np.linalg.norm(goal - start) / step)))
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            want, v = np.r_[1000 * (start + (goal - start) * s), slope], q[:4].copy()
            for _ in range(6):
                error = want - measure(v)
                if np.max(np.abs(error)) < .02:
                    break
                v = v + np.linalg.lstsq(np.stack([(measure(v + e) - measure(v)) / .05 for e in .05 * np.eye(4)], 1), error, rcond=None)[0]
            new = np.r_[v, q[4]]
            if np.max(np.abs(want - measure(v))) > .5 or np.max(np.abs(new - q)) > 12 or (
                    new < self.kin.limits[:, 0]).any() or (new > self.kin.limits[:, 1]).any():
                return None
            q = new
            out.append(q)
        return out

    def twist(self, q, yaw, centre, most=TWIST):
        """Joints with the jaw turned towards ``yaw`` by the wrist alone, the grasp centre staying at ``centre``."""
        def jaw_yaw(joints):
            return np.arctan2(*self.kin._matrix(joints)[[1, 0], 0])
        turn = np.clip((yaw - jaw_yaw(q) + np.pi / 4) % (np.pi / 2) - np.pi / 4, -most, most)
        rate = wrap(jaw_yaw(q + [0, 0, 0, 0, 1.]) - jaw_yaw(q))
        new, out = np.array(q, float), []
        steps = max(1, int(np.ceil(abs(np.degrees(turn)) / 1.5)))
        for _ in range(steps):
            new = new + [0, 0, 0, 0, turn / rate / steps]
            path = self.slide(new, centre)
            if not path:
                return None
            new = path[-1]
            out.append(new)
        return out

    def line(self, goal, step=SLOW_M):
        if not self.twisted:
            yield from super().line(goal, step)
            return
        joints = self.slide(self.q, goal, step)
        if joints is None:
            raise Failed(f"line to {np.round(1000 * np.asarray(goal))}")
        yield from self.follow(joints)

    def hold_point(self, xy, yaw):
        """Grasp centre that has the fixed finger against a cube at ``xy``."""
        return np.asarray(xy) - down_rotation(yaw)[:2, 0] * HELD[0]

    # ---- ways to pick -----------------------------------------------------------------------------
    def pick_along(self, cube):
        """Pick a cube that lies in front of the wall, even cornerwise, with the fingers left and right of it. The
        bulky side of the hand points to the robot. Closing jaws turn the cube to face them."""
        options = []
        for slant in (0, .15, -.15, .3, -.3, .45, -.45):
            yaw = -np.pi / 2 + slant
            skew = abs((yaw - cube.yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4)
            if skew < .65 and not self.was_bad(cube, 0.0, yaw):
                options.append((skew + .5 * abs(slant), yaw))
        for _, yaw in sorted(options):
            pick = self.pick_table(cube, yaw, percent=45)
            if pick:
                return pick
        return None

    def pick_table(self, cube, yaw, tilt=0.0, percent=32):
        """From above, with the jaws around a loose cube."""
        solids = self.solids([cube])
        axis = down_rotation(yaw, tilt)[:, 0]
        for shift in ((NEAR_M, .0, HELD[0] - TOUCH_M) if not tilt and percent == 32 else (0.0,)):
            at = np.r_[cube.xy, CUBE / 2 + GRASP_DZ] - axis * shift
            for lift in (HOVER_M, .035, .025):
                over = at - down_rotation(yaw, tilt)[:, 2] * lift
                first = self.reach(self.polar(over, yaw, tilt))
                if first is None:
                    continue
                down = self.straight(first, [over, at], yaw, tilt, .003)
                if down and self.clear([first] + down, percent, solids):
                    return dict(first=first, down=down, at=at, yaw=yaw, tilt=tilt, open=OPEN if percent == 32 else percent, cube=cube)
        return None

    def pick_wall(self, cube, level, skip=()):
        """From the front, with the moving finger passing over the cube (and over one on top of it)."""
        solids = self.solids([cube, *skip])
        for slant in (0, .1, -.1, .2, -.2, .3, -.3):   # closing jaws turn the cube to face them
            yaw = wrap(FRONT + cube.yaw + slant)
            axis = down_rotation(yaw)[:, 0]   # towards the robot
            at = np.r_[self.hold_point(cube.xy, yaw) + axis[:2] * (TOUCH_M + .01 * abs(slant)), (level + .5) * CUBE + GRASP_DZ]
            for back in (STANDOFF_M, .045, .035):
                start = at + axis * back
                first = self.reach(self.polar(start, yaw, 0.0))
                if first is None:
                    continue
                down = self.straight(first, [start, at], yaw, 0.0, .003)
                if down and self.clear([first] + down, 85, solids, margin=.0) and all(
                        self.clear(down[-1:], p, solids, margin=.0) for p in SWEEP):
                    return dict(first=first, down=down, at=at, yaw=yaw, tilt=0.0, open=WIDE, cube=cube)
        return None

    def pick_front(self, cube):
        """Pick a cube on the table like one in the wall, when there is no room for the fingers from above."""
        face = min((wrap(cube.yaw + k * np.pi / 2) for k in range(4)), key=abs)
        if self.was_bad(cube, 0.0, wrap(FRONT + face)):
            return None
        pick = self.pick_wall(Seen(cube.colour, cube.xy, face, 1.0), 0, [cube])
        return dict(pick, cube=cube) if pick else None

    def pick_top(self, cube, level):
        """From above with the tilted tool, its wrist turned to the cube."""
        at, solids = np.r_[cube.xy, (level + .5) * CUBE + GRASP_DZ], self.solids([cube])
        for degrees in TILTS[level]:
            for flip in (1, -1):
                tilt, yaw = -flip * np.deg2rad(degrees), self.square_yaw(cube.xy, flip)
                q = self.reach(self.polar(at, yaw, tilt))
                turned = self.twist(q, cube.yaw, at) if q is not None else None
                for lift in (.045, .035, .025) if turned else ():
                    up = self.slide(turned[-1], at - self.kin._matrix(turned[-1])[:3, 2] * lift, .003)
                    if up and self.clear(up[::-1], 32, solids, margin=.0):
                        return dict(first=up[-1], down=up[-2::-1] + [turned[-1]], at=at, yaw=yaw, tilt=tilt, open=OPEN,
                                    cube=cube, turned=True)
        return None

    # ---- ways to put down -------------------------------------------------------------------------
    def carry_path(self, q, stops, solids, deep):
        """Carry a cube from joints ``q`` through polar ``stops``: directly, or ``deep`` with a search."""
        path = self.path(q, stops)
        if path and self.clear(path, 16, solids, cargo=True, margin=.0):
            return path
        goal = self.reach(stops[-1]) if deep else None
        way = goal is not None and self.search(np.array(q), goal, 16, solids, margin=.002, cargo=True, tries=400)
        if way:
            for step in (2.0, 1.0):
                path = self.ramp(q, way, step)
                if self.clear(path, 16, solids, cargo=True, margin=.0):
                    return path
        return None

    def to_wall(self, pick, aim, level, deep=False):
        """Carry to a place on the first three levels, arriving from the front."""
        seat = (level + .5) * CUBE
        goal = np.r_[self.hold_point(aim, FRONT), seat + GRASP_DZ]
        over = goal.copy(); over[2] = min(max(CARRY_M, goal[2] + CUBE + .003), ROW_LIMIT_M)
        at, q = pick["at"], pick["down"][-1]
        solids = self.solids([pick["cube"]])
        for back, height in [(b, h) for h in (CARRY_M, .045) for b in (STANDOFF_M, .045, .035, .030)]:
            rise = at.copy(); rise[2] = max(height, at[2])
            front = over - [back, 0, 0]
            a, b = self.polar(rise, pick["yaw"], 0.0), self.polar(front, FRONT, 0.0)
            near = a.copy(); near[0] = b[0]; near[2] = b[2]   # pull in before panning
            up = self.straight(q, [at, rise], pick["yaw"])
            if not up:
                continue
            pan = self.carry_path(up[-1], [a, near, b], solids, deep)
            if not pan:
                continue
            into = self.straight(pan[-1], [front, over], FRONT)
            last = into and self.straight(into[-1], [over, goal + [0, 0, .006]], FRONT, 0.0, .003)
            if last and self.straight(last[-1], [goal + [0, 0, .006], goal], FRONT, 0.0, SLOW_M) and self.rises(
                    up, pick["cube"]) and self.clear(pan + into + last, 16, solids, cargo=True, margin=.0) and all(
                            self.clear(last[-1:], p, solids, margin=.0) for p in SWEEP):
                return dict(pick, carry=up + pan + into + last, goal=np.r_[aim, seat], goal_yaw=FRONT, leave="front")
        return None

    def to_table(self, pick, xy, yaw, deep=False):
        """Set aside on the table. Far corners do not allow the usual height."""
        for height in (CARRY_M, .045) if deep else (CARRY_M,):
            plan = self.over_table(pick, xy, yaw, height, deep)
            if plan:
                return plan
        return None

    def over_table(self, pick, xy, yaw, height, deep):
        at, q = pick["at"], pick["down"][-1]
        goal = np.r_[self.hold_point(xy, yaw), CUBE / 2 + GRASP_DZ]
        over = goal.copy(); over[2] = height
        rise = at.copy(); rise[2] = max(height, at[2] + .004)
        stops = [at]
        if pick["open"] == WIDE:   # out of the wall first
            stops.append(at + [0, 0, .004])
            stops.append(at + down_rotation(pick["yaw"])[:, 0] * .035 + [0, 0, .004])
            rise = stops[-1].copy(); rise[2] = max(height, at[2] + .004)
        up = self.straight(q, stops + [rise], pick["yaw"])
        solids = self.solids([pick["cube"]])
        pan = up and self.carry_path(up[-1], [self.polar(rise, pick["yaw"], 0.0), self.polar(over, yaw, 0.0)], solids, deep)
        last = pan and self.straight(pan[-1], [over, goal + [0, 0, .006]], yaw, 0.0)
        if not last or not self.straight(last[-1], [goal + [0, 0, .006], goal], yaw, 0.0, SLOW_M):
            return None
        if not self.rises(up, pick["cube"]) or not self.clear(pan + last, 16, solids, cargo=True, margin=.0):
            return None
        return dict(pick, carry=up + pan + last, goal=np.r_[xy, CUBE / 2], goal_yaw=yaw, leave="up")

    def neighbour(self, aim, level):
        """Side (1 towards larger y, -1, or 0) of a cube right next to ``aim`` on the same level."""
        return next((int(np.sign(p[level].xy[1] - aim[1])) for p in self.piles if len(p) > level
                     and CUBE / 2 < abs(p[level].xy[1] - aim[1]) < 1.6 * CUBE), 0)

    def to_top(self, pick, aim, level):
        """Carry to the fourth level with a tilted tool, over the wall."""
        flip = 1 if wrap(pick["yaw"] - self.heading(pick["cube"].xy)) > 0 else -1
        side = self.neighbour(aim, level)
        if side:   # the fixed finger fits beside the neighbour, the other one opens outwards
            plans = (self.onto_top(pick, aim - [0, side * aside], level, flip, True) for aside in ASIDE_M)
            return next(filter(None, plans), None) if side == flip else None
        return self.onto_top(pick, aim, level, flip, False)

    def arrivals(self, goal, flip):
        """Heights over a fourth-level place from which the hand can turn square and come down. Kept until the next
        picture, as planning asks for the same few places again and again."""
        key = (flip, *np.round(goal, 5))
        if key not in self.known:
            self.known[key] = []
            for above in (ABOVE_M, .008, .005):
                q = self.reach(goal + [0, 0, above, 0, 0])
                centre = self.kin.grasp_center(q) if q is not None else None
                turn = self.twist(q, 0.0, centre) if q is not None else None
                last = turn and self.slide(turn[-1], centre - [0, 0, above])
                if last and self.clear(turn + last, 16, self.solids(), cargo=True, margin=-.0015):
                    self.known[key].append(above)
        return self.known[key]

    def onto_top(self, pick, aim, level, flip, tight):
        seat, centre = (level + .5) * CUBE, aim - [0, flip * HELD[0]]   # the jaws end up along the wall
        yaw, tilt = self.square_yaw(centre, flip), pick["tilt"]
        goal = self.polar(np.r_[centre, seat + GRASP_DZ], yaw, tilt)
        here = self.polar(pick["at"], pick["yaw"], tilt)
        for above in self.arrivals(goal, flip):
            high = goal + [0, 0, above, 0, 0]
            rise = here.copy(); rise[2] = high[2]
            low = here.copy(); low[2] = CARRY_M
            for stops in ([here, low, rise, high], [here, low, high + [0, np.sign(here[1] - goal[1]) * .35, 0, 0, 0], high]):
                carry = self.path(pick["down"][-1], stops)
                over = self.kin.grasp_center(carry[-1]) if carry else None
                turn = carry and self.twist(carry[-1], 0.0, over)
                last = turn and self.slide(turn[-1], over - [0, 0, above])
                if last and self.clear(carry + turn, 16, self.solids([pick["cube"]]), cargo=True, margin=.0):
                    return dict(pick, carry=carry + turn, goal=np.r_[aim, seat], goal_yaw=yaw, leave="up", twisted=True, tight=tight)
        return None

    # ---- plans ------------------------------------------------------------------------------------
    def was_bad(self, cube, tilt, yaw):
        return any(np.linalg.norm(xy - cube.xy) < .006 and abs(t - tilt) < .02 and abs(wrap(y - yaw)) < .3
                   for xy, t, y in self.bad)

    def cost(self, plan):
        return np.max(np.abs(plan["first"] - np.r_[self.q[0], FOLD[1:]])) + len(plan["carry"])

    def plan_add(self, cube, aim, level, deep=False):
        if level < TILT_FROM:
            plans = []
            yaws = [wrap(cube.yaw + k * np.pi / 2) for k in range(4)]
            for pick in [None if self.was_bad(cube, 0.0, y) else self.pick_table(cube, y) for y in yaws] + [
                    pick(cube) for pick in (self.pick_along, self.pick_front) if deep]:
                plan = pick and self.to_wall(pick, aim, level, deep)
                if plan:
                    plans.append(plan)
            return min(plans, key=self.cost, default=None)
        side = self.neighbour(aim, level)
        for degrees in TILTS[level]:
            if not np.interp(degrees, REACH_TILTS, REACH_LEAST) <= self.radius(cube.xy) <= REACH_MOST:
                continue
            for flip in (side,) if side else (1, -1):
                tilt, yaw = -flip * np.deg2rad(degrees), self.square_yaw(cube.xy, flip)
                if abs((yaw - cube.yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4) > SQUARE or self.was_bad(cube, tilt, yaw):
                    continue
                pick = self.pick_table(cube, yaw, tilt)
                plan = pick and self.to_top(pick, aim, level)
                if plan:
                    return plan
        return None

    def free_spots(self, near, room=.050):
        """Free places on the table, nearest first."""
        half = len(self.target) * self.pitch / 2
        taken = [xy for xy, _, z in self.solids() if z == 0]
        spots = []
        for x in np.arange(.160, .271, .015):
            for y in np.arange(-.210, .211, .015):
                if abs(y) < half + .050 or any(np.linalg.norm([x - a, y - b]) < room for a, b in taken):
                    continue
                spots.append(np.array([x, y]))
        return sorted(spots, key=lambda p: np.linalg.norm(p - near))

    def plan_turn(self, cube, aim, level):
        """Set a cube down facing the shoulder, where the tilted tool can pick it for the fourth level."""
        least, tried = np.interp(TILTS[level][0], REACH_TILTS, REACH_LEAST) + .004, 0
        others, self.loose = self.loose, [c for c in self.loose if c is not cube]
        try:
            side = self.neighbour(aim, level)   # next to a pile as tall, only the outer side leaves room to come from
            # Best where both the upright and the tilted hand reach well.
            spots = sorted(self.free_spots(cube.xy), key=lambda p: np.linalg.norm(p - cube.xy) + 3 * abs(self.radius(p) - .212))
            for xy in spots:
                if side * xy[1] > 0:
                    continue
                if not least <= self.radius(xy) <= REACH_MOST - .004:
                    continue
                face = next((y for y in (self.square_yaw(xy, 1), self.square_yaw(xy, -1))
                             if self.plan_add(Seen(cube.colour, xy, y, 1.0), aim, level)), None)
                if face is None:
                    continue
                for k in range(4):
                    pick = self.pick_table(cube, wrap(cube.yaw + k * np.pi / 2))
                    for j in range(4) if pick else ():
                        plan = self.to_table(pick, xy, wrap(face + j * np.pi / 2), deep=True)
                        if plan:
                            return plan
                tried += 1
                if tried >= 12:
                    break
        finally:
            self.loose = others
        return None

    def plan_fix(self, column, level):
        """Grip a standing cube from the front, lift it a little and set it down in its place."""
        pile = self.piles[column]
        if level >= TILT_FROM:
            return self.plan_fix_top(column, level)
        cube, riders = pile[level], pile[level + 1:]
        pick = self.pick_wall(cube, level, riders)
        if not pick:
            return None
        lift = .003 if riders else .005
        at = pick["at"]
        aim = self.aim(column, level)
        goal = np.r_[self.hold_point(aim, FRONT), at[2]]
        carry = self.straight(pick["down"][-1], [at, at + [0, 0, lift], goal + [0, 0, lift]], [pick["yaw"], pick["yaw"], FRONT],
                              0.0, .0025)
        if not carry or not self.straight(carry[-1], [goal + [0, 0, lift], goal], FRONT, 0.0, SLOW_M):
            return None
        return dict(pick, carry=carry, goal=np.r_[aim, (level + .5) * CUBE], goal_yaw=FRONT, leave="front")

    def plan_push(self, column, level, side):
        """Push a cube on the fourth level against its neighbour with the fixed finger, the jaw wide open."""
        cube, aim = self.piles[column][level], self.aim(column, level)
        yaw = -side * np.pi / 2
        solids, out = self.solids([cube]), np.array([0, -side, 0.0])
        face = CUBE / 2 * (abs(np.cos(cube.yaw)) + abs(np.sin(cube.yaw)))
        height = (level + .5) * CUBE + GRASP_DZ
        # The inner side of the fixed finger lies half a cube beyond the place of a held cube.
        start = np.r_[cube.xy, height] + out * (face + .004 - CUBE / 2 - HELD[0])
        end = np.r_[cube.xy[0], aim[1], height] - out * (HELD[0] + PRESS_M)
        for degrees in TILTS[level]:
            tilt, square = side * np.deg2rad(degrees), self.square_yaw(start[:2], -side)
            q = self.reach(self.polar(start, square, tilt))
            turned = self.twist(q, yaw, start, np.deg2rad(24)) if q is not None else None
            push = turned and self.slide(turned[-1], end)
            for lift in (.045, .035, .025) if push else ():
                up = self.slide(turned[-1], start - self.kin._matrix(turned[-1])[:3, 2] * lift, .003)
                if up and self.clear(up[::-1] + push, 85, solids, margin=.0):
                    return dict(cube=cube, first=up[-1], down=up[-2::-1] + [turned[-1]], push=push, start=start, yaw=square, tilt=tilt)
        return None

    def push_in(self, plan):
        self.tilt, self.yaw, self.twisted = plan["tilt"], plan["yaw"], True
        yield from self.fold(plan["first"][0])
        yield from self.jaws(WIDE, 12)
        yield from self.swing(plan["first"])
        yield from self.settle()
        yield from self.follow(plan["down"])
        yield from self.settle()
        yield from self.follow(plan["push"])
        yield from self.wait(6)
        self.trace("pushed")
        yield from self.line(self.centre() + (plan["start"] - self.centre()) * .5)
        yield from self.back_off()

    def plan_fix_top(self, column, level):
        pick, aim = self.pick_top(self.piles[column][level], level), self.aim(column, level)
        if not pick:
            return None
        at, goal = pick["at"], np.r_[aim, (level + .5) * CUBE]
        up = self.slide(pick["down"][-1], at + [0, 0, .006])
        over = up and self.slide(up[-1], np.r_[aim, at[2] + .006])
        turn = over and self.twist(over[-1], 0.0, np.r_[aim, at[2] + .006])
        if not turn or not self.slide(turn[-1], np.r_[aim, at[2]]):
            return None
        return dict(pick, carry=up + over + turn, goal=goal, goal_yaw=pick["yaw"], leave="up", twisted=True, tight=bool(self.neighbour(aim, level)))

    def plan_clear(self, room=.045):
        """Set a fallen cube aside that lies in the way of the wall."""
        half = len(self.target) * self.pitch / 2
        for cube in sorted(self.loose, key=lambda c: np.linalg.norm(c.xy - SPOT)):
            if abs(cube.xy[1]) > half + room or not .165 < cube.xy[0] < .315:
                continue
            picks = [self.pick_table(cube, wrap(cube.yaw + k * np.pi / 2 + slant)) for slant in (0, .2, -.2) for k in range(4)]
            picks += [self.pick_along(cube), self.pick_front(cube)]
            for pick in filter(None, picks):
                for xy in self.free_spots(cube.xy, .046)[::2][:16]:
                    for yaw in (np.pi / 2, -np.pi / 2, FRONT):
                        plan = self.to_table(pick, xy, yaw, deep=True)
                        if plan:
                            return plan
        return None

    def make_room(self, column, level):
        """The hand is too wide for a low place beside a tall pile: lower the neighbour, it is rebuilt later."""
        tall = [j for j in (column - 1, column + 1) if 0 <= j < len(self.piles) and len(self.piles[j]) > level + 1]
        return next(filter(None, (self.plan_remove(j) for j in sorted(tall, key=lambda j: -len(self.piles[j])))), None)

    def plan_remove(self, column):
        """Take the top cube off a pile."""
        level, cube = len(self.piles[column]) - 1, self.piles[column][-1]
        if level >= TILT_FROM:
            return self.plan_remove_top(cube, level)
        pick = self.pick_wall(cube, level)
        for xy in self.free_spots(cube.xy)[:30] if pick else ():
            for yaw in (FRONT, np.pi / 2, -np.pi / 2):
                plan = self.to_table(pick, xy, yaw, deep=True)
                if plan:
                    return plan
        return None

    def plan_remove_top(self, cube, level):
        pick = self.pick_top(cube, level)
        if not pick:
            return None
        tilt, flip, solids = pick["tilt"], -int(np.sign(pick["tilt"])), self.solids([cube])
        high = pick["at"] + [0, 0, .012]
        up = self.slide(pick["down"][-1], high)
        back = up and self.twist(up[-1], pick["yaw"], high)
        for xy in self.free_spots(cube.xy)[::2] if back else ():
            if not np.interp(np.degrees(abs(tilt)), REACH_TILTS, REACH_LEAST) <= self.radius(xy) <= REACH_MOST:
                continue
            yaw = self.square_yaw(xy, flip)
            goal = self.polar(np.r_[xy, CUBE / 2 + GRASP_DZ], yaw, tilt)
            over, low = goal + [0, 0, high[2] - goal[2], 0, 0], goal + [0, 0, .012, 0, 0]
            carry = self.path(back[-1], [self.polar(high, pick["yaw"], tilt), over, low])
            if carry and self.path(carry[-1], [low, goal], SLOW_M) and self.clear(up + back + carry, 16, solids, cargo=True, margin=.0):
                return dict(pick, carry=up + back + carry, goal=np.r_[xy, CUBE / 2], goal_yaw=yaw, leave="up")
        return None

    # ---- carrying out -----------------------------------------------------------------------------
    @staticmethod
    def ramp(start, stops, step):
        """Smooth joint path through ``stops``, one row per control step."""
        out, at = [], np.asarray(start, float)
        for stop in stops:
            n = max(1, int(np.ceil(1.5 * np.max(np.abs(stop - at)) / step)))
            s = np.arange(1, n + 1)[:, None] / n
            out += list(at + (stop - at) * s * s * (3 - 2 * s))
            at = np.asarray(stop, float)
        return out

    def search(self, start, goal, percent, solids, margin=.004, tries=1500, cargo=False):
        """Joint path from two trees grown towards each other (RRT-Connect), then shortened."""
        rng, weight = np.random.default_rng(0), np.array([1, 1, 1, .6, .4])
        low = np.maximum(self.kin.limits[:, 0], np.minimum(start, goal) - [25, 30, 30, 45, 90])
        high = np.minimum(self.kin.limits[:, 1], np.maximum(start, goal) + [25, 30, 30, 45, 90])

        def free(q):
            return self.kin.grasp_center(q)[2] > (.032 if cargo else .012) and self.clear([q], percent, solids, cargo=cargo, margin=margin)

        def edge(a, b):
            n = max(1, int(np.ceil(np.max(np.abs(b - a)) / 3)))
            return all(free(a + (b - a) * i / n) for i in range(1, n))

        def grow(tree, parents, target, reach=12.0):
            near = int(np.argmin(np.linalg.norm((np.array(tree) - target) * weight, axis=1)))
            move = target - tree[near]
            size = np.max(np.abs(move))
            new = target if size <= reach else tree[near] + move * reach / size
            if not free(new) or not edge(tree[near], new):
                return None
            tree.append(new)
            parents.append(near)
            return size <= reach

        trees, parents, flipped = [[start], [goal]], [[-1], [-1]], False
        for i in range(tries):
            target = trees[1][0] if i % 5 == 0 else rng.uniform(low, high)
            if grow(trees[0], parents[0], target) is not None:
                end, done = trees[0][-1], False
                while done is False:
                    done = grow(trees[1], parents[1], end)
                if done:
                    halves = []
                    for tree, parent in zip(trees, parents):
                        k, half = len(tree) - 1, []
                        while k >= 0:
                            half.append(tree[k])
                            k = parent[k]
                        halves.append(half)
                    way = halves[0][::-1] + halves[1][1:]
                    way = way[::-1] if flipped else way
                    for _ in range(60):
                        if len(way) < 3:
                            break
                        a, b = sorted(rng.choice(len(way), 2, replace=False))
                        if b - a > 1 and edge(way[a], way[b]):
                            way = way[:a + 1] + way[b:]
                    return way[1:]
            trees, parents, flipped = trees[::-1], parents[::-1], not flipped
        return None

    def swing(self, goal):
        """Move the empty hand to ``goal``, moving the joints in an order that keeps it off the cubes."""
        start, goal = self.q.copy(), np.asarray(goal, float)
        percent = min((16, 32, 45, 85), key=lambda p: abs(p - self.jaw))
        arm, pan = np.r_[goal[:3], start[3:]], np.r_[goal[0], start[1:]]
        shoulder = np.r_[start[0], goal[1:3], start[3:]]
        tucked = np.r_[start[0], FOLD[1:]]
        ways = [[goal], [shoulder, goal], [np.r_[start[:3], goal[3:]], goal], [np.r_[start[:4], goal[4]], goal], [arm, goal],
                [pan, goal], [np.r_[start[0], goal[1], start[2:]], shoulder, goal],
                [np.r_[start[:2], goal[2], start[3:]], shoulder, goal], [np.r_[goal[0], FOLD[1:3], goal[3:]], goal],
                [tucked, np.r_[goal[0], FOLD[1:]], goal]]
        solids, best, near = self.solids(), None, True
        for margin, step in ((.020, 3.0), (.008, 2.0), (.005, 1.5), (.003, 1.5), (.001, 1.0)):
            for way in ways:
                path = self.ramp(start, way, step)
                if all(self.kin.grasp_center(q)[2] > .008 for q in path[:-1:3]) and self.clear(path, percent, solids, margin=margin):
                    best, near = path, margin < .02
                    break
            if best:
                break
        if best is None:
            way = self.search(start, goal, percent, solids) or self.search(start, goal, percent, solids, margin=.0015)
            for step in (2.0, 1.0) if way else ():
                path = self.ramp(start, way, step)
                if self.clear(path, percent, solids, margin=.0015):
                    best = path
                    break
        if best is None:
            self.log.append("no clear way for the empty hand")
            best = self.ramp(start, ways[0], 1.0)
        if near:
            yield from self.escort(best, [not self.clear([q], percent, solids, margin=NEAR_CUBE_M) for q in best])
        else:
            yield from self.follow(best)

    def escort(self, path, near):
        """Follow a path, waiting at its ``near`` points, close to cubes, for an arm that hangs behind its usual delay."""
        sent, real = [self.q.copy()], np.array(self.obs["state"][:5], float)
        hold = self.q - real   # a standing error is there from the start
        waits = 0
        for i, q in enumerate(path):
            soon = any(near[i:i + 4])
            for _ in range(20):
                self.q = q
                sent.append(q)
                real = real + (np.array([sent[max(len(sent) - 1 - d, 0)][j] for j, d in enumerate(DELAY)]) - hold - real) * FOLLOW
                hold = hold * .8
                yield
                if np.max(np.abs(real - self.obs["state"][:5])[:4]) < BEHIND or not soon or waits >= MOST_WAIT:
                    break
                waits += 1

    def fold(self, pan=None):
        yield from self.swing(np.r_[self.q[0], FOLD[1:]])
        if pan is not None and abs(pan - self.q[0]) > .1:
            yield from self.joints(np.r_[pan, FOLD[1:]])

    def carry_out(self, plan):
        cube, self.tilt, self.yaw = plan["cube"], plan["tilt"], plan["yaw"]
        self.twisted = plan.get("turned", False)
        yield from self.fold(plan["first"][0])
        yield from self.jaws(plan["open"], 2 if plan["open"] == OPEN else 12)
        yield from self.swing(plan["first"])
        yield from self.settle()
        yield from self.follow(plan["down"])
        yield from self.settle()
        self.trace("before grasp")
        yield from self.jaws(0.0, 12 if plan["open"] == OPEN else 22)
        self.trace("grasped")
        if not self.holding():
            self.log.append(f"missed {cube.colour}")
            yield from self.leave(plan)
            return False
        self.loose = [c for c in self.loose if c is not cube]
        yield from self.follow(plan["carry"])
        self.yaw, self.twisted = plan["goal_yaw"], plan.get("twisted", False)
        yield from self.wait(4)
        yield from self.settle()
        if not self.holding():
            self.log.append(f"dropped {cube.colour}")
            yield from self.back_off()
            return False
        yield from self.deposit(plan)
        return True

    def deposit(self, plan):
        goal = plan["goal"]
        for _ in range(3):
            error = goal[:2] - self.held_at()[:2]
            if np.linalg.norm(error) < .001:
                break
            yield from self.line(self.centre() + [*error, 0])
            yield from self.settle(12)
        offset = self.centre() - self.held_at()
        yield from self.line(goal + [0, 0, DROP_M] + offset)
        yield from self.settle(12)
        self.trace("placed")
        self.frozen = True
        self.fresh = [(goal[:2], plan["goal_yaw"], goal[2] / CUBE - .5)]
        yield from self.leave(plan)

    def back_off(self):
        """Leave along the fingers."""
        here, axis = self.centre(), self.kin._matrix(self.q)[:3, 2]
        for back in (.045, .035, .025, .015):
            try:
                yield from self.line(here - axis * back, .003)
                break
            except Failed:
                continue
        self.twisted = False

    def leave(self, plan):
        if plan["leave"] != "front":
            yield from self.jaws(OPEN, 14)
            yield from self.line(self.centre() + self.kin._matrix(self.q)[:3, 0] * (.001 if plan.get("tight") else HELD[0]))
            yield from self.wait(4)
            self.frozen = False
            yield from self.back_off()
            return
        yield from self.jaws(WIDE, 26)
        self.trace("opened")
        here, axis = self.centre(), down_rotation(self.yaw)[:, 0]
        for back in (STANDOFF_M, .045, .035):
            out = self.straight(self.q, [here, here + axis * back], self.yaw, 0.0, .003)
            if out:
                yield from self.follow(out)
                break
        else:
            self.log.append("could not leave to the front")
        self.frozen = False
        self.trace("freed")

    # ---- the task ---------------------------------------------------------------------------------
    def read_reference(self):
        report, before, views = {"columns": [], "uncertain": True}, None, []
        for pan in READ_PANS:
            yield from self.jaws(READ_OPEN, 1)
            yield from self.joints(np.r_[pan, READ_TALL[1:]])
            yield from self.settle(25)
            report = self.wrist.read_wall(self.obs["wrist"], self.obs["state"][:5])
            views.append(report["columns"])
            if report["uncertain"]:
                self.log.append(f"unsure of {report['columns']}")
                continue
            if before == report["columns"]:   # two views agree
                return report
            before = report["columns"]
        # A camera a little off its calibration matches less well, but three equal views are no accident.
        return dict(report, uncertain=not views[0] or any(v != views[0] for v in views))

    def aim(self, column, level):
        """The place of a cube: its slot, drawn a little towards the cube below."""
        aim, pile = self.slot(column).copy(), self.piles[column]
        if level:
            aim += (pile[level - 1].xy - aim) * .3
        # Neighbours are never exactly in place either: use the room there really is.
        low, high = -np.inf, np.inf
        ideal = []
        for side in (-1, 1):   # the next column has a smaller y
            if 0 <= column + side < len(self.piles) and len(self.piles[column + side]) > level:
                cube = self.piles[column + side][level]
                room = CUBE / 2 * (1 + abs(np.cos(cube.yaw)) + abs(np.sin(cube.yaw))) + ROOM_M
                if side > 0:
                    low = cube.xy[1] + room
                    ideal.append(cube.xy[1] + self.pitch)
                else:
                    high = cube.xy[1] - room
                    ideal.append(cube.xy[1] - self.pitch)
        if ideal:
            aim[1] = np.clip(aim[1], min(ideal) - .001, max(ideal) + .001)
        aim[1] = (low + high) / 2 if low > high else np.clip(aim[1], low, high)
        return aim

    def off(self, column, level):
        cube = self.piles[column][level]
        return (np.linalg.norm(cube.xy - self.slot(column)) / self.repair_offset_m,
                abs(cube.yaw) / self.repair_turn_rad)

    def observe(self, image, pending=None):
        """Update the piles and the loose cubes. ``pending``: column and colour of a cube just set down."""
        labels, self.fresh, self.known = label_image(image), [], {}
        piles = [list(p) for p in self.piles]
        if pending is not None:
            column, colour, at = pending
            piles[column].append(Seen(colour, np.array(at), 0.0, 1.0))
        before = sum(map(len, self.piles))
        self.piles = self.phone.follow(labels, piles, [self.slot(i) for i in range(len(piles))])
        now = sum(map(len, self.piles))
        standing = [p[0].xy - self.slot(i) + self.shift for i, p in enumerate(self.piles) if p]
        self.shift = np.clip(np.median(standing, 0), -MOST_SHIFT_M, MOST_SHIFT_M) if standing else np.zeros(2)
        if now < before:
            self.log.append(f"{before - now} cube{'s' if before - now > 1 else ''} fell")
        self.loose = self.phone.scattered(labels, self.piles)

    def _episode(self):
        yield from self.fold()
        self.report = yield from self.read_reference()
        if self.report["uncertain"]:
            self.log.append("could not read the reference")
            return
        self.target = self.report["columns"]
        heights = [len(p) for p in self.target]
        if any(a == b == TILT_FROM + 1 for a, b in zip(heights, heights[1:])):
            self.pitch = TALL_PITCH
        self.log.append("read " + " | ".join(" ".join(p) for p in self.target))
        self.piles, pending, attempts = [[] for _ in self.target], None, {}
        for _ in range(6 * sum(map(len, self.target)) + 6):
            image = yield from self.look()
            self.observe(image, pending)
            pending = None
            try:
                done = yield from self.advance(attempts)
            except Failed as error:
                self.log.append(f"failed: {error}")
                self.bad = self.bad[1:]
                self.failures = getattr(self, "failures", 0) + 1
                if self.failures > 6:
                    return
                continue
            if done is True:
                self.log.append("built")
                return
            pending = done

    def advance(self, attempts):
        """Put the worst standing cube right, or add the next one. Returns the added (column, colour), True when done."""
        # 1. Straighten, lowest cubes first. Only tops are in full view, so only tops are judged.
        wrong = []
        gap_limit = self.repair_gap_m if self.repair_gap_m is not None else WIDEST_M + self.pitch - PITCH
        for i, pile in enumerate(self.piles):
            if pile:
                z = len(pile) - 1
                far, turned = self.off(i, z)
                for other in self.piles[max(i - 1, 0):i] + self.piles[i + 1:i + 2]:
                    if len(other) > z:
                        far = max(far, (abs(other[z].xy[1] - pile[z].xy[1]) - CUBE) / gap_limit)
                aim = self.aim(i, z)
                if np.linalg.norm(pile[z].xy - aim) < .0012 and turned < 1:
                    continue   # neighbours leave no better place
                if max(far, turned) > 1 + 1e-12 and attempts.get((i, z), 0) < self.repair_attempts:
                    wrong.append((z, -max(far, turned), i))
        for z, _, i in sorted(wrong):
            cube = self.piles[i][z]
            attempts[i, z] = attempts.get((i, z), 0) + 1
            side = self.neighbour(cube.xy, z) if z >= TILT_FROM else 0
            push = self.plan_push(i, z, side) if side and min(
                abs(p[z].xy[1] - cube.xy[1]) for p in self.piles[max(i - 1, 0):i] + self.piles[i + 1:i + 2] if len(p) > z
            ) > CUBE + self.pitch - PITCH + .0025 else None
            if push:
                self.fixes += 1
                self.log.append(f"pushing {cube.colour} in at pile {i + 1} level {z + 1}")
                yield from self.push_in(push)
                return None
            plan = self.plan_fix(i, z)
            if plan:
                self.fixes += 1
                self.log.append(f"straightening {cube.colour} at pile {i + 1} level {z + 1}, off by "
                                f"{1000 * np.linalg.norm(cube.xy - self.slot(i)):.1f} mm and {np.degrees(cube.yaw):.0f} deg")
                yield from self.carry_out(plan)
                return None
            plan = self.plan_clear(.010)
            if plan:
                self.log.append(f"clearing {plan['cube'].colour} out of the way")
                yield from self.carry_out(plan)
                return None
            plan = self.plan_remove(i) if max(self.off(i, z)) > 1.6 else None
            if not plan and max(self.off(i, z)) > 1.5:
                plan = self.make_room(i, z)
                if plan:
                    attempts[i, z] -= 1
            self.log.append(f"cannot straighten {cube.colour} at pile {i + 1} level {z + 1}" + (
                f", taking {plan['cube'].colour} off" if plan else ""))
            if plan:
                yield from self.carry_out(plan)
                return None
        # 2. Add, row by row, so that neighbours are never more than one cube higher.
        missing = [(len(p), i) for i, p in enumerate(self.piles) if len(p) < len(self.target[i])]
        if not missing:
            return True
        level, _ = min(missing)
        troubles = []
        for _, i in sorted((abs(i - (len(self.target) - 1) / 2), i) for z, i in missing if z == level):
            colour = self.target[i][level]
            cubes = [c for c in self.loose if c.colour == colour]
            if not cubes:
                troubles.append(f"no loose {colour} cube in view")
                continue
            aim = self.aim(i, level)
            plans = [p for p in (self.plan_add(c, aim, level) for c in cubes) if p]
            if not plans and level < TILT_FROM:
                plans = [p for p in (self.plan_add(c, aim, level, True) for c in cubes) if p]
            if plans:
                plan = min(plans, key=self.cost)
                self.log.append(f"{colour} to pile {i + 1} level {level + 1}")
                if (yield from self.carry_out(plan)):
                    return i, colour, plan["goal"][:2]
                self.bad.append((plan["cube"].xy, plan["tilt"], plan["yaw"]))
                return None
            if level >= TILT_FROM:
                turns = [p for p in (self.plan_turn(c, aim, level) for c in cubes) if p]
                if turns:
                    self.log.append(f"turning {colour}")
                    plan = min(turns, key=self.cost)
                    if not (yield from self.carry_out(plan)):
                        self.bad.append((plan["cube"].xy, plan["tilt"], plan["yaw"]))
                    return None
            troubles.append(f"no way to bring {colour} to pile {i + 1} level {level + 1}")
        plan = self.plan_clear()
        if plan:
            self.log.append(f"clearing {plan['cube'].colour} out of the way")
            yield from self.carry_out(plan)
            return None
        for z, i in sorted(missing):
            plan = self.make_room(i, z) if z == level else None
            if plan:
                self.log.append(f"taking {plan['cube'].colour} off to make room at pile {i + 1}")
                yield from self.carry_out(plan)
                return None
        # A needed cube may lie too close to a tall pile for the hand: lower that pile.
        wanted = {self.target[i][z] for z, i in missing}
        for cube in sorted((c for c in self.loose if c.colour in wanted), key=lambda c: np.linalg.norm(c.xy - SPOT)):
            near = [(np.linalg.norm(p[-1].xy - cube.xy), i) for i, p in enumerate(self.piles) if len(p) > 1]
            plan = self.plan_remove(min(near)[1]) if near and min(near)[0] < .060 else None
            if plan:
                self.log.append(f"taking {plan['cube'].colour} off to get at {cube.colour}")
                yield from self.carry_out(plan)
                return None
        raise Failed("; ".join(troubles))
