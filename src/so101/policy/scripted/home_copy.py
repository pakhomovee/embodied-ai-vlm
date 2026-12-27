"""Closed-loop controller for Home Copy: read the reference tower, then rebuild it cube by cube.

``HomeCopyPolicy.act(observation)`` returns six follower values for the next 1/30 s. It uses the masked
phone view, the wrist view, the joint readings and the station calibration, never simulator poses.

The first three levels are set down with a vertical tool. Higher ones need the tool tilted outwards. A
held cube tilts with it, so it has to be picked up at the tilt at which it is set down, and a tilted tool
can only face straight away from the shoulder. Cubes for those levels are first turned to face it.
"""
import numpy as np

from .home_vision import CUBE, SPOT, Phone, Seen, Wrist
from .kinematics import ArmKinematics, grasp_frame, down_rotation, wrap

FOLD = np.array([0.0, -98.0, 88.0, 0.0, -90.0])   # compact enough to pass the tower
SIDE_DEG = 85.0            # pan at which the folded arm leaves the phone's view of the cubes
READ_TALL = np.array([-11.2, -98.66, 96.56, 19.74, -90.0])   # all six levels in the wrist view
OPEN, READ_OPEN = 32.0, 47.0   # 32 % leaves about 1 cm on each side of a cube
HELD = np.array([0.0112, 0.0, 0.0062])   # held cube centre minus grasp centre, in the tool frame
GRASP_DZ = 0.006           # grasp centre above the cube centre
HOVER_M = 0.045
CARRY_M = 0.063            # grasp height that takes a cube over cubes on the table
ABOVE_M = 0.012            # height above its seat at which a cube arrives over the stack
DROP_M = 0.002             # let go this far above the stack: pressing would tilt it
SWING = np.deg2rad(20)     # arrive over the stack from this far to its side
TILT_FROM = 3              # first level (from zero) set down with a tilted tool
TILTS = {3: (20, 24, 16), 4: (28, 30, 26), 5: (36, 34, 38)}   # degrees, best first
# Reach from the shoulder at which a tilted tool can pick a cube off the table. Nearer, the gripper
# meets the arm itself (measured on the simulated arm). Tilt in degrees, least reach in metres.
REACH_TILTS, REACH_LEAST, REACH_MOST = (16, 20, 24, 26, 30, 33, 36), (.155, .18, .19, .19, .205, .22, .23), .258
SQUARE = np.deg2rad(6)     # closing jaws turn a cube this far by themselves
STEP_M, SLOW_M = 0.005, 0.0015
JOINT_STEP = 3.0
LAG, GAIN, LIMIT, SPEED = 4, 0.15, 6.0, 1.0   # tracking correction, in control steps and degrees
TOWER_M, ROOM_M = 0.080, 0.056   # least distance of a cube set aside from the tower and other cubes
LEAN_M = 0.003             # most a cube may be set off the one below to straighten the stack
SEEDS = [np.array(q, float) for q in ([0, 0, 0, 60, 0], [0, 0, 0, 60, 90], [0, 0, 0, 60, -90],
                                     [0, -40, 40, 60, 90], [0, -40, 40, 60, -90], [0, 40, -40, 60, 90])]


class Failed(Exception):
    pass


def home_kinematics(sim):
    """Arm model from the station calibration (base pose, joint offsets and limits)."""
    offset = np.array(sim.cfg["joint_delta_deg"], float)
    return ArmKinematics(sim.arm.root_pose, np.rad2deg(sim.bounds[:5]) - offset[:, None],
                         [j.name for j in sim.joints][:5], offset_deg=offset)


class HomeCopyPolicy:
    def __init__(self, kin, trace=None, wrist_mount=None):
        self.kin, self.phone, self.wrist = kin, Phone(), Wrist(kin, wrist_mount)
        self.trace = trace or (lambda label: None)
        self.sideways = {flip: self._sideways(flip) for flip in (1, -1)}
        self.log, self.report, self.done = [], None, False
        self.run = None
        self.bad = []   # grasps that failed: place, tilt, jaw yaw

    # ---- one command per call -------------------------------------------------------------------
    def act(self, observation):
        self.obs = observation
        if self.run is None:
            self.q = np.array(observation["state"][:5], float)
            self.jaw = float(observation["state"][5])
            self.fix, self.past, self.frozen = np.zeros(5), [self.q.copy()], False
            self.run = self._episode()
        if not self.done:
            try:
                next(self.run)
            except StopIteration:
                self.done = True
        self._track()
        return np.r_[self.q + self.fix, self.jaw]

    def _track(self):
        """Add up the standing error between plan and reading, as gravity and the drives leave one."""
        self.past.append(self.q.copy())
        self.past = self.past[-(LAG + 1):]
        moving = np.max(np.abs(self.past[-1] - self.past[0])) / LAG
        if not self.frozen and moving < SPEED and len(self.past) > LAG:
            self.fix = np.clip(self.fix + GAIN * (self.past[0] - self.obs["state"][:5]), -LIMIT, LIMIT)

    # ---- motions ----------------------------------------------------------------------------------
    def wait(self, steps):
        for _ in range(steps):
            yield

    def settle(self, limit=20, tolerance=0.4):
        for step in range(limit):
            yield
            if step >= LAG and np.max(np.abs(self.q - self.obs["state"][:5])) < tolerance:
                return

    def jaws(self, percent, steps):
        self.jaw = percent
        yield from self.wait(steps)

    def joints(self, goal, step=JOINT_STEP):
        start, goal = self.q.copy(), np.asarray(goal, float)
        steps = max(1, int(np.ceil(1.5 * np.max(np.abs(goal - start)) / step)))
        for i in range(1, steps + 1):
            s = i / steps
            self.q = start + (goal - start) * s * s * (3 - 2 * s)
            yield

    def fold(self, pan=None):
        """Draw the arm in at its present pan, then turn. Never sweeps through the tower."""
        here = self.q[0]
        yield from self.joints(np.r_[here, FOLD[1:4], self.q[4]])
        yield from self.joints(np.r_[here if pan is None else pan, FOLD[1:]], step=4.0)

    def follow(self, joints):
        for q in joints:
            self.q = q
            yield

    # ---- planning ---------------------------------------------------------------------------------
    def heading(self, xy):
        return np.arctan2(xy[1] - self.kin.pan_xy[1], xy[0] - self.kin.pan_xy[0])

    def radius(self, xy):
        return float(np.linalg.norm(np.asarray(xy) - self.kin.pan_xy))

    def _sideways(self, flip):
        """How far the grasp centre lies to the left of the arm's plane with the jaws across it."""
        joints = np.array([0, 0, 0, 0, flip * 90.0]) - self.kin.offset_deg
        across = self.kin._matrix(joints)[:3, 0]
        if across[1] * flip < 0:
            joints[4] -= flip * 180.0
        base_yaw = np.arctan2(self.kin.root[1, 0], self.kin.root[0, 0])
        plane = base_yaw - np.radians(joints[0] + self.kin.offset_deg[0])
        return float((self.kin.grasp_center(joints)[:2] - self.kin.pan_xy) @ [-np.sin(plane), np.cos(plane)])

    def square_yaw(self, xy, flip):
        """The only jaw yaw at which a tilted tool reaches ``xy``: across the arm's plane, which passes
        a little beside the point because the grasp centre lies off it."""
        return wrap(self.heading(xy) + flip * np.pi / 2 - np.arcsin(self.sideways[flip] / self.radius(xy)))

    def _pose(self, p):
        """p: reach, heading, height, jaw yaw relative to the heading, tilt."""
        r, h, z, rel, tilt = p
        if tilt:
            flip = 1 if rel > 0 else -1
            rel = flip * np.pi / 2 - np.arcsin(self.sideways[flip] / r)
        xy = self.kin.pan_xy + r * np.array([np.cos(h), np.sin(h)])
        return grasp_frame([*xy, z], wrap(h + rel), tilt)

    def polar(self, point, yaw, tilt):
        h = self.heading(point)
        return np.array([np.hypot(*(np.asarray(point[:2]) - self.kin.pan_xy)), h, point[2], wrap(yaw - h), tilt])

    def reach(self, p, seed=None):
        """Joints for a pose: near ``seed`` if given, else the solution nearest to the present joints."""
        if seed is not None:
            return self.kin.ik(self._pose(p), seed)
        pan = -np.degrees(p[1])
        found = []
        for base in SEEDS:
            q = self.kin.ik(self._pose(p), np.r_[pan, base[1:]])
            if q is not None:
                found.append(q)
        return min(found, key=lambda q: np.max(np.abs(q - self.q))) if found else None

    def path(self, q, points, step=STEP_M):
        """Joint path through polar poses, or None. The first point is where ``q`` stands."""
        out = []
        for a, b in zip(points, points[1:]):
            d = b - a
            d[3] = wrap(d[3])
            length = max(np.linalg.norm([d[0], d[1] * max(a[0], b[0]), d[2]]), .04 * abs(d[3] + d[1]), .06 * abs(d[4]))
            steps = max(1, int(np.ceil(1.3 * length / step)))
            for i in range(1, steps + 1):
                s = i / steps
                nxt = self.reach(a + d * s * s * (3 - 2 * s), q)
                if nxt is None or np.max(np.abs(nxt - q)) > 12:
                    return None
                q = nxt
                out.append(q)
        return out

    def hover(self, point, yaw, tilt, height=HOVER_M):
        """The polar pose ``height`` back along the fingers."""
        return self.polar(np.asarray(point) - down_rotation(yaw, tilt)[:, 2] * height, yaw, tilt)

    def plan_move(self, cube, yaws, goals, tilt, *, inward=0.):
        """Pick ``cube`` at one of ``yaws`` and bring it to one of ``goals`` (xy, jaw yaw, seat height,
        swing). ``swing`` is how far to the side to arrive over the goal, None to stay low.
        Returns joint paths, or None when no combination is reachable."""
        start = np.r_[cube.xy, CUBE / 2 + GRASP_DZ]
        best = None
        for yaw in yaws:
            if any(np.linalg.norm(xy - cube.xy) < .006 and abs(t - tilt) < .02 and abs(wrap(y - yaw)) < .3
                   for xy, t, y in self.bad):
                continue
            here = self.polar(start, yaw, tilt)
            # For a distant vertical pick, approach along the reverse lift route.
            # Keep the last 10 mm straight so the fingers never sweep into the cube.
            via = [here + [0, 0, .010, 0, 0]] if inward else []
            for lift in ((CARRY_M - start[2],) if inward else (HOVER_M, .035, .025)):
                over = self.hover(start, yaw, tilt, lift)
                over[0] -= inward
                first = self.reach(over)
                if first is not None:
                    break
            else:
                continue
            down = self.path(first, [over, *via, here], .003)
            if down is None:
                continue
            for xy, goal_yaw, seat, swing in goals:
                end = np.r_[xy, seat + GRASP_DZ]
                goal = self.polar(end, goal_yaw, tilt)
                if swing is not None:
                    turn = np.sign(wrap(here[1] - goal[1])) or 1.0
                    high = goal + [0, 0, ABOVE_M, 0, 0]
                    over_site = high.copy(); over_site[2] = max(high[2], CARRY_M)   # above loose cubes
                    near = over_site + [0, turn * swing, 0, 0, 0]
                    rise = here.copy(); rise[2] = CARRY_M
                    rise[0] -= inward
                    stops = [here, *via, rise, near, over_site] + ([high] if over_site[2] > high[2] else [])
                else:
                    rise = here.copy(); rise[2] = start[2] + .012
                    stops = [here, rise, goal + [0, 0, .012, 0, 0]]
                carry = self.path(down[-1], stops)
                if carry is None:
                    continue
                last = self.path(carry[-1], [stops[-1], goal], SLOW_M)
                if last is None:
                    continue
                cost = np.max(np.abs(first - np.r_[self.q[0], FOLD[1:]])) + len(carry)
                if best is None or cost < best["cost"]:
                    best = dict(cost=cost, first=first, down=down, carry=carry, yaw=yaw, tilt=tilt,
                                goal=np.r_[xy, seat], goal_yaw=goal_yaw, cube=cube)
        return best

    # ---- skills -----------------------------------------------------------------------------------
    def centre(self):
        return self.kin.grasp_center(self.q)

    def held_at(self):
        """Where the held cube is, from the measured joints."""
        joints = self.obs["state"][:5]
        return self.kin.grasp_center(joints) + self.kin._matrix(joints)[:3, :3] @ HELD

    def line(self, goal, step=SLOW_M):
        """Straight move of the grasp centre with the tool's present direction."""
        start = self.centre()
        a, b = self.polar(start, self.yaw, self.tilt), self.polar(goal, self.yaw, self.tilt)
        if self.tilt:
            b[3] = a[3]
        joints = self.path(self.q, [a, b], step)
        if joints is None:
            raise Failed(f"line to {np.round(1000 * np.asarray(goal))}")
        yield from self.follow(joints)

    def holding(self):
        return self.obs["state"][5] > HELD_PCT

    def carry_out(self, plan):
        """Pick up and set down as planned. Returns False if the cube was not grasped."""
        cube, self.tilt, self.yaw = plan["cube"], plan["tilt"], plan["yaw"]
        yield from self.fold(-np.degrees(self.heading(cube.xy)))
        yield from self.jaws(OPEN, 2)
        yield from self.joints(plan["first"])
        yield from self.settle()
        yield from self.follow(plan["down"])
        yield from self.settle()
        self.trace("before grasp")
        yield from self.jaws(0.0, 12)
        self.trace("grasped")
        for _ in range(REGRIP):
            if not SKEW_PCT < self.obs["state"][5] < OPEN - 5:
                break
            # Held by its corners, it would twist on release. Each squeeze turns it closer to the jaws.
            yield from self.jaws(OPEN - 8, 8)
            yield from self.jaws(0.0, 12)
            self.trace("regripped")
        if not self.holding():
            self.log.append(f"missed {cube.colour}")
            yield from self.jaws(OPEN, 8)
            yield from self.back_off()
            return False
        yield from self.follow(plan["carry"])
        self.yaw = plan["goal_yaw"]
        yield from self.wait(4)
        yield from self.settle()
        if not self.holding():
            self.log.append(f"dropped {cube.colour}")
            yield from self.back_off()
            return False
        return (yield from self.deposit(plan))

    def check_descent(self):
        """Optional station check after centring, before lowering the cube."""

    def deposit(self, plan):
        goal = plan["goal"]
        for _ in range(3):
            error = goal[:2] - self.held_at()[:2]
            if np.linalg.norm(error) < .001:
                break
            yield from self.line(self.centre() + [*error, 0])
            yield from self.settle(12)
        self.check_descent()
        offset = self.centre() - self.held_at()
        yield from self.line(goal + [0, 0, DROP_M] + offset)
        yield from self.settle(12)
        yield from self.release()
        return True

    def release(self):
        self.trace("placed")
        self.frozen = True
        yield from self.jaws(OPEN, 14)
        self.trace("opened")
        # The fixed jaw still touches the cube: centre the open jaws on it before leaving.
        yield from self.line(self.centre() + down_rotation(self.yaw, self.tilt)[:, 0] * HELD[0])
        yield from self.wait(4)
        self.trace("freed")
        self.frozen = False
        yield from self.back_off()

    def back_off(self):
        """Leave along the fingers."""
        here = self.centre()
        axis = down_rotation(self.yaw, self.tilt)[:, 2]
        for back in (.045, .035, .025, .015):
            try:
                yield from self.line(here - axis * back, .003)
                break
            except Failed:
                continue

    # ---- the task ---------------------------------------------------------------------------------
    def look(self):
        """Fold the arm out of the phone's view and return the image."""
        yield from self.fold(SIDE_DEG if self.q[0] >= 0 else -SIDE_DEG)
        yield from self.settle(12)
        return self.obs["phone"]

    def read_reference(self):
        for shift in (0, 2, -2, 4):
            yield from self.jaws(READ_OPEN, 1)
            yield from self.joints(READ_TALL + [shift, 0, 0, 0, 0])
            yield from self.settle(25)
            report = self.wrist.read(self.obs["wrist"], self.obs["state"][:5])
            if not report["uncertain"]:
                return report
            self.log.append(f"unsure of {report['columns']}")
        return report

    def _episode(self):
        yield from self.fold()
        self.report = yield from self.read_reference()
        if self.report["uncertain"]:
            self.log.append("could not read the reference")
            return
        tower = self.report["columns"][0]
        self.log.append("read " + " ".join(tower))
        stack = []
        for _ in range(4 * len(tower)):
            image = yield from self.look()
            stack = self.standing(image, tower, stack)
            if len(stack) == len(tower):
                self.log.append("built")
                return
            try:
                yield from self.add(image, tower, stack)
            except Failed as error:
                self.log.append(f"failed: {error}")
                yield from self.back_off()

    def standing(self, image, tower, stack):
        """The part of the copy that stands, from the top down as only the top is in full view."""
        for level in range(min(len(stack) + 1, len(tower)), 0, -1):
            under = stack[:level - 1]
            if len(under) < level - 1:
                continue
            top = self.phone.on_copy(image, tower[level - 1], level - 1, under)
            if top is not None:
                if level != len(stack):
                    base = under[0].xy if under else SPOT
                    self.log.append(f"level {level} {top.colour} off by {1000 * np.linalg.norm(top.xy - base):.1f} mm")
                return under + [top]
        if stack:
            self.log.append("the copy fell")
        return []

    def add(self, image, tower, stack):
        """Bring the next cube, turning it first when it needs a tilted tool."""
        level, colour = len(stack), tower[len(stack)]
        loose = self.phone.loose(image)
        self.loose = loose
        cubes = [c for c in loose if c.colour == colour]
        if not cubes:
            raise Failed(f"no loose {colour} cube in view")
        aim = SPOT if not stack else stack[-1].xy + self._lean(stack)
        seat = (level + .5) * CUBE
        plans = [p for c in cubes for p in [self.plan_place(c, aim, seat, level)] if p]
        if plans:
            plan = min(plans, key=lambda p: p["cost"])
            self.log.append(f"{colour} to level {level + 1}, tilt {abs(np.degrees(plan['tilt'])):.0f}")
            if not (yield from self.carry_out(plan)):
                self.bad.append((plan["cube"].xy, plan["tilt"], plan["yaw"]))
            return
        if level < TILT_FROM:
            raise Failed(f"no way to bring {colour} to level {level + 1}")
        turns = [p for c in cubes for p in [self.plan_turn(c, aim, seat, level, [o for o in loose if o is not c])] if p]
        if not turns:
            raise Failed(f"no way to turn {colour}")
        self.log.append(f"turning {colour}")
        plan = min(turns, key=lambda p: p["cost"])
        if not (yield from self.carry_out(plan)):
            self.bad.append((plan["cube"].xy, plan["tilt"], plan["yaw"]))

    def _lean(self, stack):
        lean = stack[0].xy - stack[-1].xy
        return lean * min(1.0, LEAN_M / max(np.linalg.norm(lean), 1e-9))

    def plan_place(self, cube, aim, seat, level):
        if level < TILT_FROM:
            faces = [wrap(cube.yaw + k * np.pi / 2) for k in range(4)]
            goals = [(aim, y, seat, SWING) for y in (np.pi / 2, -np.pi / 2)]
            return self.plan_move(cube, faces, goals, 0.0)
        for degrees in TILTS[level]:
            if not np.interp(degrees, REACH_TILTS, REACH_LEAST) <= self.radius(cube.xy) <= REACH_MOST:
                continue
            for flip in (1, -1):
                tilt = -flip * np.deg2rad(degrees)
                yaw = self.square_yaw(cube.xy, flip)
                if abs((yaw - cube.yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4) > SQUARE:
                    continue
                goal_yaw = self.square_yaw(aim, flip)
                plan = self.plan_move(cube, [yaw], [(aim, goal_yaw, seat, SWING)], tilt)
                if plan:
                    return plan
        return None

    def staging_clear(self, xy):
        return True

    def plan_turn(self, cube, aim, seat, level, others):
        """Set the cube down facing the shoulder, at the nearest free point where the tilted pick works."""
        faces = [wrap(cube.yaw + k * np.pi / 2) for k in range(4)]
        points = [cube.xy] + sorted(
            (np.array([x, y]) for x in np.arange(.13, .27, .015) for y in np.arange(-.225, .226, .015)),
            key=lambda p: np.linalg.norm(p - cube.xy))
        least = np.interp(TILTS[level][0], REACH_TILTS, REACH_LEAST) + .004
        tried = 0
        for xy in points:
            if not least <= self.radius(xy) <= REACH_MOST - .004:
                continue
            if not self.staging_clear(xy):
                continue
            if xy[1] * cube.xy[1] < 0:   # carrying it across would pass between the two towers
                continue
            if (np.linalg.norm(xy - SPOT) < TOWER_M or any(np.linalg.norm(xy - o.xy) < ROOM_M for o in others)):
                continue
            h = next((y for y in (self.square_yaw(xy, 1), self.square_yaw(xy, -1))
                      if self.plan_place(Seen(cube.colour, xy, y, 1.0), aim, seat, level)), None)
            if h is None:
                continue
            # No swing: with a spot further out than the cube it would sweep in between the towers.
            swing = 0.0 if np.linalg.norm(xy - cube.xy) > .02 else None
            goals = [(xy, wrap(h + k * np.pi / 2), CUBE / 2, swing) for k in range(4)]
            plan = self.plan_move(cube, faces, goals, 0.0)
            if plan:
                return plan
            tried += 1
            if tried >= 4:
                break
        return None


HELD_PCT = 8.0
SKEW_PCT, REGRIP = 16.9, 3   # a squarely held cube reads about 16.5 %
