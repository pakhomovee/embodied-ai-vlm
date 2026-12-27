"""Home Copy with measurement-based stage transitions for the home follower.

This is still Luca's camera-only tower planner. Stage completion is inferred from
encoder feedback, gripper width and the two RGB streams. No scoring API is used.
"""
from collections import Counter
from copy import copy

import numpy as np

from ...simulator.home_copy import PILOT

from .home_copy import (FOLD, GRASP_DZ, LAG, OPEN, READ_OPEN, ROOM_M, TOWER_M,
                        Failed, HomeCopyPolicy)
from .home_station import StationPhone, StationWrist, rgb_view
from .home_vision import CUBE, REFERENCE, SPOT
from .kinematics import down_rotation

# Degree limits shared with the home console (arm-ta-interface/scripted_policy/real.py).
LOW = np.array([-109., -99., -96., -94., -156.])
HIGH = np.array([109., 99., 96., 94., 162.])
LEAD_DEG = 7.9
SCAN = np.array([-11.2, -97., 95., 19.74, -90.])
MAX_AGE = .20
SURVEY = np.array([78., -55., 25., 50., -90.])


class LostGrip(Exception):
    """Interrupt the current path before carrying an empty gripper any farther."""


class StopMotion(RuntimeError):
    """A latched stop. The operator must reset the episode before any further motion."""


def clear_mount(xy, yaw, tilt, tower_xy, height):
    """Test the wrist housing at a low pick/turn against a vertical tower of unknown yaw.

    Bounds in the grasp frame come from the SO-101 gripper-link collision mesh. Inflate
    by the block's half diagonal and a small pose margin. Sample the tower centreline
    at 5 mm intervals so a tilted housing is checked along its full height.
    """
    if height <= 0 or np.linalg.norm(xy - tower_xy) > .18:
        return True
    delta = np.r_[tower_xy - xy, -CUBE / 2 - GRASP_DZ]
    points = delta + np.arange(0, height + .005, .005)[:, None] * [0, 0, 1]
    local = points @ down_rotation(yaw, tilt)
    near = np.clip(local, [-.012, -.024, -.110], [.054, .090, -.055])
    return np.min(np.linalg.norm(local - near, axis=1)) > CUBE / np.sqrt(2) + .006


class RobustHomeCopyPolicy(HomeCopyPolicy):
    def __init__(self, kin, trace=None, wrist_mount=None, *, layout=PILOT, step_deg=2.25):
        # Constrain IK before searching, so we can try an alternative yaw at a joint limit.
        kin = copy(kin)
        kin.limits = kin.limits.copy()
        kin.limits[:, 0] = np.maximum(kin.limits[:, 0], LOW + .1)
        kin.limits[:, 1] = np.minimum(kin.limits[:, 1], HIGH - .1)
        super().__init__(kin, trace, wrist_mount)
        self.phone, self.wrist = StationPhone(layout), StationWrist(kin, wrist_mount)
        if not .1 <= step_deg <= 2.25:
            raise ValueError("Expected a step between 0.1 and 2.25 degrees")
        self.step_deg = step_deg
        self.last = self.pending = self.fault = None
        self.holds = self.waiting = 0
        self.exposures = {}
        self.stack = []
        self.loose = []
        self.rescans = 0
        self.phase = "start"
        self.low, self.high = self.kin.limits.T

    def constrain_travel(self, half_spans):
        """Plan inside live encoder travel, before trying a grasp or a camera pose."""
        spans = np.asarray(half_spans, float)
        if spans.shape != (5,) or not np.isfinite(spans).all() or (spans <= 0).any():
            raise StopMotion("invalid follower span")
        self.low[:] = np.maximum(self.low, -spans + .1)
        self.high[:] = np.minimum(self.high, spans - .1)
        poses = np.stack([SCAN, SURVEY, SURVEY * [-1, 1, 1, 1, 1]])
        if (poses < self.low).any() or (poses > self.high).any():
            raise StopMotion("camera poses outside calibrated encoder travel")

    def act(self, observation):
        """Issue one bounded command. Freeze the generator while catching up to a waypoint."""
        if self.fault:
            raise StopMotion(self.fault)
        try:
            return self._act(observation)
        except Exception as error:
            self.done = True
            self.fault = str(error) or type(error).__name__
            self.log.append(f"stop at {self.phase}: {error}")
            raise StopMotion(self.fault) from error

    def _act(self, observation):
        state = np.asarray(observation["state"], float)
        if state.shape != (6,) or not np.isfinite(state).all():
            raise StopMotion("invalid follower reading")
        measured = state[:5]
        if self.last is None:
            self.last = state.copy()
        if np.max(abs(self.last[:5] - measured)) > 8:
            raise StopMotion("previous command more than 8 degrees from follower")
        if not -3 <= state[5] <= 103:
            raise StopMotion("invalid jaw reading")
        if self.done:
            return self.last.copy()
        if self.pending is None:
            desired = super().act(observation)
            if not np.isfinite(desired).all() or not 0 <= desired[5] <= 100:
                raise StopMotion("invalid planned command")
            desired[:5] = np.clip(desired[:5], self.low, self.high)
            self.pending = desired
        self.obs = observation
        lower = np.maximum(self.last[:5] - self.step_deg, np.maximum(self.low, measured - LEAD_DEG))
        upper = np.minimum(self.last[:5] + self.step_deg, np.minimum(self.high, measured + LEAD_DEG))
        if (lower > upper).any():
            raise StopMotion("no valid follower command")
        self.last = self.pending.copy()
        self.last[:5] = np.clip(self.pending[:5], lower, upper)
        if np.max(abs(self.pending[:5] - self.last[:5])) < 1e-6:
            self.pending, self.waiting = None, 0
        else:
            self.waiting += 1
            self.holds += 1
            if self.waiting >= 30:
                raise StopMotion("follower stalled")
        return self.last.copy()

    def _track(self):
        super()._track()
        # Prevent an integral correction from winding up against the real joint limits.
        self.fix = np.clip(self.fix, self.low - self.q, self.high - self.q)

    def joints(self, goal, step=3.):
        start, goal = self.q.copy(), np.asarray(goal, float)
        if (goal < self.low).any() or (goal > self.high).any():
            raise StopMotion("waypoint outside follower range")
        # Short acceleration ramps leave the middle of a long pan at constant speed.
        n = max(1, int(np.ceil(np.max(abs(goal - start)) / min(step, self.step_deg))))
        ramp = min(4, n)
        weights = np.convolve(np.ones(n), np.ones(ramp))
        for fraction in np.cumsum(weights) / weights.sum():
            self.q = start + fraction * (goal - start)
            yield

    def fold(self, pan=None):
        # Some hardware calibrations leave less travel at the shoulder than PILOT.
        folded = FOLD.copy()
        folded[1] = max(folded[1], self.low[1] + .5)
        folded[0] = self.q[0] if pan is None else pan
        yield from self.joints(folded)

    def settle(self, limit=20, tolerance=.4):
        """Aim for a precise reading first. A small, stable residual can be acceptable."""
        recent = []
        for i in range(limit + 15):
            yield
            angles = np.array(self.obs["state"][:5])
            recent = (recent + [angles])[-3:]
            residual = np.max(abs(self.q - angles))
            stable = len(recent) == 3 and np.ptp(recent, axis=0).max() < .45
            if i >= LAG and stable and residual < tolerance:
                return
            if (self.phase == "placement" and stable and i >= 7 and residual < .75
                    and np.linalg.norm(self.kin.grasp_center(angles) - self.centre()) < .002):
                return
            if i + 1 >= limit:
                if stable:
                    break
                if i + 1 == limit:
                    self.log.append(f"{self.phase} waiting for motion to settle")
        if not stable:
            raise StopMotion("follower still moving after settle")
        if self.phase in ("reference", "survey"):
            if residual > 3.:
                raise StopMotion("unsettled camera")
        else:
            error = self.kin.grasp_center(angles) - self.centre()
            limit_deg = 2.5 if self.phase == "grasp" else 4.5
            if residual > limit_deg or np.linalg.norm(error) > .008:
                raise StopMotion("tool too far from planned pose")
        self.log.append(f"{self.phase} stable at {residual:.1f} deg")

    def jaws(self, percent, steps):
        # Opening a loaded jaw abruptly can also flick the cube.
        while abs(percent - self.jaw) > 3.:
            self.jaw += np.clip(percent - self.jaw, -3., 3.)
            yield
        self.jaw = percent
        # A clear opening can overlap the initial approach. Check again before descent.
        if steps <= 2:
            yield from self.wait(steps)
            return
        recent = []
        for i in range(max(steps, 42)):
            yield
            width = float(self.obs["state"][5])
            recent = (recent + [width])[-5:]
            if i >= 6 and np.ptp(recent) <= .35 and (percent == 0 or width >= percent - 4):
                return
        raise StopMotion("jaw did not settle")

    def holding(self):
        # Require resistance as well as a plausible aperture. An empty jaw
        # following a partial close would otherwise count as a good grip.
        width = self.obs["state"][5]
        return 10. <= width <= 22. and width - self.jaw >= 1.8

    def soft_close(self, compensate=False):
        """Slow down before contact and test for a stall under a small position load."""
        # Only one finger moves. Bring the fixed finger partway towards
        # the cube as the gap shrinks, instead of shoving it 11 mm across the table.
        start = self.q.copy()
        delta = np.zeros(5)
        if compensate:
            axis = down_rotation(self.yaw, self.tilt)[:, 0]
            goal = self.polar(self.centre() - .0105 * axis, self.yaw, self.tilt)
            shifted = self.reach(goal, start)
            if shifted is not None and np.max(abs(shifted - start)) < 7:
                delta = shifted - start
        for target in (12., 9., 6.):
            while self.jaw > target:
                self.jaw = max(target, self.jaw - (2. if self.jaw > 26. else 1.3))
                self.q = start + delta * np.clip((30. - self.jaw) / 12., 0., 1.)
                yield
            recent = []
            for _ in range(15):
                yield
                recent = (recent + [float(self.obs["state"][5])])[-4:]
                if len(recent) == 4 and np.ptp(recent) <= .35:
                    break
            else:
                raise StopMotion("jaw still moving under light grip")
            if recent[-1] - self.jaw >= 2.2:
                return
            if recent[-1] < 10:
                return

    def frame(self, camera):
        """A new exposure after motion. Older direct simulators can supply synchronous RGB."""
        settled = self.obs.get("t")
        for _ in range(30):
            yield
            try:
                image = self.obs[camera]
            except KeyError:
                continue
            stamp = self.obs.get(camera + "_t")
            if camera + "_t" in self.obs:
                now = self.obs.get("t")
                if (stamp is None or now is None or not 0 <= now - stamp <= MAX_AGE
                        or (settled is not None and stamp < settled)
                        or stamp <= self.exposures.get(camera, -np.inf)):
                    continue
                self.exposures[camera] = stamp
            if camera == "phone":
                view = self.phone.registered_view(image)
            else:
                view = rgb_view(image, ((640, 480),))
            if view is not None:
                return view
        raise StopMotion(f"missing, stale or unregistered {camera} frames")

    def read_reference(self):
        self.phase = "reference"
        yield from self.jaws(READ_OPEN, 1)
        votes = Counter()
        for shift in (0, 2, -2, 4, -4):
            yield from self.joints(SCAN + [shift, 0, 0, 0, 0])
            yield from self.settle(25)
            image = yield from self.frame("wrist")
            report = self.wrist.read(image, self.obs["state"][:5])
            tower = tuple(report["columns"][0])
            if report["uncertain"] or not tower or max(Counter(tower).values()) > 2:
                self.log.append(f"unsure of {tower}")
                continue
            votes[tower] += 1
            if votes[tower] >= 2:
                return report
        raise StopMotion("could not confirm tower from two views")

    def look(self):
        self.phase = "survey"
        # Retract vertically before panning across the workbench. The intermediate
        # posture keeps the tool above the tallest tower while shortening the swing.
        survey = SURVEY.copy()
        if self.rescans:
            # A few more degrees may clear a marker or cube behind the arm.
            survey[0] += 4 * min(self.rescans, 2)
        survey[0] *= 1 if self.q[0] >= 0 else -1
        corner = np.r_[self.q[0], survey[1:4], self.q[4]]
        # Start the pan only after lifting clear of the tallest tower.
        blend = min(18., abs(survey[0] - self.q[0]))
        high = corner + np.clip(self.q - corner, -blend, blend)
        if blend and self.kin.grasp_center(high)[2] > .225:
            yield from self.joints(high)
            yield from self.joints(corner + np.clip(survey - corner, -blend, blend))
        else:
            yield from self.joints(corner)
        yield from self.joints(survey)
        yield from self.settle(20)
        return (yield from self.frame("phone"))

    def staging_clear(self, xy):
        # Keep temporary placements clear of the black registration squares.
        return np.min(np.linalg.norm(self.phone.xy / 1000 - xy, axis=1)) > .045

    def plan_move(self, cube, yaws, goals, tilt):
        base = self.stack[-1].xy if self.stack else SPOT
        reference_height = CUBE * len(self.report["columns"][0])

        def clear(xy, yaw):
            return (clear_mount(xy, yaw, tilt, base, CUBE * len(self.stack))
                    and clear_mount(xy, yaw, tilt, REFERENCE, reference_height))

        yaws = [y for y in yaws if clear(cube.xy, y)]
        goals = [g for g in goals if g[2] > CUBE or clear(g[0], g[1])]
        if not yaws or not goals:
            return None
        plan = super().plan_move(cube, yaws, goals, tilt)
        radius = self.radius(cube.xy)
        if plan or tilt or radius < .25 or not any(o is cube for o in self.loose):
            return plan

        # Evgenii's far Stack lift, expressed radially about this arm's calibrated
        # shoulder. Only use a clear corridor, with both paths solved before closing.
        inward = min(.050, radius - .235)
        end = cube.xy + (self.kin.pan_xy - cube.xy) * (inward / radius)
        corridor = np.linspace(cube.xy, end, 12)
        if any(np.min(np.linalg.norm(corridor - xy, axis=1)) < TOWER_M for xy in (base, REFERENCE)):
            return None
        if any(np.min(np.linalg.norm(corridor - o.xy, axis=1)) < ROOM_M for o in self.loose if o is not cube):
            return None
        yaws = [y for y in yaws if all(clear(xy, y) for xy in corridor)]
        goals = [g for g in goals if g[3] is not None]
        if yaws and goals:
            return super().plan_move(cube, yaws, goals, tilt, inward=inward)
        return None

    def carry_out(self, plan):
        self.phase = "approach"
        cube, self.tilt, self.yaw = plan["cube"], plan["tilt"], plan["yaw"]
        if self.jaw != OPEN:
            yield from self.jaws(OPEN, 2)
        first = plan["first"]
        # Turn the wrist while panning, with the hand clear of the cubes.
        pan = first[0]
        roll = self.q[4] + np.clip(first[4] - self.q[4], -abs(pan - self.q[0]), abs(pan - self.q[0]))
        # Round the corner between the high pan and approach, only while
        # the fingers remain above both towers. Finish the descent at fixed pan.
        corner = np.r_[pan, self.q[1:4], roll]
        blend = min(18., abs(pan - self.q[0]))
        midway = corner + np.clip(first - corner, -blend, blend)
        if blend > 0 and self.kin.grasp_center(midway)[2] > .225:
            start = corner.copy()
            start[0] += np.sign(self.q[0] - pan) * blend
            start[4] = np.clip(self.q[4], roll - blend, roll + blend)
            yield from self.joints(start)
            yield from self.joints(midway)
        else:
            yield from self.joints(corner)
        yield from self.joints(first)
        yield from self.settle()
        if self.obs["state"][5] < OPEN - 5:
            yield from self.jaws(OPEN, 8)
        self.phase = "grasp"
        yield from self.follow(plan["down"])
        yield from self.settle()
        self.trace("before grasp")
        grasp_q = self.q.copy()
        yield from self.soft_close(compensate=True)
        self.trace("grasped")
        for _ in range(2):
            if not 19. < self.obs["state"][5] < OPEN - 5:
                break
            yield from self.jaws(OPEN - 8, 8)
            yield from self.soft_close()
            self.trace("regripped")
        if not self.holding():
            self.log.append(f"missed {cube.colour}")
            yield from self.jaws(OPEN, 8)
            yield from self.joints(grasp_q, step=1.)
            yield from self.follow(list(reversed(plan["down"])) + [plan["first"]])
            return False
        # Blend back onto the planned path as the block leaves the table.
        shift = self.q - grasp_q
        plan = dict(plan, carry=[q + shift * max(0., 1. - (i + 1) / 10.)
                                 for i, q in enumerate(plan["carry"])])
        self.phase = "transfer"
        try:
            return (yield from self.transfer(plan))
        except LostGrip:
            self.log.append(f"dropped {cube.colour}, withdrawing to rescan")
            self.phase = "withdrawal"
            yield from self.withdraw_arm()
            return False

    def check_load(self):
        # Let the jaw finish closing while stationary. A transient bad reading
        # may resolve to a stable grip or a clearly empty jaw.
        self.log.append("checking load")
        yield from self.settle()
        yield from self.soft_close()
        if self.obs["state"][5] < 10 and self.obs["state"][5] - self.jaw < 2.2:
            raise LostGrip
        if not self.holding():
            raise StopMotion("uncertain load after a slip")

    def transfer(self, plan):
        lost = 0
        for waypoint in plan["carry"]:
            self.q = waypoint
            yield
            lost = 0 if self.holding() else lost + 1
            if lost >= 3:
                yield from self.check_load()
                lost = 0
        self.yaw = plan["goal_yaw"]
        yield from self.wait(4)
        yield from self.settle()
        self.phase = "placement"
        if not self.holding():
            yield from self.check_load()
        self.destination = plan["goal"]
        return (yield from self.deposit(plan))

    def release(self):
        if not self.holding():
            yield from self.check_load()
        delta = self.held_at() - self.destination
        for _ in range(2):
            if np.linalg.norm(delta[:2]) <= .005 and -.003 <= delta[2] <= .008:
                break
            # Only correct a small residual when safely above the support.
            if np.linalg.norm(delta[:2]) > .009 or not 0 <= delta[2] <= .012:
                raise StopMotion("placement too far from its support")
            self.log.append("correcting placement before release")
            yield from self.line(self.centre() - delta + [0, 0, .002])
            yield from self.settle()
            if not self.holding():
                yield from self.check_load()
            delta = self.held_at() - self.destination
        if np.linalg.norm(delta[:2]) > .005 or not -.003 <= delta[2] <= .008:
            raise StopMotion("could not centre placement")
        self.phase = "release"
        yield from super().release()

    def back_off(self):
        before = self.centre()
        yield from super().back_off()
        if np.linalg.norm(self.centre() - before) >= .012:
            return
        yield from self.withdraw_arm()

    def withdraw_arm(self):
        before = self.centre()
        # Near the wrist limit a fixed orientation can prevent even a short
        # withdrawal. Keep both wrist joints still and lift with the arm.
        q, path = self.q.copy(), []
        axis = self.kin._matrix(q)[:3, 2]
        for i in range(1, 13):
            _, axes, origins = self.kin._frames(q)
            centre = self.kin.grasp_center(q)
            target = before - axis * (.002 * i)
            jac = np.cross(axes, centre - origins).T[:, :3]
            move = np.degrees(np.linalg.lstsq(jac, target - centre, rcond=None)[0])
            q[:3] += move
            if (np.max(abs(move)) > 2.5 or (q < self.low).any() or (q > self.high).any()
                    or np.linalg.norm(self.kin.grasp_center(q) - target) > .0005
                    or self.kin._matrix(q)[:3, 2] @ axis < .965):
                raise StopMotion("no clear withdrawal path")
            path.append(q.copy())
        self.log.append("withdrawing with wrist fixed")
        yield from self.follow(path)

    def _episode(self):
        yield from self.fold()
        self.report = yield from self.read_reference()
        tower = self.report["columns"][0]
        self.log.append("read " + " ".join(tower))
        for _ in range(4 * len(tower) + 2):
            image = yield from self.look()
            before = len(self.log)
            seen = self.standing(image, tower, self.stack)
            del self.log[before:]
            if self.stack or seen:
                # Do not stack on a single dubious view, or assume a tower vanished.
                image = yield from self.frame("phone")
                del self.log[before:]
                again = self.standing(image, tower, self.stack)
                if (len(seen) != len(again) or len(again) < len(self.stack)
                        or (seen and np.linalg.norm(seen[-1].xy - again[-1].xy) > .005)):
                    self.log.append("rechecking copy")
                    self.rescans += 1
                    if self.rescans >= 3:
                        raise StopMotion("cannot confirm the supporting tower")
                    continue
                seen = again
            self.stack = seen
            if len(seen) == len(tower):
                self.log.append("built")
                return
            try:
                yield from self.add(image, tower, seen)
                self.rescans = 0
            except Failed as error:
                # No IK plan while surveying is a perception/planning retry, not a retreat.
                if self.phase != "survey":
                    raise
                self.rescans += 1
                self.log.append(f"rescanning: {error}")
                if self.rescans == 2 and self.bad:
                    # If every yaw was ruled out, reconsider the oldest miss
                    # once, after a fresh localisation.
                    self.bad.pop(0)
                if self.rescans >= 4:
                    raise StopMotion("no feasible pick after rescanning") from error
        raise StopMotion("bounded retry budget exhausted")
