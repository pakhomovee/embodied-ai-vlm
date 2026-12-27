"""Scripted Lift, Stack and Sort controllers built from reusable skills.

The skills see the scene through a "world" (see ``world.py``):

- ``SimWorld`` reads simulator object poses. The course allows that for data collection
  and scoring, not for the deployable policy: use it to earn the collection criterion,
  validate the tasks and generate demonstrations for the image-based actor.
- ``CameraWorld`` uses only front-camera detections, joint state and station calibration,
  so the same skills form a deployable policy (see ``scripts/scripted_eval.py``).

Actions use the console units: five joint angles in degrees, then gripper opening in
percent. Each expert is a generator: call ``reset(world)`` once per episode, then
``act(observation)`` every step.
"""
import numpy as np

from so101.actuator.targets import JOINTS

from .kinematics import GRASP_OFFSET, ArmKinematics, down_rotation, grasp_frame, wrap
from .world import SimWorld, adapter

CUBE = 0.03
OPEN_PCT = 50.0       # about 1.5 cm clearance on each side of a 3 cm cube
CLOSED_PCT = 0.0      # saturate the 0.35 Nm drive for a firm hold
HOVER_M = 0.06        # grasp-centre clearance above the target before descending
LIFT_CENTRE_M = 0.088 # 7.3 cm underside clearance; a grasped cube can tilt ~20 degrees
MAX_LIFT_X = 0.26     # beyond this the top-down wrist cannot reach the lift height
SPEED_M = 0.006       # Cartesian step per 30 Hz action (18 cm/s); the adapter's slew limit caps joints
SLOW_M = 0.0015
JOINT_STEP_DEG = 3.0
TILTS = np.deg2rad([15, -15, 30, -30, 45, -45])  # fallback approach tilts about the jaw axis
EASE_STEPS = (5.0, 3.0, 8.0)  # grip targets below the measured opening, in %
PRESS_M = 0.002       # Stack: press red this far into green before release
RECENTRE_M = 0.003    # Stack: re-grasp and nudge red when it settles farther off centre
RECENTRE_MAX_M = 0.015  # Stack: a larger apparent error is treated as a misdetection
RELEASE_SHIFT_CAP_M = 0.006  # Stack: largest release shift to pre-compensate on a re-centre
RESEED_DEG = ([0, 0, 0, 60, 0], [0, 30, -30, 80, 0], [0, -30, 30, 60, 0], [0, 60, -60, 90, 0])
GRASP_DZ = 0.006      # grasp-centre height relative to the cube centre
# Where a held cube's centre sits relative to the grasp centre, in tool coordinates (m):
# mean of 108 simulated Stack carries (std about 1.5 mm per axis). Re-measure on hardware.
HELD_OFFSET = np.array([0.0040, -0.0003, 0.0022])


class Unreachable(RuntimeError):
    pass


class ScriptedExpert:
    task = None
    closed_pct = CLOSED_PCT

    def reset(self, world, rng=None, side="right"):
        """``world`` is a SimWorld or CameraWorld; an environment is wrapped in a SimWorld."""
        if not hasattr(world, "privileged"):
            world = SimWorld(world)
        self.world = world
        self.side = side
        self.rng = np.random.default_rng() if rng is None else rng
        self.kin = ArmKinematics(world.root(side), world.limits[side], JOINTS,
                                 offset_deg=world.offsets[side])
        # Issue every command through the shared BC adapter (bounds and per-step slew), so
        # recorded targets decode exactly from their float32 labels, as for operator demos.
        self.adapter = adapter()
        self.started_plan = False
        self.yaw = None
        self.tilt = 0.0
        self.log = []

    def _start(self):
        state = self.world.state(self.side)
        self.previous = np.asarray(state, dtype=np.float32)
        self.q = np.asarray(state[:5], dtype=float)
        self.grip = float(state[5])
        self.home = self.q.copy()
        self.plan = self._episode()
        self.started_plan = True

    def act(self, observation=None):
        if observation is not None:
            self.world.observe(observation)
        if not self.started_plan:
            self._start()
        try:
            return next(self.plan)
        except (StopIteration, Unreachable, LookupError) as exc:
            if not isinstance(exc, StopIteration):
                if getattr(self.world, "raise_on_failure", False):
                    raise
                self.log.append(f"{type(exc).__name__.lower()}: {exc}")
            self.plan = self._hold()
            return next(self.plan)

    def held(self, cube):
        """Best estimate of a held cube's centre: the simulator's, else from the measured joints.

        From the camera the gripper hides part of a held cube, which biased its centre by
        about 9 mm, so the deployable estimate uses kinematics: the measured tool pose plus
        the cube's calibrated position between the jaws (``HELD_OFFSET``).
        """
        seen = self.world.held_cube(cube)
        if seen is not None:
            return seen
        tool = self.kin._matrix(self.world.state(self.side)[:5])
        return tool[:3, 3] + tool[:3, :3] @ (GRASP_OFFSET + getattr(self.world, "held_offset", HELD_OFFSET))

    def measured_centre(self):
        """Grasp centre from the measured joints: includes the drives' tracking error."""
        return self.kin.grasp_center(self.world.state(self.side)[:5])

    # ----- primitives ---------------------------------------------------------------
    def _action(self):
        issued = self.adapter.demonstration(np.r_[self.q, self.grip], self.previous)
        # Track what was actually sent, so a slew-limited step is not integrated twice.
        self.q, self.grip = issued[:5].astype(float), float(issued[5])
        self.previous = issued
        return issued

    def _hold(self):
        while True:
            yield self._action()

    def wait(self, steps):
        for _ in range(steps):
            yield self._action()

    def settle_jaws(self, limit=40):
        """Wait until the measured jaw opening stops changing (the drive lags the command,
        and a jaw pushing a cube it will lose closes slowly at first)."""
        last, still = None, 0
        for _ in range(limit):
            yield self._action()
            now = float(self.world.state(self.side)[5])
            still = still + 1 if last is not None and abs(now - last) < 0.1 else 0
            last = now
            if still >= 5:
                return

    def gripper(self, target, steps):
        start = self.grip
        for i in range(1, steps + 1):
            self.grip = start + (target - start) * i / steps
            yield self._action()

    def joint_move(self, goal, step_deg=JOINT_STEP_DEG):
        start = self.q.copy()
        steps = max(1, int(np.ceil(np.max(abs(goal - start)) / step_deg)))
        for i in range(1, steps + 1):
            s = i / steps
            s = s * s * (3 - 2 * s)  # smoothstep: no velocity jump at either end
            self.q = start + (goal - start) * s
            yield self._action()

    def centre(self):
        return self.kin.grasp_center(self.q)

    def line(self, goal, step_m=SPEED_M, yaw=None, tilt=None, goal_q=None):
        """Move the grasp centre in a straight line, optionally levelling the tool's tilt."""
        yaw = self.yaw if yaw is None else yaw
        start_tilt = self.tilt
        end_tilt = start_tilt if tilt is None else tilt
        start = self.centre()
        goal = np.asarray(goal, dtype=float)
        steps = max(1, int(np.ceil(max(np.linalg.norm(goal - start) / step_m,
                                       abs(end_tilt - start_tilt) / np.deg2rad(2.5)))))
        for i in range(1, steps + 1):
            s = i / steps
            s = s * s * (3 - 2 * s)
            tilt_now = start_tilt + (end_tilt - start_tilt) * s
            frame = grasp_frame(start + (goal - start) * s, yaw, tilt_now)
            q = self.kin.ik(frame, self.q)
            if q is None:
                # The continuous solution ran into a joint stop (fitted offsets put the wrist
                # flex close to it). Switch to another reachable solution of the same pose.
                seeds = ([] if goal_q is None else [goal_q]) + list(RESEED_DEG)
                q = next((sol for seed in seeds for sol in [self.kin.ik(frame, np.asarray(seed, float))]
                          if sol is not None), None)
            if q is None and i < steps:
                continue   # skip an unreachable waypoint; the drive interpolates in joint space
            if q is None:
                raise Unreachable(f"line to {np.round(goal, 3)} at yaw {yaw:.2f}")
            self.q = q
            self.tilt = tilt_now
            yield self._action()

    # ----- planning helpers ---------------------------------------------------------
    def approach(self, yaw, tilt, distance):
        """Offset back along the tool axis, so tilted grasps are approached along the fingers."""
        return -down_rotation(yaw, tilt)[:, 2] * distance

    def choose_yaw(self, centre, avoid=None, then=None):
        """Pick a reachable grasp: vertical with the least wrist motion, else a tilted one.

        ``then``: grasp-centre points the same vertical grasp must also reach later (where
        the cube is set down). Yaws that cannot get there are skipped when another yaw can,
        so the carry does not end at a joint stop. Returns (yaw, tilt, hover joints, hover offset)."""
        best = None
        for yaw in self.candidate_yaws:
            if self.kin.ik(grasp_frame(centre, yaw), self.q) is None:
                continue
            if then is not None and any(self.kin.ik(grasp_frame(p, yaw), self.q) is None for p in then):
                continue
            # Far-zone cubes limit the vertical tool's height. Hover as high as reach allows.
            for lift in np.arange(HOVER_M, 0.0249, -0.005):
                hover = self.kin.ik(grasp_frame(centre + [0, 0, lift], yaw), self.q)
                if hover is not None:
                    break
            if hover is None:
                continue
            cost = np.sum(abs(hover - self.q)) / 100
            if avoid is not None:
                # Jaws open along the tool x axis. Keep them off a nearby cube.
                direction = np.asarray(avoid[:2]) - centre[:2]
                distance = np.linalg.norm(direction)
                along = abs(np.dot(direction / distance, [np.cos(yaw), np.sin(yaw)]))
                cost += 5 * along * max(0.0, 0.06 - distance) / 0.06
            if best is None or cost < best[0]:
                best = (cost, yaw, 0.0, hover, np.array([0, 0, lift]))
        if best is not None:
            return best[1:]
        if then is not None:
            return self.choose_yaw(centre, avoid)
        # Beyond vertical reach: close the jaws across the pan plane and tilt the fingers.
        # The squeeze turns the cube to meet the jaws when its faces are not aligned.
        base = self.kin.root_pose.p[:2]
        radial = np.arctan2(*(centre[:2] - base)[::-1])
        faces = np.array(self.candidate_yaws)
        for yaw in (wrap(radial + np.pi / 2), wrap(radial - np.pi / 2)):
            misalign = np.min(abs(np.angle(np.exp(1j * (faces - yaw)))))
            for tilt in TILTS:
                if self.kin.ik(grasp_frame(centre, yaw, tilt), self.q) is None:
                    continue
                for lift in np.arange(HOVER_M, 0.0249, -0.005):
                    offset = self.approach(yaw, tilt, lift)
                    hover = self.kin.ik(grasp_frame(centre + offset, yaw, tilt), self.q)
                    if hover is not None:
                        self.log.append(f"tilted grasp {np.degrees(tilt):.0f} deg, faces off by "
                                        f"{np.degrees(misalign):.0f} deg")
                        return yaw, tilt, hover, offset
        raise Unreachable(f"no grasp yaw at {np.round(centre, 3)}")

    def reachable_height(self, xy, yaw, start_z, ceiling):
        z, seed = start_z, self.kin.ik(grasp_frame([*xy, start_z], yaw, self.tilt), self.q)
        if seed is None:
            here = self.centre()
            if np.linalg.norm(here - [*xy, start_z]) > 1e-3:
                return None
            seed = self.q  # the arm is already there, e.g. resting right at a joint limit
        while z + 0.005 <= ceiling:
            nxt = self.kin.ik(grasp_frame([*xy, z + 0.005], yaw, self.tilt), seed)
            if nxt is None:
                break
            z, seed = z + 0.005, nxt
        self.reach_q = seed   # a solution at the returned height, for line() to fall back on
        return z

    def trace(self, label):
        if self.task == "stack" and self.world.privileged:
            red, green = (self.world.cube(r)[0] for r in ("red", "green"))
            self.log.append(f"{label} offset {1000 * np.linalg.norm(red[:2] - green[:2]):.1f} mm")

    def grasped(self, cube="red"):
        return self.world.holding(self.side, cube)

    def pick(self, cube, avoid=None, attempts=3, then=None):
        """Approach, descend, close and verify a grasp. Returns True when held."""
        for attempt in range(attempts):
            centre, self.candidate_yaws = self.world.cube(cube, refresh=True)
            self.tilt = 0.0
            self.yaw, self.tilt, hover_q, offset = self.choose_yaw(centre, avoid, then)
            yield from self.gripper(OPEN_PCT, 6)
            yield from self.joint_move(hover_q)
            # Re-read the cube in case the approach nudged it, then descend along the fingers.
            centre = self.world.cube(cube, refresh=self.world.privileged)[0]
            unit = offset / np.linalg.norm(offset)
            yield from self.line(centre + [0, 0, GRASP_DZ] + unit * 0.015)
            yield from self.line(centre + [0, 0, GRASP_DZ], step_m=SLOW_M)
            yield from self.gripper(self.closed_pct, 7)
            yield from self.wait(5)
            if not self.world.privileged:
                yield from self.settle_jaws()
            if self.grasped(cube):
                self.log.append(f"grasp {cube} attempt {attempt + 1}")
                return True
            self.log.append(f"missed {cube} attempt {attempt + 1}")
            yield from self.gripper(OPEN_PCT, 6)
            top = self.reachable_height(self.centre()[:2], self.yaw, self.centre()[2], self.centre()[2] + HOVER_M)
            yield from self.line([*self.centre()[:2], top])
        return False

    def raise_held(self, target_z):
        """Start the inward transfer early on the home arm to preserve wrist travel."""
        here = self.centre()
        xy = np.array([min(here[0], MAX_LIFT_X), here[1]])
        inward = min(here[0] - xy[0], getattr(self.world, "initial_lift_inward_m", 0.0))
        yield from self.line([here[0] - inward, here[1], here[2] + 0.025], step_m=0.003)
        top = self.reachable_height(xy, self.yaw, here[2] + 0.025, target_z)
        if top is None:
            raise Unreachable("lift path")
        yield from self.line([*xy, top], step_m=0.003)


    def transfer(self, goal_xy, wanted_z, minimum_z):
        """Rise in place, then move level to ``goal_xy`` at the highest height reachable at both ends."""
        here = self.centre()
        heights = [self.reachable_height(xy, self.yaw, min(here[2], minimum_z), wanted_z)
                   for xy in (here[:2], np.asarray(goal_xy))]
        if any(h is None for h in heights) or min(heights) < minimum_z - 1e-4:
            if (self.task == "stack" and getattr(self.world, "diagonal_stack", False)
                    and heights[1] is not None and heights[1] >= minimum_z):
                yield from self.diagonal_transfer(goal_xy, min(heights[1], .064), minimum_z)
                return
            raise Unreachable(f"transfer to {np.round(goal_xy, 3)} below {minimum_z:.3f} m")
        z = min(heights)
        # A joint solution at the goal height, found by climbing from the goal's floor.
        self.reachable_height(np.asarray(goal_xy), self.yaw, min(here[2], minimum_z), z)
        goal_q = self.reach_q
        if z > here[2] + 1e-3:
            yield from self.line([here[0], here[1], z], step_m=0.003)
        yield from self.line([goal_xy[0], goal_xy[1], z], goal_q=goal_q)


class LiftExpert(ScriptedExpert):
    task = "lift"

    def _episode(self):
        while True:
            if not (yield from self.pick("red")):
                return
            yield from self.raise_held(LIFT_CENTRE_M)
            # Hold still. The scorer needs three seconds without drift or spin. A saturated
            # grip can make the cube chatter between the jaws, so ease towards a lighter,
            # unsaturated squeeze while the measured spin stays high.
            eased = 0
            for tick in range(10_000):
                yield self._action()
                held = self.grasped("red")
                if not held and (not self.world.privileged or self.world.cube("red")[0][2] < 0.02):
                    self.log.append("dropped; retrying")
                    break
                if tick < 12 or tick % 12 or eased >= len(EASE_STEPS):
                    continue
                spin = self.world.spin() if self.world.hold_angular else None
                if spin is None:
                    # Without a spin measurement, ease once to an unsaturated squeeze.
                    chatter = eased == 0
                else:
                    chatter = spin > 0.8 * self.world.hold_angular
                if chatter:
                    opening = float(self.world.state(self.side)[5])
                    target = max(0.0, opening - EASE_STEPS[eased])
                    self.log.append(f"ease grip -> {target:.0f}%" + ("" if spin is None else f" (spin {spin:.2f} rad/s)"))
                    yield from self.gripper(target, 4)
                    eased += 1
            else:
                return


class StackExpert(ScriptedExpert):
    task = "stack"

    def diagonal_transfer(self, goal_xy, height, minimum_z):
        """Check the whole route before leaving the grasp. Rise clear of the
        table, lift toward the base, then cross to green at full clearance."""
        start = self.centre()
        # Keep the low part of the route in a separate lane from the green cube.
        if (self.tilt != 0 or height < minimum_z or start[0] <= .300
                or abs(start[1] - goal_xy[1]) < .060):
            raise Unreachable("No clear diagonal Stack approach")
        route = [start + [0, 0, .010], np.array([.300, start[1], height]),
                 np.r_[goal_xy, height]]
        seed = self.q
        path = []
        for end in route:
            steps = max(1, int(np.ceil(np.linalg.norm(end - start) / .002)))
            for i in range(1, steps + 1):
                t = i / steps
                point = start + (end - start) * t * t * (3 - 2 * t)
                q = self.kin.ik(grasp_frame(point, self.yaw), seed)
                if q is None or np.any(abs(q - seed) > self.adapter.slew[:5]):
                    raise Unreachable(f"Diagonal Stack waypoint at {np.round(point, 3)}")
                path.append(q)
                seed = q
            start = end
        self.log.append(f"diagonal Stack transfer at {height * 1000:.1f} mm")
        for q in path:
            if not self.grasped("red"):
                raise Unreachable("Lost grip during diagonal Stack transfer")
            self.q = q
            yield self._action()

    def _episode(self):
        green = self.world.cube("green")[0]
        size = getattr(self.world, "cube_size", CUBE)
        seat = green[2] + size + GRASP_DZ
        then = [np.r_[green[:2], seat], np.r_[green[:2], seat + 0.02]]
        if not (yield from self.pick("red", avoid=green, then=then)):
            return
        # Carry with red's underside above green's top face. Far-zone poses cap the height
        # of a vertical tool, so carry as high as both ends of the transfer allow.
        # The pick may have nudged green. The simulator knows; from the camera the arm now
        # hides part of green and a fresh fit is biased by ~5 mm, so keep the first view.
        green = self.world.cube("green", refresh=self.world.privileged)[0]
        place_z = green[2] + size + 0.001 + GRASP_DZ  # grasp-centre height when seated
        carry = place_z + 0.02
        yield from self.transfer(green[:2], carry, place_z + 0.008)
        yield from self.wait(6)
        # Close the loop on the held cube: cancel grasp slip and drive sag before descending.
        for _ in range(4):
            error = green[:2] - self.held("red")[:2]
            if np.linalg.norm(error) < 0.001:
                break
            yield from self.line(self.centre() + [*error, 0], step_m=SLOW_M)
            yield from self.wait(4)
        self.trace("hover")
        # Lower until red sits on green, then press a little so a tilted grasp seats flat
        # before release. Target red's centre, carrying the measured tool-to-cube offset.
        offset = self.centre() - self.held("red")
        seated = green[2] + size - PRESS_M
        yield from self.line(np.r_[green[:2], seated] + offset, step_m=SLOW_M)
        yield from self.wait(6)
        self.trace("placed")
        placed = self.held("red")
        yield from self.release_and_retreat(green)
        # Check from the camera, with the arm out of view, and nudge red if it settled off
        # centre. Opening the jaws alone shifts it by a few millimetres.
        for attempt in range(2):
            self.world.expect("red", np.r_[green[:2], green[2] + size], self.candidate_yaws)
            red, yaws = self.world.cube("red", refresh=True, top_height=green[2] + 1.5 * size)
            error = green[:2] - red[:2]
            # How far the last release moved the cube; aim off by that much next time.
            shift = np.clip(red[:2] - placed[:2], -RELEASE_SHIFT_CAP_M, RELEASE_SHIFT_CAP_M)
            if np.linalg.norm(error) < RECENTRE_M:
                break
            if np.linalg.norm(error) > RECENTRE_MAX_M:
                # Far more than the placement could have missed by: the stacked view is
                # unreliable (occlusion, shading). Nudging on it knocks the stack over.
                self.log.append(f"implausible recentre {1000 * np.linalg.norm(error):.1f} mm, kept")
                break
            self.log.append(f"recentre {1000 * np.linalg.norm(error):.1f} mm")
            self.candidate_yaws = yaws
            self.yaw, self.tilt, hover_q, offset = self.choose_yaw(red)
            yield from self.gripper(OPEN_PCT, 4)
            yield from self.joint_move(hover_q)
            yield from self.line(red + [0, 0, GRASP_DZ] + offset / np.linalg.norm(offset) * 0.012)
            yield from self.line(red + [0, 0, GRASP_DZ], step_m=SLOW_M)
            yield from self.gripper(self.closed_pct, 7)
            yield from self.wait(4)
            if not self.grasped("red"):
                yield from self.release_and_retreat(green)
                break
            # Lift clear of green's face, then aim the held cube itself at green's centre:
            # closing the jaws re-aligns the cube, so the measured error alone would overshoot.
            yield from self.line(self.centre() + [0, 0, 0.004], step_m=SLOW_M)
            yield from self.wait(3)
            error = green[:2] - shift - self.held("red")[:2]
            yield from self.line(self.centre() + [*error, 0], step_m=SLOW_M)
            yield from self.line(self.centre() - [0, 0, 0.004 + PRESS_M], step_m=SLOW_M)
            placed = self.held("red")
            yield from self.wait(4)
            yield from self.release_and_retreat(green)
        yield from self.wait(10_000)

    def release_and_retreat(self, green):
        yield from self.gripper(OPEN_PCT, 12)
        yield from self.wait(4)
        self.trace("opened")
        here = self.centre()
        top = self.reachable_height(here[:2], self.yaw, here[2], here[2] + 0.04)
        yield from self.line([here[0], here[1], top], step_m=0.002)
        yield from self.joint_move(self.home)
        yield from self.wait(6)
        self.trace("retreated")


class SortArm(ScriptedExpert):
    """One follower's share of Sort: a list of jobs, each carrying a cube to a point.

    A job is ("deliver", cube) into the cube's destination zone, or ("relocate", cube, xy)
    to a hand-off spot inside the middle zone that the other arm can reach.
    """
    task = "sort"

    def reset(self, world, rng=None, side="right", jobs=()):
        super().reset(world, rng, side)
        self.jobs = list(jobs)
        self.started = False
        self.cleared = False   # the cube carried by the current job has left its start spot
        self.handed_off = False
        self.done = False

    def destination(self, cube):
        """Point in the cube's destination zone nearest this arm's base, inset for a 3 cm cube."""
        low, high = (np.asarray(v) for v in self.world.zones[self.world.destinations[cube]])
        margin = CUBE / 2 * 2**0.5 + 0.01
        base = self.kin.root_pose.p[:2]
        preferred = np.clip(base + [0.20, 0.0], low + margin, high - margin)
        # Fitted joint offsets (setup=ta_fixed) bring parts of a zone close to the wrist stop.
        # Set the cube down at the nearest zone point a vertical tool reaches with room above.
        xs, ys = (np.linspace(lo + margin, hi - margin, 7) for lo, hi in zip(low, high))
        points = sorted((np.array([x, y]) for x in xs for y in ys),
                        key=lambda xy: np.linalg.norm(xy - preferred))
        home = self.world.state(self.side)[:5]
        for xy in points:
            if any(all(self.kin.ik(grasp_frame([*xy, z], yaw), home) is not None
                       for z in (CUBE / 2 + GRASP_DZ, CUBE / 2 + GRASP_DZ + 0.03))
                   for yaw in np.linspace(-np.pi, np.pi, 12, endpoint=False)):
                return xy
        return preferred

    def can_pick(self, cube):
        """Whether a vertical or tilted grasp of ``cube`` is reachable from home."""
        centre, self.candidate_yaws = self.world.cube(cube)
        log = list(self.log)
        try:
            self.choose_yaw(centre)
            return True
        except Unreachable:
            return False
        finally:
            self.log = log

    def reaches_top_down(self, xy):
        home = self.world.state(self.side)[:5]
        return any(self.kin.ik(grasp_frame([*xy, CUBE / 2 + GRASP_DZ], yaw), home) is not None and
                   self.kin.ik(grasp_frame([*xy, CUBE / 2 + 0.04], yaw), home) is not None
                   for yaw in np.linspace(-np.pi, np.pi, 12, endpoint=False))

    def carry(self, cube, goal):
        """Pick ``cube`` and set it down, released, at ``goal`` (xy)."""
        others = [self.world.cube(c)[0] for c in self.world.cubes() if c != cube]
        then = [np.r_[goal, CUBE / 2 + GRASP_DZ], np.r_[goal, CUBE / 2 + GRASP_DZ + 0.02]]
        if not (yield from self.pick(cube, avoid=others[0] if others else None, then=then)):
            return False
        here = self.centre()
        up = self.reachable_height(here[:2], self.yaw, here[2], here[2] + 0.03)
        yield from self.line([here[0], here[1], up], step_m=0.003)
        self.cleared = True
        if self.tilt:
            # A tilted tool is only reachable at this pan angle. Level it while pulling the
            # cube towards the base, where a vertical tool reaches carry height.
            here = self.centre()
            heading = self.kin.root_pose.p[:2] - here[:2]
            heading /= np.linalg.norm(heading)
            for pull in (0.06, 0.09, 0.12):
                toward = here[:2] + heading * pull
                if self.kin.ik(grasp_frame([*toward, here[2]], self.yaw), self.q) is not None:
                    break
            yield from self.line([*toward, here[2]], tilt=0.0)
        top = self.reachable_height(goal, self.yaw, 0.03, 0.06) or 0.03
        yield from self.transfer(goal, top, min(0.03, up))
        offset = self.centre() - self.held(cube)
        resting = np.r_[goal, CUBE / 2 + 0.002] + offset
        yield from self.line(resting + [0, 0, 0.01])
        yield from self.line(resting, step_m=SLOW_M)
        yield from self.wait(3)
        yield from self.gripper(OPEN_PCT, 8)
        # The cube now rests where it was set down, its faces aligned with the jaws.
        self.world.expect(cube, np.r_[goal, CUBE / 2], [self.yaw + k * np.pi / 2 for k in range(4)])
        here = self.centre()
        top = self.reachable_height(here[:2], self.yaw, here[2], here[2] + 0.04)
        yield from self.line([here[0], here[1], top], step_m=0.003)
        return True

    def _episode(self):
        while not self.started:
            yield self._action()
        for job in self.jobs:
            self.cleared = False
            if job[0] == "relocate":
                _, cube, point = job
                if not (yield from self.carry(cube, point)):
                    break
                self.log.append(f"handed {cube} over at {np.round(point, 3)}")
                self.handed_off = True
            else:
                _, cube = job
                if not (yield from self.carry(cube, self.destination(cube))):
                    break
        yield from self.joint_move(self.home)
        self.done = True


class SortExpert:
    """Right arm delivers red to the right zone, left arm green to the left zone.

    When an arm cannot reach its own cube, the other arm first relocates that cube to a
    hand-off spot in the middle zone. Arms take turns in the shared zone: the second
    starts only once the first has lifted its cube (or finished the hand-off).
    Actions are 12 values: the left follower's six targets, then the right follower's.
    """
    task = "sort"

    def reset(self, world, rng=None):
        if not hasattr(world, "privileged"):
            world = SimWorld(world)
        self.world = world
        rng = np.random.default_rng() if rng is None else rng
        self.arms = {}
        for side in ("left", "right"):
            arm = SortArm()
            arm.reset(world, rng, side=side)
            self.arms[side] = arm
        self.order = ["right", "left"]
        self.planned = False

    def plan(self):
        """Assign jobs from the first view of the cubes."""
        world = self.world
        owner = dict(world.destinations)
        cube_of = {side: role for role, side in owner.items()}
        other = {"left": "right", "right": "left"}
        for arm in self.arms.values():
            if not arm.started_plan:
                arm._start()
        reach = {side: self.arms[side].can_pick(cube_of[side]) for side in self.arms}
        self.helped = None
        if all(reach.values()):
            middle = np.mean(world.zones["middle"], axis=0)[1]
            # Start the arm whose cube lies on its own side, farther from the other arm.
            right_lead = (middle - world.cube(cube_of["right"])[0][1]) >= \
                         (world.cube(cube_of["left"])[0][1] - middle)
            first = "right" if right_lead else "left"
            for side in self.arms:
                self.arms[side].jobs = [("deliver", cube_of[side])]
        else:
            # The arm that cannot reach its cube waits; the other relocates it first.
            stuck = next(side for side, ok in reach.items() if not ok)
            helper = other[stuck]
            point = self.handoff(stuck, helper, cube_of[stuck], cube_of[helper])
            first = helper
            self.helped = stuck
            self.arms[helper].jobs = [("relocate", cube_of[stuck], point), ("deliver", cube_of[helper])]
            self.arms[stuck].jobs = [("deliver", cube_of[stuck])]
        self.order = [first, other[first]]
        self.arms[first].started = True
        self.planned = True

    def handoff(self, owner, helper, cube, keep_clear):
        """A middle-zone spot both arms reach top-down, near ``cube`` and clear of the other cube."""
        low, high = (np.asarray(v) for v in self.world.zones["middle"])
        margin = CUBE / 2 * 2**0.5 + 0.005
        here = self.world.cube(cube)[0][:2]
        avoid = self.world.cube(keep_clear)[0][:2]
        best = None
        for x in np.linspace(low[0] + margin, high[0] - margin, 9):
            for y in np.linspace(low[1] + margin, high[1] - margin, 9):
                xy = np.array([x, y])
                if np.linalg.norm(xy - avoid) < 0.06:
                    continue
                if not (self.arms[owner].reaches_top_down(xy) and self.arms[helper].reaches_top_down(xy)):
                    continue
                # Stay near the cube, but lean towards the owner so the arms keep apart.
                cost = np.linalg.norm(xy - here) + 0.5 * np.linalg.norm(
                    xy - self.arms[owner].kin.root_pose.p[:2])
                if best is None or cost < best[0]:
                    best = (cost, xy)
        if best is None:
            raise Unreachable("no hand-off spot")
        return best[1]

    @property
    def log(self):
        return [f"{side}: {entry}" for side in self.order for entry in self.arms[side].log]

    def act(self, observation=None):
        if observation is not None:
            self.world.observe(observation)
        if not self.planned:
            try:
                self.plan()
            except (Unreachable, LookupError) as exc:
                self.arms["right"].log.append(f"no plan: {exc}")
                self.planned = True
        first, second = (self.arms[s] for s in self.order)
        if not second.started:
            # After a hand-off both cubes sit in the shared zone: wait until the helper has
            # lifted its own cube away as well, so the arms never grasp side by side.
            if self.helped:
                # Start at once if the helper's own cube is well away from the hand-off spot.
                apart = np.linalg.norm(self.world.cube(first.jobs[1][1])[0][:2] - first.jobs[0][2]) > 0.09
                ready = first.handed_off and (first.cleared or apart)
            else:
                ready = first.cleared
            if ready or first.done:
                second.started = True
        return np.r_[self.arms["left"].act(observation), self.arms["right"].act(observation)]


EXPERTS = {"lift": LiftExpert, "stack": StackExpert, "sort": SortExpert}
