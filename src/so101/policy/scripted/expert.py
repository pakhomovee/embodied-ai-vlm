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
from itertools import islice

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
CLEAR_M = 0.075       # Swap: least centre distance between the old stack and green's new spot
SPOT_X, SPOT_Y = (0.19, 0.25), (0.08, 0.235)  # Swap: well-reached table that the front camera sees whole
LOOK_DEG = np.array([50.0, 0.0, -20.0, 20.0, 0.0])  # Swap: from the start pose to out of view
LIFT_OFF_M = 0.006    # Swap: least rise that frees green from red
GRASP_DZ = 0.006      # grasp-centre height relative to the cube centre
# Where a held cube's centre sits relative to the grasp centre, in tool coordinates (m):
# mean of 108 simulated Stack carries (std about 1.5 mm per axis). Re-measure on hardware.
HELD_OFFSET = np.array([0.0040, -0.0003, 0.0022])


# Tracking correction for followers that settle off their commanded angles (the TA elbow by about 3 degrees).
TRACK_LAG = 4          # control steps between a command and the reading that answers it
TRACK_GAIN = 0.15      # share of the remaining error added to the command at each step
TRACK_MAX_DEG = 6.0    # a larger standing error means contact or a joint stop
TRACK_SPEED_DEG = 1.0  # learn only while the plan moves slower than this per step

# Pile
PILE_TILTS = np.deg2rad([22, 30, 38, 45])   # 45 reaches the sixth level
PILE_HEADING = np.deg2rad(58)   # preferred stack position seen from the base, under the front camera
PILE_REACH_M = 0.24
PILE_NEAR_M = (0.14, 0.19)      # nearer the shoulder a vertical, or a tilted, gripper hits the arm itself
PILE_ROOM_M = 0.065     # stack centre to the nearest cube centre
PILE_BERTH_M = (0.085, 0.12)  # keep other work this far off a low and a tall stack: the gripper body is wide
PILE_TALL = 2           # cubes in a stack that counts as tall
PILE_CLOSE_M = 0.14     # cubes nearer the stack than this are moved away before it is tall
PILE_GAP_M = 0.058      # the same for a cube set aside on the table
PILE_SIDE_M = 0.055     # the front camera cuts off cubes nearer the right table edge
PILE_CLEAR_M = 0.062    # grasp height that carries a cube over cubes on the table
PILE_SWING = np.deg2rad(20)     # approach the stack from this far to its side
PILE_SQUARE = np.deg2rad(10)    # jaws turn a cube this far by themselves
PILE_FETCH = np.deg2rad(25)     # beyond reach of a vertical tool, bring cubes turned more than this closer
PILE_SKEW_PCT = 17.0    # jaw opening beyond closed; a squarely held cube gives about 13
PILE_DROP_M = 0.003   # let go this far above the stack: pressing tilts it, and it springs back
PILE_LEAN_M = 0.003     # most a cube may be set off the one below to correct the stack
PILE_TRIES = 3
PILE_OPTIONS = 3        # set-aside points to consider
PILE_SEED_DEG = np.array([0.0, 0.0, 0.0, 60.0, 97.0])  # a tilted pose to start the search from
PILE_SPARE = 3          # falls to recover from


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
        self.radial = None   # (jaw side, tilt) when carrying with a tilted tool
        self.log = []

    def _start(self):
        state = self.world.state(self.side)
        self.previous = np.asarray(state, dtype=np.float32)
        self.q = np.asarray(state[:5], dtype=float)
        self.grip = float(state[5])
        self.home = self.q.copy()
        self.bias = np.zeros(5)
        self.touching = False   # pressing on something: the standing error is force, not sag
        self.recent = [self.q.copy()] * (TRACK_LAG + 1)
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
        return issued if self.world.privileged else self._corrected(issued)

    def _corrected(self, issued):
        """Shift the command by the standing error between the plan and the measured joints.

        The plan itself (``q``) stays uncorrected, so the planners keep reasoning about where
        the arm should be. The privileged expert skips this: its targets are BC labels."""
        wanted = self.recent[0]
        speed = np.max(abs(self.recent[-1] - wanted)) / TRACK_LAG
        self.recent = [*self.recent[1:], self.q.copy()]
        if speed < TRACK_SPEED_DEG and not self.touching:
            error = wanted - self.world.state(self.side)[:5]
            self.bias = np.clip(self.bias + TRACK_GAIN * error, -TRACK_MAX_DEG, TRACK_MAX_DEG)
        low, high = self.world.limits[self.side].T
        command = np.array(issued, copy=True)
        command[:5] = np.clip(self.q + self.bias, np.minimum(low, self.q), np.maximum(high, self.q))
        return command

    def _hold(self):
        while True:
            yield self._action()

    def wait(self, steps):
        for _ in range(steps):
            yield self._action()

    def settle(self, limit=20, tolerance_deg=0.5):
        """Let the tracking correction bring the arm onto the plan before the jaws act."""
        if self.world.privileged:
            return
        for step in range(limit):
            yield self._action()
            error = self.q - self.world.state(self.side)[:5]
            if step >= TRACK_LAG and np.max(abs(error)) < tolerance_deg:
                return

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

    @property
    def pivot(self):
        """The point tilted carries turn about. Lift, Stack, Sort and Swap are tuned around the base origin."""
        return self.kin.root_pose.p[:2]

    def radial_yaw(self, point):
        """Jaw yaw square to the arm's pan plane through ``point``, the only one a tilted tool reaches."""
        base = self.pivot
        heading = np.arctan2(point[1] - base[1], point[0] - base[0])
        return wrap(heading + self.radial[0] * np.pi / 2)

    def radial_path(self, start, goal, step_m):
        """Points from start to goal at a steady change of reach, heading and height."""
        base = self.pivot
        a, b = np.asarray(start, float)[:2] - base, np.asarray(goal, float)[:2] - base
        r0, r1 = np.linalg.norm(a), np.linalg.norm(b)
        h0 = np.arctan2(a[1], a[0])
        turn = wrap(np.arctan2(b[1], b[0]) - h0)
        length = np.linalg.norm([r1 - r0, turn * max(r0, r1), goal[2] - start[2]])
        steps = max(1, int(np.ceil(length / step_m)))
        for i in range(1, steps + 1):
            s = i / steps
            s = s * s * (3 - 2 * s)
            r, h = r0 + (r1 - r0) * s, h0 + turn * s
            yield np.r_[base + r * np.array([np.cos(h), np.sin(h)]), start[2] + (goal[2] - start[2]) * s]

    def plan_radial(self, start, goal, seat, carry):
        """Find a tool tilt that can lift a cube at ``start`` and set it down at ``goal`` (xy) with the
        grasp centre at ``seat``, travelling at ``carry``. Sets ``radial`` and returns True, or False."""
        start, goal = np.asarray(start, float), np.asarray(goal, float)
        grasp = start + [0, 0, GRASP_DZ]
        points = [grasp, np.r_[start[:2], carry], np.r_[goal[:2], carry], np.r_[goal[:2], seat]]
        for tilt in sorted(TILTS, key=abs):
            for flip in (1, -1):
                self.radial = (flip, tilt)
                q, ok = self.q, True
                for a, b in zip([points[0] + self.approach(self.radial_yaw(grasp), tilt, 0.02)] + points, points):
                    for point in self.radial_path(a, b, 0.02):
                        q = self.kin.ik(grasp_frame(point, self.radial_yaw(point), tilt), q)
                        if q is None:
                            break
                    if q is None:
                        ok = False
                        break
                if ok:
                    return True
        self.radial = None
        return False

    def line(self, goal, step_m=SPEED_M, yaw=None, tilt=None, goal_q=None):
        """Move the grasp centre in a straight line, optionally levelling the tool's tilt."""
        if self.radial is not None:
            for point in self.radial_path(self.centre(), goal, step_m):
                yaw = self.radial_yaw(point)
                q = self.kin.ik(grasp_frame(point, yaw, self.tilt), self.q)
                if q is None:
                    raise Unreachable(f"tilted line to {np.round(goal, 3)}")
                self.q, self.yaw = q, yaw
                yield self._action()
            return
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
        if self.radial is not None:
            tilt = self.radial[1]
            yaw = self.radial_yaw(centre)
            for lift in np.arange(HOVER_M, 0.0149, -0.005):
                offset = self.approach(yaw, tilt, lift)
                hover = self.kin.ik(grasp_frame(centre + offset, yaw, tilt), self.q)
                if hover is not None:
                    return yaw, tilt, hover, offset
            raise Unreachable(f"no tilted hover at {np.round(centre, 3)}")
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
        base = self.pivot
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

    def pick(self, cube, avoid=None, attempts=3, then=None, top_height=CUBE, only=None):
        """Approach, descend, close and verify a grasp. Returns True when held.

        ``top_height``: height of the cube's top face, 6 cm when it stands on another cube.
        ``only``: the jaw yaw to use, as near as the cube's faces allow."""
        for attempt in range(attempts):
            centre, self.candidate_yaws = self.world.cube(cube, refresh=True, top_height=top_height)
            if only is not None:   # the one of the four face yaws nearest the wanted one
                self.candidate_yaws = [min(self.candidate_yaws, key=lambda y: abs(wrap(y - only)))]
            self.tilt = 0.0
            self.yaw, self.tilt, hover_q, offset = self.choose_yaw(centre, avoid, then)
            yield from self.gripper(OPEN_PCT, 6)
            yield from self.joint_move(hover_q)
            # Re-read the cube in case the approach nudged it, then descend along the fingers.
            centre = self.world.cube(cube, refresh=self.world.privileged)[0]
            unit = offset / np.linalg.norm(offset)
            yield from self.line(centre + [0, 0, GRASP_DZ] + unit * 0.015)
            yield from self.settle()
            yield from self.line(centre + [0, 0, GRASP_DZ], step_m=SLOW_M)
            yield from self.settle(12)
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
            if not self.world.privileged and attempt + 1 < attempts:
                # The miss may have pushed the cube away. Clear the view and find it again.
                yield from self.joint_move(self.home)
                yield from self.wait(6)
                self.world.relocate(cube, top_height)
        return False

    def raise_held(self, target_z):
        """Lift straight up, then pull towards the base if the far zone limits height."""
        here = self.centre()
        yield from self.line([here[0], here[1], here[2] + 0.025], step_m=0.003)
        xy = np.array([min(here[0], MAX_LIFT_X), here[1]])
        top = self.reachable_height(xy, self.yaw, here[2] + 0.025, target_z)
        if top is None:
            raise Unreachable("lift path")
        yield from self.line([*xy, top], step_m=0.003)


    def level(self):
        """Straighten a tilted tool. It is only reachable at this pan angle, so pull the cube
        towards the base, where a vertical tool reaches carry height."""
        if not self.tilt:
            return
        here = self.centre()
        heading = self.kin.root_pose.p[:2] - here[:2]
        heading /= np.linalg.norm(heading)
        for pull in (0.06, 0.09, 0.12):
            toward = here[:2] + heading * pull
            if self.kin.ik(grasp_frame([*toward, here[2]], self.yaw), self.q) is not None:
                break
        yield from self.line([*toward, here[2]], tilt=0.0)

    def retreat(self, step_m):
        """Leave a released cube: straight up, or back along the fingers of a tilted tool."""
        here = self.centre()
        if self.radial is None:
            top = self.reachable_height(here[:2], self.yaw, here[2], here[2] + 0.04)
            yield from self.line([here[0], here[1], top], step_m=step_m)
        else:
            for back in (0.04, 0.03, 0.02):   # slide back along the fingers
                goal = here + self.approach(self.yaw, self.tilt, back)
                if self.kin.ik(grasp_frame(goal, self.radial_yaw(goal), self.tilt), self.q) is not None:
                    break
            yield from self.line(goal, step_m=step_m)

    def transfer(self, goal_xy, wanted_z, minimum_z):
        """Rise in place, then move level to ``goal_xy`` at the highest height reachable at both ends."""
        here = self.centre()
        heights = [self.reachable_height(xy, self.yaw, min(here[2], minimum_z), wanted_z)
                   for xy in (here[:2], np.asarray(goal_xy))]
        if any(h is None for h in heights) or min(heights) < minimum_z - 1e-4:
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

    def _episode(self):
        green = self.world.cube("green")[0]
        seat = green[2] + CUBE + GRASP_DZ
        then = [np.r_[green[:2], seat], np.r_[green[:2], seat + 0.02]]
        if not self.world.privileged:
            self.choose_carry(green, seat)
        if not (yield from self.pick("red", avoid=green, then=then)):
            return
        # Carry with red's underside above green's top face. Far-zone poses cap the height
        # of a vertical tool, so carry as high as both ends of the transfer allow.
        # The pick may have nudged green. The simulator knows; from the camera the arm now
        # hides part of green and a fresh fit is biased by ~5 mm, so keep the first view.
        green = self.world.cube("green", refresh=self.world.privileged)[0]
        place_z = green[2] + CUBE + 0.001 + GRASP_DZ  # grasp-centre height when seated
        carry = place_z + 0.02
        if self.radial is None:
            yield from self.transfer(green[:2], carry, place_z + 0.008)
        else:
            here = self.centre()
            yield from self.line([*here[:2], carry], step_m=0.003)
            yield from self.line([*green[:2], carry])
        yield from self.wait(6)
        yield from self.settle()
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
        seated = green[2] + CUBE - PRESS_M
        yield from self.line(np.r_[green[:2], seated] + offset, step_m=SLOW_M)
        yield from self.wait(6)
        self.trace("placed")
        placed = self.held("red")
        yield from self.release_and_retreat(green)
        # Check from the camera, with the arm out of view, and nudge red if it settled off
        # centre. Opening the jaws alone shifts it by a few millimetres.
        for attempt in range(2):
            self.world.expect("red", np.r_[green[:2], green[2] + CUBE], self.candidate_yaws)
            red, yaws = self.world.cube("red", refresh=True, top_height=green[2] + CUBE / 2 + CUBE)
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

    def choose_carry(self, green, seat):
        """Tilt the tool for the whole carry when no vertical grasp can lift red onto green."""
        red, yaws = self.world.cube("red")
        base = self.kin.root_pose.p[:2]
        outward = (green[:2] - base) / np.linalg.norm(green[:2] - base) * 0.010   # room to correct
        needed = [red + [0, 0, GRASP_DZ], np.r_[red[:2], seat + 0.01],
                  np.r_[green[:2] + outward, seat], np.r_[green[:2] + outward, seat + 0.02]]
        if any(all(self.kin.ik(grasp_frame(p, yaw), self.q) is not None for p in needed) for yaw in yaws):
            return
        if self.plan_radial(red, green[:2] + outward, seat, seat + 0.02):
            self.log.append(f"tilted carry {np.degrees(self.radial[1]):.0f} deg")

    def release_and_retreat(self, green):
        yield from self.gripper(OPEN_PCT, 12)
        yield from self.wait(4)
        self.trace("opened")
        yield from self.retreat(0.002)
        yield from self.joint_move(self.home)
        yield from self.wait(6)
        self.trace("retreated")


class SwapExpert(StackExpert):
    """Reverse a stack: set green down beside red, look again, then stack red on green."""
    task = "swap"

    def _episode(self):
        world = self.world
        yield from self.look()
        # Green hides red from the camera above, so take red to be straight below it.
        green = world.cube("green", refresh=True, top_height=2 * CUBE)[0]
        spot = self.clear_spot(green[:2])
        resting = np.r_[spot, CUBE / 2 + 0.002]
        then = [resting + [0, 0, GRASP_DZ], resting + [0, 0, CUBE + GRASP_DZ]]
        if not (yield from self.pick("green", then=then, top_height=2 * CUBE)):
            return
        # Lift clear of red before moving sideways.
        here = self.centre()
        top = self.reachable_height(here[:2], self.yaw, here[2], here[2] + 0.025)
        if top < here[2] + LIFT_OFF_M:
            raise Unreachable("no room to lift green off red")
        yield from self.line([here[0], here[1], top], step_m=0.003)
        yield from self.level()
        yield from self.transfer(spot, top, min(top, CUBE + CUBE / 2 + GRASP_DZ))
        yield from self.wait(3)
        goal = resting + self.centre() - self.held("green")
        yield from self.line(goal + [0, 0, 0.01])
        yield from self.line(goal, step_m=SLOW_M)
        yield from self.wait(3)
        yield from self.settle(12)
        world.expect("green", np.r_[spot, CUBE / 2], [self.yaw + k * np.pi / 2 for k in range(4)])
        yield from self.release_and_retreat(green)
        # The arm is out of view: locate both cubes afresh, red for the first time.
        for cube in ("green", "red"):
            world.cube(cube, refresh=True)
        self.log.append("unstacked")
        yield from super()._episode()

    def transfer(self, goal_xy, wanted_z, minimum_z):
        """As in Stack, but a cube picked too far out to rise in place first moves the shortest
        way to where it can, keeping clear of the goal (green may stand there)."""
        here = self.centre()
        up = self.reachable_height(here[:2], self.yaw, min(here[2], minimum_z), wanted_z)
        if up is not None and up < minimum_z - 1e-4:
            base = self.kin.root_pose.p[:2] - here[:2]
            for pull in np.arange(0.005, 0.081, 0.005):
                for turn in np.deg2rad([0, 30, -30, 60, -60]):
                    angle = np.arctan2(base[1], base[0]) + turn
                    xy = here[:2] + pull * np.array([np.cos(angle), np.sin(angle)])
                    if np.linalg.norm(xy - goal_xy) < CLEAR_M - 0.02:
                        continue
                    q = self.kin.ik(grasp_frame([*xy, minimum_z + 0.001], self.yaw), self.q)
                    if q is not None:
                        self.log.append(f"pulled in {1000 * pull:.0f} mm to rise")
                        yield from self.line([here[0], here[1], max(up, here[2])], step_m=0.003)
                        yield from self.line([*xy, minimum_z + 0.001], step_m=0.003, goal_q=q)
                        yield from super().transfer(goal_xy, wanted_z, minimum_z)
                        return
        yield from super().transfer(goal_xy, wanted_z, minimum_z)

    def look(self):
        """Rise above a stack, then swing aside. The parked gripper hides the zone's near corner
        from the front camera. Later retreats return here instead of to the start pose."""
        raised = self.home + np.multiply(LOOK_DEG, [0, 1, 1, 1, 1])
        self.home = self.home + LOOK_DEG
        yield from self.joint_move(raised)
        yield from self.joint_move(self.home)
        yield from self.wait(6)

    def clear_spot(self, stack):
        """The nearest point clear of the stack where the arm can also build the new one.

        Red's angle is still unknown, so prefer points where most wrist angles reach."""
        points = [np.array([x, y]) for x in np.linspace(*SPOT_X, 5) for y in np.linspace(*SPOT_Y, 7)]
        points = sorted((p for p in points if np.linalg.norm(p - stack) >= CLEAR_M),
                        key=lambda p: np.linalg.norm(p - stack))
        yaws = np.linspace(-np.pi, np.pi, 8, endpoint=False)
        best = (0, None)
        for xy in points:
            reach = sum(all(self.kin.ik(grasp_frame([*xy, z + GRASP_DZ], yaw), self.q) is not None
                            for z in (1.5 * CUBE + 0.02, CUBE / 2)) for yaw in yaws)
            if reach > best[0]:
                best = (reach, xy)
            if reach >= 7:
                break
        if best[1] is None:
            raise Unreachable("no clear spot for green")
        return best[1]


class PileExpert(ScriptedExpert):
    """Stack scattered cubes in a given colour order, bottom first.

    A vertical tool only reaches the second level, so higher levels use a tool tilted outwards,
    steeper the higher the level. A held cube tilts with the tool, so it is picked up at the tilt
    at which it will be set down. A tilted tool can only face straight away from the base: cubes
    turned otherwise are first squared up with a vertical grasp."""
    task = "pile"

    @property
    def pivot(self):
        return self.kin.pan_xy   # where the arm really turns: tall stacks need the accuracy

    def reset(self, world, rng=None, side="right", target=None):
        if target is None:
            target = world.target   # an environment: its cube names, bottom first
            names = world.roles
        else:
            names = world.roles
        super().reset(world, rng, side)
        self.target, self.names = tuple(target), list(names)
        self.known = {}
        self.loose = False   # accept a cube held by its corners

    def _episode(self):
        world, home = self.world, self.home
        if not world.privileged:
            # Swing the parked gripper out of view for one look at all cubes.
            yield from self.joint_move(home + LOOK_DEG)
            yield from self.wait(8)
        for tries_left in range(8, -1, -1):
            try:
                world.survey()
                break
            except LookupError:   # the gripper may still be in the way
                if not tries_left:
                    raise
                yield from self.wait(8)
        self.assign()
        self.spot = self.build_spot()
        if not world.privileged:
            yield from self.joint_move(home)
        tops, level, spare = [], 0, PILE_SPARE   # where each placed cube stands, bottom first
        while level < len(self.names):
            if level <= PILE_TALL:   # again after each early cube, as the table empties
                yield from self.clear_site(level)
            cube = self.names[level]
            if level:
                self.top = tops[-1]
            if not (yield from self.place(cube, level)):
                self.log.append(f"gave up on {cube}")
                return
            # A cube may have been knocked off, and may have taken others with it.
            # Of two alike, the upper one is the likelier to lie on the table, so ask from the top.
            fallen = sorted(i for i in range(level, 0, -1) if world.strayed(self.names[i]))
            if fallen:
                self.log.append(f"{', '.join(self.names[i] for i in fallen)} fell off the stack")
                level, spare = fallen[0], spare - 1
                tops = tops[:level]
                if spare < 0:
                    return
                tops[-1] = world.cube(self.names[level - 1], refresh=True, top_height=level * CUBE)[0][:2]
                continue
            # Follow the stack as it stands, so that offsets do not add up.
            tops.append(world.cube(cube, refresh=True, top_height=(level + 1) * CUBE)[0][:2])
            if level == 0:
                self.spot = tops[0]
            self.log.append(f"level {level + 1} {cube} off by {1000 * np.linalg.norm(tops[-1] - self.spot):.1f} mm")
            level += 1
        yield from self.wait(10_000)

    def assign(self):
        """Among cubes of one colour, use the ones nearest the base for the lower levels: steep
        tilts only reach far cubes."""
        base = self.kin.pan_xy
        nearest = sorted(self.names, key=lambda c: np.linalg.norm(self.world.cube(c)[0][:2] - base))
        self.names = [nearest.pop(next(i for i, c in enumerate(nearest) if c.split("_")[0] == colour))
                      for colour in self.target]

    def build_spot(self):
        """The point nearest the preferred one with room for the gripper beside all cubes."""
        base = self.kin.pan_xy
        cubes = [self.world.cube(c)[0][:2] for c in self.names]
        spots = [base + r * np.array([np.cos(a), np.sin(a)]) for r in np.linspace(0.21, 0.27, 7)
                 for a in np.deg2rad(np.arange(-20, 65, 3))]
        spots = [p for p in spots if min(np.linalg.norm(p - c) for c in cubes) >= PILE_ROOM_M]
        if not spots:
            raise Unreachable("no room for the stack")
        wanted = base + PILE_REACH_M * np.array([np.cos(PILE_HEADING), np.sin(PILE_HEADING)])
        return min(spots, key=lambda p: np.linalg.norm(p - wanted))

    def plan_level(self, cube, level, at=None, spot=None):
        """Choose the tilt for one cube: the smallest that can lift, carry and place it.

        ``at``: plan for the cube squared up at this point instead of where it is.
        ``spot``: set it down here on the table, with a tilted tool, instead of on the stack."""
        centre, yaws = self.world.cube(cube)
        aside, spot = spot is not None, self.spot if spot is None else spot
        if at is not None:
            centre = np.r_[at, centre[2]]
        seat = level * CUBE + CUBE / 2 + 0.001 + GRASP_DZ
        carry = max(seat + 0.02, PILE_CLEAR_M)
        base = self.kin.pan_xy
        way = spot - base
        away = np.arctan2(*(centre[:2] - base)[::-1]) - np.arctan2(way[1], way[0])
        turn = np.sign(wrap(away) or -1) * PILE_SWING
        gate = base + np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]) @ way
        self.seat, self.radial, self.only = seat, None, None
        reach = np.linalg.norm(centre[:2] - base)
        grasp = centre + [0, 0, GRASP_DZ]
        slack = way / np.linalg.norm(way) * 0.004   # room for the last centring moves
        vertical = level < 2 and at is None and not aside and reach >= PILE_NEAR_M[0]
        for yaw in sorted(yaws, key=lambda y: abs(wrap(y - self.radial_yaw_at(spot)))) if vertical else ():
            end = spot + self.jaw_shift(yaw, 0.0)
            points = [grasp, np.r_[centre[:2], carry]] + [np.r_[end + d, z] for d in (0, slack) for z in (seat, carry)]
            if all(self.kin.ik(grasp_frame(p, yaw), self.q) is not None for p in points):
                self.only, self.route = yaw, [np.r_[end, carry]]
                return True
        for tilt in PILE_TILTS if reach >= PILE_NEAR_M[1] else ():
            for flip in (1, -1):
                self.radial = (flip, tilt)
                shift = self.jaw_shift(self.radial_yaw(spot), tilt)
                end = spot + shift
                self.route = [np.r_[end, carry]] if aside else [np.r_[gate, carry], np.r_[end, carry]]
                # Most tilts fail at one end already, which is quick to see.
                if not (self.touches(np.r_[end + slack, seat]) and self.touches(grasp)):
                    continue
                if self.follows([grasp + self.approach(self.radial_yaw(grasp), tilt, 0.03), grasp,
                                 np.r_[centre[:2], PILE_CLEAR_M], *self.route,
                                 np.r_[end + slack, carry], np.r_[end + slack, seat]]):
                    return True
        self.radial = None
        return False

    def touches(self, point):
        """Whether the tilted tool reaches one point. Remembered, as planning asks again and again."""
        key = (*np.round(point, 4), *self.radial)
        if key not in self.known:
            pose = grasp_frame(point, self.radial_yaw(point), self.radial[1])
            self.known[key] = any(self.kin.ik(pose, seed) is not None for seed in (self.home, PILE_SEED_DEG))
        return self.known[key]

    def reaches(self, point, yaw):
        """The same for a vertical tool at a given jaw yaw."""
        key = (*np.round(point, 4), round(float(wrap(yaw)), 3))
        if key not in self.known:
            self.known[key] = self.kin.ik(grasp_frame(point, yaw), self.home) is not None
        return self.known[key]

    def jaw_shift(self, yaw, tilt):
        """Grasp centre minus held cube, horizontally: the jaws hold a cube off their middle."""
        return -(down_rotation(yaw, tilt) @ self.world.held_offset)[:2]

    def radial_yaw_at(self, point):
        base = self.kin.pan_xy
        return np.arctan2(point[1] - base[1], point[0] - base[0]) + np.pi / 2

    def follows(self, points):
        q = self.home
        for a, b in zip([points[0], *points], points):
            for point in self.radial_path(a, b, 0.03):
                q = self.kin.ik(grasp_frame(point, self.radial_yaw(point), self.radial[1]), q)
                if q is None:
                    return False
        return True

    def prepare(self, cube, level, again=False, fetched=False):
        """Plan a cube's carry. If a tilted tool cannot grasp it where it lies, or its faces would
        not meet the jaws, first set it down squared up, near by or where the tool reaches.

        ``again``: a grasp of this cube has just failed, so set it down afresh in any case.
        ``fetched``: the cube has just been brought closer."""
        centre, yaws = self.world.cube(cube)
        planned = self.plan_level(cube, level)
        if planned and not again and (self.radial is None or
                        min(abs(wrap(y - self.radial_yaw(centre))) for y in yaws) < PILE_SQUARE):
            return True
        aligned = min(abs(wrap(y - self.radial_yaw_at(centre) - k)) for y in yaws
                      for k in (0, np.pi)) < PILE_SQUARE
        off = min(abs(wrap(y - self.radial_yaw_at(centre) - k)) for y in yaws for k in (0, np.pi))
        if not self.turn(cube, centre) and (again or off > PILE_FETCH or not planned) and not fetched:
            near = [p for p in self.free_spots(cube) if self.turn(cube, p, start=p)]
            for spot in near[:PILE_OPTIONS]:
                if self.plan_level(cube, 0, spot=spot):
                    self.loose = True
                    moved = yield from self.slide(cube, spot)
                    self.loose = False
                    if not moved:
                        return False
                    yield from self.look_again(cube)
                    return (yield from self.prepare(cube, level, fetched=True))
        spots = ([centre[:2]] if planned else []) + self.free_spots(cube)
        spots = list(islice((p for p in spots if self.plan_level(cube, level, at=p) and self.radial is not None),
                            PILE_OPTIONS))
        for spot in spots:
            move = self.turn(cube, spot)
            if move:
                return (yield from self.shift(cube, *move)) and self.plan_level(cube, level)
        # A vertical tool cannot set the cube down that far out, but a tilted one can.
        for spot in spots:
            if aligned and not again and self.plan_level(cube, 0, spot=spot):
                return (yield from self.slide(cube, spot)) and self.plan_level(cube, level)
        for spot in spots:
            for middle in self.free_spots(cube):
                move = self.turn(cube, middle)
                if move and self.plan_level(cube, 0, at=middle, spot=spot):
                    self.log.append(f"{cube} moves out in two steps")
                    return ((yield from self.shift(cube, *move)) and self.plan_level(cube, 0, spot=spot) and
                            (yield from self.slide(cube, spot)) and self.plan_level(cube, level))
        if not planned:
            raise Unreachable(f"{cube} to level {level + 1}")
        self.log.append(f"{cube} is too far to square up")
        return self.plan_level(cube, level)

    def clear_site(self, stacked):
        """Move cubes for the upper levels away from the site: later the gripper would hit the stack."""
        for level, cube in enumerate(self.names):
            if level <= max(PILE_TALL, stacked) or np.linalg.norm(self.world.cube(cube)[0][:2] - self.spot) >= PILE_CLOSE_M:
                continue
            # Best where its later carry works from; else anywhere out of the way.
            moves = [(p, m) for p in self.free_spots(cube, stacked, berth=PILE_CLOSE_M)
                     for m in [self.turn(cube, p)] if m]
            moves.sort(key=lambda pm: not self.plan_level(cube, level, at=pm[0]))
            if moves:
                self.log.append(f"clearing {cube}")
                if not (yield from self.shift(cube, *moves[0][1])):
                    yield from self.joint_move(self.home)

    def free_spots(self, cube, stacked=None, berth=None):
        """Table points where a cube can be set aside, nearest to ``cube`` first.

        ``stacked``: how many cubes already stand on the stack, by default all below this one."""
        stacked = self.names.index(cube) if stacked is None else stacked
        berth = PILE_BERTH_M[stacked > PILE_TALL] if berth is None else berth
        keep = [self.world.cube(c)[0][:2] for c in self.names[stacked:] if c != cube]
        pan, here = self.kin.pan_xy, self.world.cube(cube)[0][:2]
        spots = [pan + r * np.array([np.cos(a), np.sin(a)]) for r in np.arange(PILE_NEAR_M[1] + 0.005, 0.306, 0.015)
                 for a in np.deg2rad(np.arange(-24, 55, 6))]
        spots = [p for p in spots if p[1] >= PILE_SIDE_M and np.linalg.norm(p - self.spot) >= berth and
                 all(np.linalg.norm(p - k) >= PILE_GAP_M for k in keep)]
        return sorted(spots, key=lambda p: np.linalg.norm(p - here))

    def look_again(self, cube):
        """Swing fully out of view and find a cube that may have moved."""
        yield from self.joint_move(self.home + LOOK_DEG)
        yield from self.wait(8)
        if not self.world.privileged:
            self.world.relocate(cube)

    def turn(self, cube, spot, start=None):
        """Arguments for ``shift`` that leave the cube squared up at ``spot``, or None out of reach.

        ``start``: ask as if the cube were here, at an unknown angle."""
        centre, yaws = self.world.cube(cube)
        spot = spot[:2]
        if start is not None:
            centre, yaws = np.r_[start, centre[2]], self.radial_yaw_at(start) + np.pi / 4 * np.arange(4)
        here, up = centre + [0, 0, GRASP_DZ], np.array([0, 0, PILE_CLEAR_M - CUBE / 2 - GRASP_DZ])
        goal, facing = np.r_[spot, here[2]], self.radial_yaw_at(spot)
        reach = self.reaches
        ends = [t for t in facing + np.pi / 2 * np.arange(4)
                for shift in [np.r_[self.jaw_shift(t, 0.0), 0]]
                if reach(goal + shift, t) and reach(goal + up + shift, t)]
        pairs = [(y, t) for y in yaws if ends and reach(here, y) and reach(here + up, y) for t in ends]
        if not pairs:
            return None
        yaw, turned = min(pairs, key=lambda e: abs(wrap(e[0] - e[1])))
        return yaw, goal, wrap(turned)

    def slide(self, cube, spot):
        """Set a cube down farther out on the table, as planned by ``plan_level``."""
        if not (yield from self.pick(cube)):
            return False
        yield from self.set_down(cube, 0, spot)
        self.log.append(f"moved {cube} out")
        return True

    def grasped(self, cube="red"):
        """Held squarely: the jaws stay wider open around a cube they caught by its corners."""
        if not super().grasped(cube):
            return False
        if not self.world.privileged:
            opening = float(self.world.state(self.side)[5]) - self.world.jaw_floor[self.side]
            if opening > PILE_SKEW_PCT and not self.loose:
                self.log.append(f"skewed grasp of {cube}, jaws {opening:.0f}% open")
                return False
        return True

    def shift(self, cube, yaw, goal, turned):
        """Move a cube on the table with a vertical tool, leaving its faces at yaw ``turned``."""
        self.radial = None
        if not (yield from self.pick(cube, only=yaw)):
            return False
        here = self.centre()
        yield from self.line([*here[:2], PILE_CLEAR_M], step_m=0.003)
        above = np.r_[goal[:2] + self.jaw_shift(turned, 0.0), PILE_CLEAR_M]
        joints = next((q for seed in (self.q, self.home) for q in [self.kin.ik(grasp_frame(above, turned), seed)]
                       if q is not None), None)
        if joints is None:
            raise Unreachable(f"turning {cube}")
        yield from self.joint_move(joints)
        self.yaw = turned
        yield from self.settle(12)
        offset = self.centre() - self.held(cube)
        rest = np.r_[goal[:2], CUBE / 2 + 0.001]
        yield from self.line(rest + offset + [0, 0, 0.01])
        yield from self.line(rest + offset, step_m=SLOW_M)
        yield from self.settle(12)
        self.trace(f"squared up {cube}")
        yield from self.gripper(OPEN_PCT, 10)
        self.world.expect(cube, rest, [turned + k * np.pi / 2 for k in range(4)])
        yield from self.retreat(0.003)
        yield from self.joint_move(self.home)
        yield from self.wait(6)
        return True

    def place(self, cube, level):
        """Carry a cube to the top of the stack. Returns False when it cannot be grasped."""
        for attempt in range(PILE_TRIES):
            if not (yield from self.prepare(cube, level, again=attempt > 0)):
                self.log.append(f"no plan for {cube} after moving it")
                continue
            self.log.append(f"{cube} level {level + 1} tilt {np.degrees(self.radial[1]) if self.radial else 0:.0f}")
            if (yield from self.pick(cube, attempts=1, only=self.only)):
                break
            yield from self.look_again(cube)
        else:
            return False
        # Centre on the bottom cube, but never far off the cube directly below.
        aim = self.spot
        if level:
            lean = self.spot - self.top
            aim = self.top + lean * min(1.0, PILE_LEAN_M / max(np.linalg.norm(lean), 1e-9))
        yield from self.set_down(cube, level, aim)
        return True

    def set_down(self, cube, level, aim):
        """Bring the held cube along the planned route, lower it at ``aim`` (xy), let go and leave."""
        here = self.centre()
        yield from self.line([*here[:2], PILE_CLEAR_M], step_m=0.003)
        for point in self.route:
            yield from self.line(point)
        yield from self.wait(6)
        yield from self.settle()
        if self.world.privileged and not self.world.holding(self.side, cube):
            # Lost on the way. Its true position is on the table: go back for it, do not chase it.
            self.log.append(f"dropped {cube} on the way")
            for point in self.route[-2::-1]:
                yield from self.line(point)
            yield from self.joint_move(self.home)
            return
        for _ in range(4):
            error = aim - self.held(cube)[:2]
            if np.linalg.norm(error) < 0.001:
                break
            yield from self.line(self.centre() + [*error, 0], step_m=SLOW_M)
            yield from self.wait(4)
        offset = self.centre() - self.held(cube)
        rest = level * CUBE + CUBE / 2
        yield from self.line(np.r_[aim, rest + (PILE_DROP_M if level else 0)] + offset, step_m=SLOW_M)
        yield from self.settle(10)
        self.touching = True
        self.trace(f"placed {cube}")
        yield from self.gripper(OPEN_PCT, 12)
        yield from self.wait(4)
        self.trace(f"opened {cube}")
        # One jaw still touches the cube. Centre the open jaws on it before backing off.
        yield from self.line(self.centre() - np.r_[self.jaw_shift(self.yaw, self.tilt), 0], step_m=SLOW_M)
        yield from self.wait(4)
        self.trace(f"freed {cube}")
        self.touching = False
        self.world.expect(cube, np.r_[aim, rest], [self.yaw + k * np.pi / 2 for k in range(4)])
        yield from self.retreat(0.002)
        if self.radial is not None:
            yield from self.line(self.route[0])
        yield from self.joint_move(self.home)
        yield from self.wait(6)
        self.trace(f"left {cube}")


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
        self.radial = None
        if not self.world.privileged:
            centre, yaws = self.world.cube(cube)
            needed = [centre + [0, 0, GRASP_DZ], centre + [0, 0, GRASP_DZ + 0.03], *then]
            if not any(all(self.kin.ik(grasp_frame(p, yaw), self.q) is not None for p in needed) for yaw in yaws):
                for carry in (0.07, 0.055):
                    if self.plan_radial(centre, goal, CUBE / 2 + GRASP_DZ, carry):
                        self.log.append(f"tilted carry {np.degrees(self.radial[1]):.0f} deg")
                        break
        if not (yield from self.pick(cube, avoid=others[0] if others else None, then=then)):
            return False
        here = self.centre()
        if self.radial is None:
            up = self.reachable_height(here[:2], self.yaw, here[2], here[2] + 0.03)
            yield from self.line([here[0], here[1], up], step_m=0.003)
            yield from self.level()
            top = self.reachable_height(goal, self.yaw, 0.03, 0.06) or 0.03
            yield from self.transfer(goal, top, min(0.03, up))
        else:
            yield from self.line([*here[:2], carry], step_m=0.003)
            yield from self.line([*goal, carry])
        self.cleared = True   # only now is the shared zone free for the other arm
        offset = self.centre() - self.held(cube)
        resting = np.r_[goal, CUBE / 2 + 0.002] + offset
        yield from self.line(resting + [0, 0, 0.01])
        yield from self.line(resting, step_m=SLOW_M)
        yield from self.wait(3)
        yield from self.settle(12)
        yield from self.gripper(OPEN_PCT, 8)
        # The cube now rests where it was set down, its faces aligned with the jaws.
        self.world.expect(cube, np.r_[goal, CUBE / 2], [self.yaw + k * np.pi / 2 for k in range(4)])
        yield from self.retreat(0.003)
        return True

    def _episode(self):
        while not self.started:
            yield self._action()
        for job in self.jobs:
            if not self.world.privileged:
                self.world.relocate(job[1])   # the other arm may have nudged it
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


EXPERTS = {"lift": LiftExpert, "stack": StackExpert, "swap": SwapExpert, "sort": SortExpert, "pile": PileExpert}
