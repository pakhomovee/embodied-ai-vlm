"""Home Wall: copy a wall of one to four adjacent piles, each one to four cubes high.

Sixteen cubes are used: up to eight form the reference wall, the other eight (two per colour) lie loose.
Columns run chair-left to chair-right (+y to -y), bottom first, as in the Home Copy contract. Poses are read
here only to score and to disturb an episode, never by the controller.
"""
import numpy as np
import sapien

from .home_copy import COPY, EDGE, MODEL, START, SUPPLY, HomeCopy
from .home_copy_task import ARMS, COLOURS, HZ, HomeCopyTask, solid_contacts

MAX_COLUMNS, MAX_HEIGHT = 4, 4
SECONDS_TO_LOOK, SECONDS_PER_CUBE, SECONDS_PER_REPAIR = 20, 30, 60
# A finished wall: every cube within these of the one below and of its neighbour, in mm and degrees.
SITE_MM, LEVEL_MM, OFFSET_MM = 15.0, 4.0, 6.0
GAP_MM, STEP_MM, TURN_DEG, MOVED_MM = 5.0, 6.0, 10.0, 10.0
DISTURBANCES = ("none", "nudge", "knock")


def wall(rng, columns=None, heights=None):
    """Random pile heights (unless given) and colours, with at most eight cubes and two per colour."""
    if heights is not None:
        if not 1 <= len(heights) <= MAX_COLUMNS or min(heights) < 1 or max(heights) > MAX_HEIGHT or sum(heights) > 8:
            raise ValueError("Use one to four piles of one to four cubes, eight in all")
        colours = [str(c) for c in rng.permutation(np.repeat(COLOURS, 2))]
        return [[colours.pop() for _ in range(h)] for h in heights]
    n = int(rng.integers(2, MAX_COLUMNS + 1)) if columns is None else columns
    while True:
        heights = rng.integers(1, MAX_HEIGHT + 1, n)
        if heights.sum() <= 2 * len(COLOURS):
            break
    colours = [str(c) for c in rng.permutation(np.repeat(COLOURS, 2))]
    return [[colours.pop() for _ in range(h)] for h in heights]


def layout(seed, columns=None, *, heights=None, target=None, place_mm=4.0, turn_deg=8.0, reference_mm=2.0):
    """Blocks, yaws and the wall to copy."""
    rng = np.random.default_rng([seed, 77])
    target = wall(rng, columns, heights) if target is None else target
    blocks, yaws = [], []
    for colour, (x, y) in zip(rng.permutation(np.repeat(COLOURS, 2)), SUPPLY, strict=True):
        dx, dy = rng.uniform(-place_mm, place_mm, 2)
        blocks.append((str(colour), x + dx, y + dy, 0))
        yaws.append(rng.uniform(-turn_deg, turn_deg))
    dx, dy = rng.uniform(-reference_mm, reference_mm, 2)
    for i, pile in enumerate(target):
        for level, colour in enumerate(pile):
            blocks.append((colour, MODEL[0] + dx, MODEL[1] + dy + ((len(target) - 1) / 2 - i) * EDGE, level))
            yaws.append(0.0)
    return blocks, yaws, target


class HomeWallTask(HomeCopyTask):
    def __init__(self, seed, columns=None, *, heights=None, target=None, arm="refined", disturb="none", samples=1, visuals=True,
                 **placement):
        if disturb not in DISTURBANCES:
            raise ValueError(f"Choose a disturbance from {DISTURBANCES}")
        if target is not None and (not 1 <= len(target) <= MAX_COLUMNS or not all(1 <= len(p) <= MAX_HEIGHT for p in target)
                                   or any(sum(target, []).count(c) > 2 * (c in COLOURS) for c in sum(target, []))):
            raise ValueError("Use one to four piles of one to four cubes, at most two of each colour")
        blocks, yaws, self.target = layout(seed, columns, heights=heights, target=target, **placement)
        with solid_contacts():
            self.sim = HomeCopy(blocks, start=START, yaw_deg=yaws, visuals=visuals, config=ARMS[arm])
        self.samples, self.control_hz = samples, HZ
        self.colours = [b[0] for b in blocks]
        self.sim.step(ticks=self.sim.hz)
        self.reference = [c.pose.p.copy() for c in self.sim.cubes[8:]]
        self.steps, self.still, self.reason = 0, 0, None
        self.disturb, self.disturbed = disturb, None
        self.rng = np.random.default_rng([seed, 78])
        count = sum(map(len, self.target))
        self.disturb_at = int(self.rng.integers(1, count)) if count > 1 else 1   # standing cubes at the time
        self.max_steps = HZ * (SECONDS_TO_LOOK + SECONDS_PER_CUBE * count + SECONDS_PER_REPAIR * (disturb != "none"))

    def step(self, action):
        observation, info = super().step(action)
        if self.disturb != "none" and self.disturbed is None and self.reason is None:
            self._disturb(info)
        return observation, info

    def _disturb(self, info):
        """Once, while the arm is away: shift a standing cube, or throw it off the wall."""
        if info["cubes_correct"] < self.disturb_at or self.sim.state[0] < 60 and self.sim.state[0] > -60:
            return
        if self.touched():
            return
        tops = [pile[-1] for pile in info["order"] if pile]
        i = int(self.rng.choice(tops))
        pose, body = self.sim.cubes[i].pose, self._body(i)
        p, yaw = pose.p.copy(), np.arctan2(*pose.to_transformation_matrix()[[1, 0], 0])
        if self.disturb == "nudge":
            p[0] += self.rng.choice([-1, 1]) * self.rng.uniform(.007, .010)
            yaw += np.radians(self.rng.choice([-1, 1]) * self.rng.uniform(12, 20))
        else:   # lands on the table in front of or beside the wall
            n = len(self.target)
            side = self.rng.choice([-1, 1])
            p = np.array([COPY[0] - self.rng.uniform(34, 50), COPY[1] + self.rng.uniform(-30, 30), EDGE / 2 + 1]) / 1000 \
                if self.rng.random() < .5 else \
                np.array([COPY[0] + self.rng.uniform(-12, 8), COPY[1] + side * (n / 2 * EDGE + self.rng.uniform(24, 34)),
                          EDGE / 2 + 1]) / 1000
            yaw = self.rng.uniform(-np.pi / 4, np.pi / 4)
        self.sim.cubes[i].pose = sapien.Pose(p, [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        body.linear_velocity = body.angular_velocity = np.zeros(3)
        body.wake_up()
        self.disturbed = dict(step=self.steps, cube=self.colours[i], kind=self.disturb)

    def score(self):
        """Match standing cubes with the slots of the best-fitting wall near the copy site."""
        poses = [c.pose for c in self.sim.cubes[:8]]
        at = np.array([p.p for p in poses]) * 1000
        axes = np.array([p.to_transformation_matrix()[:3, :3] for p in poses])
        level = np.round(at[:, 2] / EDGE - .5).astype(int)
        flat = np.abs(axes[:, 2]).max(1) > np.cos(np.radians(5))
        side = np.array([a[:, np.argmin(np.abs(a[2]))] for a in axes])   # a horizontal edge direction
        turn = np.abs((np.degrees(np.arctan2(side[:, 1], side[:, 0])) + 45) % 90 - 45)
        seated = flat & (np.abs(at[:, 2] - (level + .5) * EDGE) < LEVEL_MM)
        n, piles = len(self.target), []
        for i in range(n):
            slot = np.array([COPY[0], COPY[1] + ((n - 1) / 2 - i) * EDGE])
            below, pile = slot, []
            for z in range(MAX_HEIGHT + 1):
                near = [k for k in range(8) if seated[k] and level[k] == z and not any(k in p for p in piles)
                        and np.linalg.norm(at[k, :2] - below) < (OFFSET_MM if z else SITE_MM)]
                if not near:
                    break
                pile.append(min(near, key=lambda k: np.linalg.norm(at[k, :2] - below)))
                below = at[pile[-1], :2]
            piles.append(pile)
        names = [[self.colours[k] for k in p] for p in piles]
        correct = sum(next((z for z, (a, b) in enumerate(zip(p, t)) if a != b), min(len(p), len(t)))
                      for p, t in zip(names, self.target))
        complete = names == self.target
        gaps, steps, turns = [0.0], [0.0], [0.0]
        for p, q in zip(piles, piles[1:]):
            for a, b in zip(p, q):
                gaps.append(at[a, 1] - at[b, 1] - EDGE)
                steps.append(abs(at[a, 0] - at[b, 0]))
        turns += [turn[k] for p in piles for k in p]
        tidy = max(gaps) <= GAP_MM and max(steps) <= STEP_MM and max(turns) <= TURN_DEG
        used = {k for p in piles for k in p}
        still = all(np.linalg.norm(self._body(k).linear_velocity) < .01 for k in used)
        resting = complete and tidy and still and not self.touched() & used
        moved = max((np.linalg.norm(c.pose.p - p) for c, p in zip(self.sim.cubes[8:], self.reference)), default=0) * 1000
        return dict(stack=names, cubes_correct=correct, complete=complete, tidy=bool(tidy), resting=bool(resting),
                    reference_moved=bool(moved > MOVED_MM), order=piles, gap_mm=round(float(max(gaps)), 1),
                    step_mm=round(float(max(steps)), 1), turn_deg=round(float(max(turns)), 1))
