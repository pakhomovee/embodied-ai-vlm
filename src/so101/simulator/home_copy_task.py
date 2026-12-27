"""Episodes for Home Copy: a random reference tower, slightly misplaced cubes, and a success check.

The controller sees the masked phone view, the wrist view and the joint readings. Poses are used here
only to place cubes and to score the result.
"""
from contextlib import contextmanager

import numpy as np
import sapien

from .home_copy import CONFIG, COPY, EDGE, MODEL, PHYSICAL, PILOT, REFINED, START, SUPPLY, HomeCopy

HZ = 30
TICKS = HomeCopy.hz // HZ
COLOURS = ("red", "green", "blue", "yellow")
SECONDS_PER_CUBE, SECONDS_TO_LOOK = 24, 12
HOLD_S = 0.5
ARMS = {"pilot": PILOT, "refined": REFINED, "physical": PHYSICAL, "original": CONFIG}   # newest calibration first
LEVEL_MM, OFFSET_MM, SITE_MM, MOVED_MM = 4.0, 12.0, 20.0, 10.0


class LazyViews(dict):
    """Renders a view only when it is read."""
    def __init__(self, sim, samples):
        super().__init__(state=sim.state.copy(), t=sim.tick / sim.hz)
        self.sim, self.samples = sim, samples

    def __missing__(self, key):
        if key not in ("phone", "wrist"):
            raise KeyError(key)
        if key == "phone" or self.sim._wrist_stream is not None:
            self.update({k: v for k, v in self.sim.observe(samples=self.samples).items() if k in ("phone", "wrist", "phone_t", "wrist_t")})
        else:
            self["wrist"] = self.sim.render("wrist", self.samples)
        return self[key]


def layout(seed, levels, *, place_mm=4.0, turn_deg=8.0, reference_mm=2.0):
    """Blocks, yaws and the tower to copy. Loose cubes lie up to ``place_mm`` and ``turn_deg`` off."""
    rng = np.random.default_rng(seed)
    supply = list(rng.permutation(np.repeat(COLOURS, 2)))
    pole = [str(c) for c in rng.permutation(np.repeat(COLOURS, 2))[:levels]]
    blocks, yaws = [], []
    for colour, (x, y) in zip(supply, SUPPLY, strict=True):
        dx, dy = rng.uniform(-place_mm, place_mm, 2)
        blocks.append((str(colour), x + dx, y + dy, 0))
        yaws.append(rng.uniform(-turn_deg, turn_deg))
    dx, dy = rng.uniform(-reference_mm, reference_mm, 2)
    for level, colour in enumerate(pole):
        blocks.append((colour, MODEL[0] + dx, MODEL[1] + dy, level))
        yaws.append(0.0)
    return blocks, yaws, pole


@contextmanager
def solid_contacts():
    """Build scenes without PhysX's persistent contact manifold (PCM).

    With it, a cube released just above another now and then falls straight through, with no contact
    reported: 22 of 3000 drops without a robot, on every arm calibration, against 0 of 3900 without it.
    The setting is read when a scene is created, so the process default is restored afterwards.
    """
    before, local = sapien.physx.get_scene_config(), sapien.physx.get_scene_config()
    local.enable_pcm = False
    sapien.physx.set_scene_config(local)
    try:
        yield
    finally:
        sapien.physx.set_scene_config(before)


class HomeCopyTask:
    def __init__(self, seed, levels=4, *, arm="refined", samples=1, visuals=True, timed_cameras=False,
                 station_config=None, root_pose=None, control_hz=HZ, **placement):
        if not isinstance(control_hz, int) or not 1 <= control_hz <= HomeCopy.hz:
            raise ValueError("Control frequency must be an integer between 1 and the physics rate")
        self.control_hz = control_hz
        blocks, yaws, self.target = layout(seed, levels, **placement)
        config = ARMS[arm] if station_config is None else station_config
        with solid_contacts():
            self.sim = HomeCopy(blocks, start=START, yaw_deg=yaws, visuals=visuals, config=config,
                                timed_phone=timed_cameras, timed_wrist=timed_cameras)
        if root_pose is not None:
            self.sim.arm.root_pose = root_pose
        self.samples = samples
        self.colours = [b[0] for b in blocks]
        self.sim.step(ticks=self.sim.hz)
        self.reference = [c.pose.p.copy() for c in self.sim.cubes[8:]]
        self.steps, self.still, self.reason = 0, 0, None
        self.max_steps = self.control_hz * (SECONDS_TO_LOOK + SECONDS_PER_CUBE * levels)

    def observe(self):
        return LazyViews(self.sim, self.samples)

    def step(self, action):
        if self.reason:
            raise RuntimeError("The episode is over")
        # Alternate whole physics steps for rates such as 26 Hz. Keep the same wall-time deadlines.
        period = self.sim.hz / self.control_hz
        ticks = round((self.steps + 1) * period) - round(self.steps * period)
        self.sim.step(action, ticks=ticks)
        self.steps += 1
        info = self.score()
        self.still = self.still + 1 if info["complete"] and info["resting"] else 0
        if info["reference_moved"]:
            self.reason = "reference moved"
        elif self.still >= HOLD_S * self.control_hz:
            self.reason = "success"
        elif self.steps >= self.max_steps:
            self.reason = "timeout"
        return self.observe(), info

    def touched(self):
        """Loose cubes in contact with the arm."""
        bodies = {c.entity if hasattr(c, "entity") else c: i for i, c in enumerate(self.sim.cubes[:8])}
        links = {link.entity for link in self.sim.arm.links}
        out = set()
        for contact in self.sim.scene.get_contacts():
            a, b = (body.entity for body in contact.bodies)
            if not any(p.separation < 2e-4 for p in contact.points):
                continue
            for cube, other in ((a, b), (b, a)):
                if cube in bodies and other in links:
                    out.add(bodies[cube])
        return out

    def score(self):
        """Follow the stack up from the copy site and compare it with the reference."""
        at = np.array([c.pose.p for c in self.sim.cubes[:8]]) * 1000
        below, stack = np.array(COPY, float), []
        for level in range(8):
            near = [i for i in range(8) if i not in stack and abs(at[i, 2] - (level + .5) * EDGE) < LEVEL_MM
                    and np.linalg.norm(at[i, :2] - below) < (OFFSET_MM if level else SITE_MM)]
            if not near:
                break
            stack.append(min(near, key=lambda i: np.linalg.norm(at[i, :2] - below)))
            below = at[stack[-1], :2]
        names = [self.colours[i] for i in stack]
        correct = next((k for k, (a, b) in enumerate(zip(names, self.target)) if a != b),
                       min(len(names), len(self.target)))
        complete = names == self.target
        resting = complete and not self.touched() & set(stack) and all(
            np.linalg.norm(self._body(i).linear_velocity) < .01 for i in stack)
        moved = max(np.linalg.norm(c.pose.p - p) for c, p in zip(self.sim.cubes[8:], self.reference)) * 1000
        return dict(stack=names, levels_correct=correct, complete=complete, resting=bool(resting),
                    reference_moved=bool(moved > MOVED_MM), order=stack)

    def _body(self, i):
        return self.sim.cubes[i].find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
