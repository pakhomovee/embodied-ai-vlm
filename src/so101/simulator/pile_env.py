"""Right-arm stacking of two to six scattered cubes in a requested colour order.

Scene: ``cubes`` 3 cm cubes in red, yellow, green and blue lie apart on the table. Stacks of up
to four use each colour at most once; taller ones repeat colours as evenly as possible.
Goal: the prompt lists the colours from bottom to top. Cubes of one colour are interchangeable.
Success: every cube stands in one stack in that order, the bottom one on the table, all
released by the arm and still for ``dwell_s``. The stack may stand anywhere on the table.
"""
from itertools import combinations
from math import ceil

import numpy as np

from so101.config import compose_run
from .cube_env import CubeEnv, pose_list, sample_pose

MAX_CUBES = 6   # the height the policy can reach with room to spare
COLOURS = ("red", "yellow", "green", "blue")
PROMPT = "stack the cubes from bottom to top: "


def prompt_for(target):
    return PROMPT + ", ".join(target)


def target_from(prompt):
    """The colour order a prompt asks for, bottom first."""
    target = tuple(prompt.removeprefix(PROMPT).split(", "))
    if not prompt.startswith(PROMPT) or len(target) < 2 or not set(target) <= set(COLOURS):
        raise ValueError(f"Not a stacking prompt: {prompt}")
    return target


def names_for(target):
    """One name per cube, such as red, blue, red_2. The part before "_" is the colour."""
    seen, names = {}, []
    for colour in target:
        seen[colour] = seen.get(colour, 0) + 1
        names.append(colour if seen[colour] == 1 else f"{colour}_{seen[colour]}")
    return tuple(names)


class PileEnv(CubeEnv):
    task = "pile"

    def __init__(self, config=None):
        config = compose_run("pile_env") if config is None else config
        if not 2 <= config.cubes <= MAX_CUBES:
            raise ValueError(f"Stack between 2 and {MAX_CUBES} cubes")
        if config.max_steps is None:
            config.max_steps = config.steps_per_cube * config.cubes
        super().__init__(config, ("right",), PROMPT)
        self.required_ticks = ceil(config.dwell_s * self.station.scene.physics_hz)

    def close(self):
        self.arm_links = set()
        super().close()

    def spawn(self, seed):
        # A separate stream, so the target does not depend on the placement attempts.
        rng = np.random.default_rng([seed, 4])
        whole, extra = divmod(self.config.cubes, len(COLOURS))
        colours = [*COLOURS * whole, *rng.choice(COLOURS, extra, replace=False)]
        self.target = tuple(str(c) for c in rng.permutation(colours))
        self.prompt = prompt_for(self.target)
        self.roles = names_for(self.target)
        self.stable_ticks = 0
        self.arm_links = set(self.world.right.links + self.world.left.links)
        return {**super().spawn(seed), "target": list(self.target)}

    def placements(self, rng, zone, clearance):
        config = self.config
        region = np.asarray([config.start_low_m, config.start_high_m])
        base = self.world.right.root_pose.p[:2] + [config.shoulder_forward_m, 0]
        near, far = config.start_radius_m
        for attempt in range(1, 65):
            samples = {}
            for role in self.roles:
                for _ in range(200):
                    sample = sample_pose(rng, region, self.half)
                    xy = self.centre(sample[0])
                    if near <= np.linalg.norm(xy - base) <= far and all(
                            np.linalg.norm(xy - self.centre(other[0])) >= config.spacing_m
                            for other in samples.values()):
                        samples[role] = sample
                        break
                else:
                    break
            if len(samples) == len(self.roles):
                yield attempt, samples

    def centre(self, pose):
        return (pose.p + pose.to_transformation_matrix()[:3, 2] * self.half[2])[:2]

    def _settle_start(self, zone, clearance):
        for _ in range(self.config.cube_settle_steps):
            self.world.scene.step()
        cubes = self.cubes.values()
        return (all({other for other, points, _ in self.contacts(c)
                     if any(p.separation <= 1e-5 for p in points)} == {self.table_body} for c in cubes) and
                self.still() and
                all(np.linalg.norm((a.pose.p - b.pose.p)[:2]) >= self.config.spacing_m - .002
                    for a, b in combinations(cubes, 2)))

    def still(self):
        return all(np.linalg.norm(c.body.linear_velocity) <= self.config.stable_linear_m_s and
                   np.linalg.norm(c.body.angular_velocity) <= self.config.stable_angular_rad_s
                   for c in self.cubes.values())

    def _evaluate(self, advance):
        contacts = {role: [] for role in self.roles}
        role_of = {cube.body: role for role, cube in self.cubes.items()}
        for contact in self.world.scene.get_contacts():   # one pass, however many cubes there are
            first, second = contact.bodies
            if first in role_of:
                contacts[role_of[first]].append((second, contact.points, 1))
            if second in role_of:
                contacts[role_of[second]].append((first, contact.points, -1))
        held = [role for role in self.roles if self.grasp(contacts[role])[1]]
        # Follow the supports upward from each cube on the table; keep the tallest stack.
        stack = []
        for bottom in self.roles:
            if not self.supports(contacts[bottom], self.table_body):
                continue
            chain = [bottom]
            while True:
                below = self.cubes[chain[-1]]
                above = [r for r in self.roles if r not in chain and
                         self.cubes[r].pose.p[2] > below.pose.p[2] and
                         self.supports(contacts[r], below.body, below)]
                if len(above) != 1:
                    break
                chain.append(above[0])
            if len(chain) > len(stack):
                stack = chain
        colours = [role.split("_")[0] for role in stack]
        correct = 0
        while correct < len(colours) and colours[correct] == self.target[correct]:
            correct += 1
        released = self.released([c for each in contacts.values() for c in each])
        stable = self.still()
        if advance:
            done = correct == len(self.target) and released and stable
            self.stable_ticks = self.stable_ticks + 1 if done else 0
        low = min(cube.bounds()[0][2] for cube in self.cubes.values())
        reason = None
        if low < -self.station.layout.table_thickness_m:
            reason = "fall"
        elif self.stable_ticks >= self.required_ticks:
            reason = "success"
        return {"object_poses": {r: pose_list(c.body.entity.pose) for r, c in self.cubes.items()},
                "object_centers_m": {r: c.pose.p.tolist() for r, c in self.cubes.items()},
                "target": list(self.target), "stack": stack, "levels_correct": correct if correct > 1 else 0,
                "grasped": bool(held), "held": held, "released": released, "stable": stable,
                "stable_ticks": self.stable_ticks, "required_ticks": self.required_ticks}, reason

    def measure(self):
        return self._evaluate(False)

    def measure_tick(self):
        return self._evaluate(True)
