import unittest
from itertools import combinations

import numpy as np
import sapien

from so101.config import compose_run
from so101.policy.scripted.expert import PileExpert
from so101.simulator.pile_env import PileEnv, names_for, prompt_for, target_from


class PileTest(unittest.TestCase):
    def make(self, cubes):
        env = PileEnv(compose_run("pile_env", [f"cubes={cubes}"]))
        env.capture_images = False
        self.addCleanup(env.close)
        return env

    def stack(self, env, order):
        for level, role in enumerate(order):
            body = env.cubes[role].body
            body.entity.pose = sapien.Pose([.25, .30, .03 * level])
            body.linear_velocity = body.angular_velocity = np.zeros(3)
        hold = env.drives["right"].read()
        for _ in range(90):   # a hand-made stack takes a while to come to rest
            *_, info = env.step(hold)
            if env.done:
                break
        return info

    def test_prompt_round_trip(self):
        target = ("red", "blue", "red", "green")
        self.assertEqual(target_from(prompt_for(target)), target)
        self.assertEqual(names_for(target), ("red", "blue", "red_2", "green"))
        for bad in ("stack the red cube on the green cube", prompt_for(("red", "pink"))):
            with self.assertRaises(ValueError):
                target_from(bad)

    def test_height_is_limited(self):
        for cubes in (1, 7):
            with self.assertRaises(ValueError):
                PileEnv(compose_run("pile_env", [f"cubes={cubes}"]))

    def test_reset_is_repeatable_and_spread_out(self):
        for cubes in (4, 6):
            env = self.make(cubes)
            _, first = env.reset(seed=5)
            env.reset(seed=6)
            _, again = env.reset(seed=5)
            self.assertEqual(first, again)
            for seed in range(10):
                env.reset(seed=seed)
                self.assertEqual(len(env.target), cubes)
                self.assertEqual(len(set(env.target)), 4)
                centres = [c.pose.p for c in env.cubes.values()]
                self.assertTrue(all(abs(p[2] - .015) < .001 for p in centres))
                self.assertTrue(all(np.linalg.norm((a - b)[:2]) > .063 for a, b in combinations(centres, 2)))
                info, reason = env.measure()
                self.assertIsNone(reason)
                self.assertEqual(info["levels_correct"], 0)

    def test_only_the_requested_order_scores(self):
        env = self.make(4)
        env.reset(seed=3)
        self.assertEqual(self.stack(env, env.roles)["reason"], "success")
        env.reset(seed=3)
        info = self.stack(env, env.roles[::-1])
        self.assertIsNone(info["reason"])
        self.assertEqual(len(info["stack"]), 4)
        env.reset(seed=3)
        self.assertIsNone(self.stack(env, env.roles[:3])["reason"])

    def test_cubes_of_one_colour_are_interchangeable(self):
        env = self.make(6)
        env.reset(seed=3)
        twin = next(r for r in env.roles if r.endswith("_2"))
        swap = {twin: twin[:-2], twin[:-2]: twin}
        self.assertEqual(self.stack(env, [swap.get(r, r) for r in env.roles])["reason"], "success")

    def test_expert_completes_the_task(self):
        env = self.make(4)
        env.reset(seed=1)
        expert = PileExpert()
        expert.reset(env)
        while not env.done:
            *_, info = env.step(expert.act())
        self.assertEqual(info["reason"], "success", expert.log)


if __name__ == "__main__":
    unittest.main()
