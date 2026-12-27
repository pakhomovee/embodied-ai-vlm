import unittest

import numpy as np
import sapien

from so101.policy.scripted.expert import SwapExpert
from so101.simulator.swap_env import SwapEnv


class SwapTest(unittest.TestCase):
    def setUp(self):
        self.env = SwapEnv()
        self.env.capture_images = False
        self.addCleanup(self.env.close)

    def place(self, red, green):
        for role, xyz in (("red", red), ("green", green)):
            body = self.env.cubes[role].body
            body.entity.pose = sapien.Pose(xyz)
            body.linear_velocity = body.angular_velocity = np.zeros(3)

    def test_reset_is_a_repeatable_supported_stack(self):
        _, first = self.env.reset(seed=7)
        self.env.reset(seed=8)
        _, again = self.env.reset(seed=7)
        self.assertEqual(first, again)
        low, high = map(np.asarray, self.env.station.layout.zones["right"])
        for seed in range(20):
            self.env.reset(seed=seed)
            red, green = (self.env.cubes[r].pose.p for r in ("red", "green"))
            self.assertAlmostEqual(green[2] - red[2], .03, delta=.001)
            self.assertLess(np.linalg.norm(green[:2] - red[:2]), .0065)
            self.assertTrue(np.all(red[:2] - .015 >= low - 1e-6) and np.all(red[:2] + .015 <= high + 1e-6))
            info, reason = self.env.measure()
            self.assertIsNone(reason)
            self.assertFalse(info["red_supported_by_green"])

    def test_only_the_reversed_stack_scores(self):
        obs, _ = self.env.reset(seed=3)
        hold = obs["state"]["right_arm"]
        base, top = [.30, .14, 0], [.30, .14, .03]

        def advance():
            for _ in range(20):
                *_, info = self.env.step(hold)
                if self.env.done:
                    break
            return info

        self.env.had_grasp = True
        self.place(base, top)  # the starting order
        self.assertEqual(advance()["stable_ticks"], 0)
        self.env.had_grasp = False
        self.place(top, base)  # reversed, but red was never grasped
        self.assertEqual(advance()["stable_ticks"], 0)
        self.env.had_grasp = True
        self.place(top, base)
        self.assertEqual(advance()["reason"], "success")

    def test_expert_completes_the_task(self):
        self.env.reset(seed=1)
        expert = SwapExpert()
        expert.reset(self.env)
        while not self.env.done:
            *_, info = self.env.step(expert.act())
        self.assertEqual(info["reason"], "success", expert.log)


if __name__ == "__main__":
    unittest.main()
