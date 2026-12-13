import unittest

import numpy as np

from scripts.evaluate_lift_expert import rollout
from so101.config import compose_run
from so101.evaluation.rollouts import make_env
from so101.expert.lift import LiftExpert, grasp_yaw, vertical_ik


class LiftExpertTest(unittest.TestCase):
    def setUp(self):
        self.env = make_env("lift")
        self.addCleanup(self.env.close)
        self.env.capture_images = False
        self.expert = LiftExpert()

    def test_vertical_ik_matches_reference(self):
        reference = compose_run("lift_reference")
        self.env.reset(seed=reference.seed)
        shoulder = self.env.world.right.links[1].entity_pose.p.astype(float)
        pose = self.env.cubes["red"].pose
        yaw = grasp_yaw(pose, shoulder)
        goal = vertical_ik(shoulder, pose.p[:2], yaw, .109)
        np.testing.assert_allclose(goal, reference.targets[1][:5], atol=.005)

    def test_commands_and_takeover_during_grasp(self):
        env, expert = self.env, self.expert
        observation, _ = env.reset(seed=4)
        previous = observation["state"]["right_arm"]
        took_over = False
        while not env.done:
            action = expert.act(env, previous)
            adapter = expert.targets
            np.testing.assert_array_equal(adapter.command(adapter.label(action), previous), action)
            self.assertTrue(np.all(abs(action - previous) <= adapter.slew + 1e-5))
            _, _, _, _, info = env.step(action)
            np.testing.assert_array_equal(info["applied_action"], action)
            previous = action
            if not took_over and info["grasped"] and info["bottom_height_m"] > .06:
                expert.reset()
                took_over = True
        self.assertTrue(took_over)
        self.assertEqual(info["reason"], "success")
        self.assertEqual(info["hold_ticks"], 720)

    def test_recovers_from_forced_release_and_resets(self):
        row = rollout(self.env, self.expert, 801006, force_release=True)
        self.assertTrue(row["lost_after_release"])
        self.assertGreaterEqual(row["retries"], 1)
        self.assertEqual(row["reason"], "success")
        self.expert.reset()
        self.assertEqual(self.expert.phase, "start")
        self.assertEqual(self.expert.retries, 0)


if __name__ == "__main__":
    unittest.main()
