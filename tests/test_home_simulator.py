"""Offline GPU smoke test for the home policy observation and action interface."""
import unittest

import numpy as np

from scripts.home_simulator import STARTS, LiftEnv, StackEnv, reset_with_home_cameras


class HomeSimulatorTest(unittest.TestCase):
    def test_home_layouts(self):
        for task in (LiftEnv, StackEnv):
            env = task()
            try:
                for index, centers in enumerate(STARTS[env.task], 1):
                    with self.subTest(task=env.task, layout=index):
                        reset_with_home_cameras(env, centers)
                        obs = env.observe()
                        state = obs["state"]["right_arm"]
                        self.assertEqual(state.shape, (6,))
                        obs, _, terminated, truncated, info = env.step(state)
                        self.assertFalse(terminated or truncated)
                        self.assertEqual(info["physics_ticks"], env.substeps)
                        self.assertEqual(set(obs["images"]), {"front", "wrist"})
                        for frame in obs["images"].values():
                            self.assertEqual(frame.shape, (480, 640, 3))
                            self.assertEqual(frame.dtype, np.uint8)
                            self.assertGreater(np.ptp(frame), 50)
            finally:
                env.close()
