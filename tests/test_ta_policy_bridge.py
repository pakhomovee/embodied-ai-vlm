"""Exercise the actual TA adapter and controller without a robot or model weights."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.run_ta_policy import Controller, command, reset_policy, run_episode
from so101.simulator.motor_physics import make_physical_env

HOLD = """
import numpy as np

class DummyPolicyConfig:
    def __init__(self, policy_type):
        self.policy_type = policy_type

class DummyPolicy:
    def __init__(self, config):
        self.mode = config.policy_type
        self.enabled = False

    def reset(self):
        self.calls = 0

    def enable_normalized(self):
        self.enabled = True

    def get_actions(self, observation):
        assert self.enabled
        assert set(observation) == {"images", "state", "prompt"}
        self.calls += 1
        self.last = observation
        state = observation["state"]
        assert state["arm"] is state["right_arm"]
        row = state["arm"]
        if self.mode == "dual_arm":
            row = np.r_[state["left_arm"], row]
        return np.tile(row, (8, 1))
"""


class BridgeTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        policy = Path(directory.name) / "dummy_eval.py"
        policy.write_text(HOLD)
        self.console = Controller({}, {}, submission=policy, normalized=True)

    def test_arm_order_units_queue_and_reset(self):
        env = make_physical_env("sort")
        self.addCleanup(env.close)
        reset_policy(self.console, env)
        sides = ("left_arm", "right_arm")
        self.assertEqual(tuple(self.console.scales), sides)
        images = {key: np.zeros((480, 640, 3), np.uint8)
                  for key in ("front", "left_wrist", "right_wrist")}
        left = [10., 20., -5., -10., 5., 23.]
        right = [0., -30., 50., 24., -12., 54.]
        state = dict(zip(sides, (left, right)))
        obs = {"images": images, "state": state}
        output, clipped = command(self.console, "sort", obs)
        np.testing.assert_allclose(output, left + right, atol=1e-5)
        self.assertFalse(clipped)
        policy = self.console.policy.policy
        self.assertEqual(policy.mode, "dual_arm")
        self.assertEqual(policy.last["prompt"], "sort the cubes by color")
        for side in sides:
            np.testing.assert_allclose(
                policy.last["state"][side], state[side] / self.console.scales[side]
            )
        self.assertIs(policy.last["images"]["front"], images["front"])
        left[0] = 15.0
        for _ in range(7):
            next_output, _ = command(self.console, "sort", obs)
            np.testing.assert_array_equal(next_output, output)
        self.assertEqual(policy.calls, 1)
        self.assertAlmostEqual(command(self.console, "sort", obs)[0][0], 15.0, places=4)
        self.assertEqual(policy.calls, 2)
        left[0] = 4.0
        reset_policy(self.console, env)
        self.assertAlmostEqual(command(self.console, "sort", obs)[0][0], 4.0, places=4)
        self.assertEqual(self.console.policy.policy.calls, 1)

    def test_limits_and_invalid_observations(self):
        env = make_physical_env("lift")
        self.addCleanup(env.close)
        reset_policy(self.console, env)
        images = {key: np.zeros((480, 640, 3), np.uint8) for key in ("front", "wrist")}
        values = np.array([150., 0., 0., 0., 0., 150.])
        obs = {"images": images, "state": {"right_arm": values}}
        target, clipped = command(self.console, "lift", obs)
        self.assertTrue(clipped)
        self.assertLessEqual(target[0], 110.)
        self.assertEqual(target[5], 100.)
        values[0] = np.nan
        with self.assertRaises(ValueError):
            command(self.console, "lift", obs)
        images["wrist"] = np.zeros((480, 640), np.uint8)
        with self.assertRaises(ValueError):
            command(self.console, "lift", obs)

    def test_physical_loop_replans_on_command_nine(self):
        for task in ("lift", "stack", "sort"):
            with self.subTest(task=task):
                result = run_episode(self.console, task, max_steps=9)
                self.assertEqual(result["commands"], 9)
                self.assertEqual(result["physics_ticks"], 72)
                self.assertEqual(self.console.policy.policy.calls, 2)
