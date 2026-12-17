import os
import unittest
from unittest.mock import patch

import numpy as np

from console.team import mt82
from console.team.dummy_eval import DummyPolicyConfig


class Pulse:
    def __init__(self):
        self.models = [0, 1, 2]

    def start_episode(self, slot, seed):
        self.calls = 0

    def __call__(self, requests):
        self.calls += 1
        q = requests[0][-1][:, :6]
        rows = np.tile(q, (1, 5, 1, 1))
        rows[..., 5] = -1
        rows[0, 2, -1, 5] = 1
        rows[0, 2:, :, 0] += 15
        return rows


class ModesTest(unittest.TestCase):
    def test_first_close_replaces_current_row_and_every_later_chunk(self):
        class Jaw:
            max_hold_pct = 24
            def target(self, previous, measured, *, close, step):
                return max(17, previous - 3) if close else 46

        cfg = {"tasks": ["lift", "stack", "sort"], "stride": 5, "targets": {
            "lower": [-110, -100, -97, -95, -158, 0],
            "upper": [110, 100, 97, 95, 163, 100], "slew": [3, 4, 4, 3, 3, 10]}}
        model = Pulse()
        opts = dict(mode="close_lift", member=2, seed=13, joint_offsets="none")
        with patch.dict(os.environ, SO101_ALIGNMENT=""), patch.object(
            mt82, "load", return_value=(model, Jaw(), cfg)
        ):
            policy = mt82.Policy(DummyPolicyConfig("dual_arm"), opts)
        start = np.array([-15., .4, 26., 69., 12., 46.])
        state = {side: start.copy() for side in policy.sides}
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        obs = dict(prompt="sort the cubes by color", state=state,
                   images={v: rgb for v in policy.views})
        for i in range(75):
            target = policy.get_action(obs).reshape(2, 6)
            np.testing.assert_allclose(target[0], start, atol=1e-5)
            if i == 2:
                np.testing.assert_allclose(target[1, :5], start[:5], atol=1e-5)
                self.assertLess(target[1, 5], start[5])
            state.update(zip(policy.sides, target))
        self.assertEqual(model.models, [2])
        self.assertEqual(model.calls, 1)
        self.assertEqual(policy.waypoint, 35)
        np.testing.assert_allclose(target[1, :5], policy.paths[1][-1, :5], atol=1e-5)
        policy.reset()
        self.assertIsNone(policy.anchor)
        self.assertEqual(policy.waypoint, 0)
