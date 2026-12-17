import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from console.mt06_b import calibrate as cal
from console.team.dummy_eval import DummyPolicyConfig
from console.team.jonas.profile import nominal_root, read_manual, seed_manual
from console.team.jonas_manual import ManualPolicy
from console.team.jonas_policy import Real


class ManualCalibrationTest(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "station.json"
        self.station = Mock(front_pose=cal.reference_pose("sort_B"), wrists={
            side: cal.wrist_model("sort", side, np.zeros(11)) for side in ("left", "right")
        })
        self.obs = {"prompt": "sort the cubes by color", "state": {
            "right_arm": np.arange(6, dtype=float), "left_arm": np.arange(6, dtype=float) + 10}}

    def test_seed_and_edits_reach_policy_in_correct_frame(self):
        seed_manual(self.path, self.station)
        baseline = Real("sort", self.station, self.obs)
        self.assertAlmostEqual(baseline.stride(.001), 1.5 * .008)
        self.assertAlmostEqual(baseline.stride(.01), np.deg2rad(2.25))
        data = json.loads(self.path.read_text())
        data["left_arm"][0] += 2
        data["root_delta_world_mm"]["left"][1] -= 3
        self.path.write_text(json.dumps(data))
        seed_manual(self.path, self.station)
        manual = Real("sort", self.station, self.obs, self.path)
        for side in ("left", "right"):
            np.testing.assert_allclose(manual.geometry[side]["mount"], baseline.geometry[side]["mount"])
            delta = [0, -.003, 0] if side == "left" else [0, 0, 0]
            np.testing.assert_allclose(manual.base[side], baseline.base[side] + delta)
            angles, root = read_manual(self.path, side)
            np.testing.assert_allclose(root, nominal_root(side) + manual.base[side])
            np.testing.assert_allclose(angles, manual.bias[side])
        np.testing.assert_allclose(manual.read("left")[0] - baseline.read("left")[0], np.deg2rad(2))

    def test_readiness_and_inactive_arm_hold(self):
        config = DummyPolicyConfig("dual_arm")
        policy = ManualPolicy(config, self.path)
        with patch("console.team.jonas_manual.ta_profile", return_value=self.station), patch(
            "console.team.jonas.manual.Panel"
        ) as panel:
            first = policy.get_action(self.obs)
            panel.assert_not_called()
            np.testing.assert_equal(first, np.r_[self.obs["state"]["left_arm"], self.obs["state"]["right_arm"]])
            panel.return_value.step.return_value = first[:5] + 1
            second = policy.get_action(self.obs)
            self.assertEqual(panel.call_args.kwargs["side"], "left")
            np.testing.assert_equal(second[:5], first[:5] + 1)
            np.testing.assert_equal(second[5:], first[5:])
            policy.reset()
            panel.return_value.close.assert_called_once()
