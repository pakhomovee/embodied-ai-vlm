import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from console.mt06_b import calibrate as cal
from console.team import dummy_eval, pi05, run
from console.team.luca import RegisteredCamera


class TeamPoliciesTest(unittest.TestCase):
    def test_measured_front_roundtrip_at_two_cube_heights(self):
        camera = RegisteredCamera(cal.reference_pose("single"))
        for height in (.015, .045):
            xyz = np.array([[.23, .10, height], [.27, .14, height]])
            pixels = camera.to_pixel(xyz)
            np.testing.assert_allclose(camera.to_plane(pixels, height), xyz[:, :2], atol=.0001)

    def test_native_pi_through_config_and_launcher(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "policy.toml"
            config.write_text('policy="pi05"\nalignment="missing.npz"\n[pi05]\n'
                              'use_station_profile=false\njoint_offsets="none"\n')
            entry = root / "scripts/pi05/keyframes/policy.py"
            entry.parent.mkdir(parents=True)
            entry.touch()
            with patch.dict(os.environ, {"PI05_RELEASE": tmp, "SO101_TEAM_CONFIG": str(config),
                                         "PI05_REGISTER": "0", "SO101_TEAM_POLICY": ""}), patch.object(
                sys, "argv", ["run.py", "--config", str(config)]
            ), patch.object(os, "execve") as launch:
                run.main()
                self.assertIn(str(run.HERE / "dummy_eval.py"), launch.call_args.args[1])
                runtime = Mock()
                units = Mock(OFFSET=np.ones((2, 5)), SPANS=np.ones((2, 6)))
                units.SPANS[:, :5] = .8
                rgb = np.zeros((480, 640, 3), np.uint8)
                q = np.array([4, 8, 12, 16, 20, 42], dtype=float)

                def predict(obs):
                    self.assertEqual(os.environ["PI05_REGISTER"], "1")
                    self.assertIs(obs["images"]["front"], rgb)
                    self.assertIs(obs["images"]["wrist"], rgb)
                    np.testing.assert_allclose(obs["state"]["arm"], [5, 10, 15, 20, 25, 42])
                    return np.tile(obs["state"]["arm"], (8, 1))

                runtime.DummyPolicy.return_value.get_actions.side_effect = predict
                with patch.dict(sys.modules, {"scripts.pi05.keyframes.policy": runtime,
                                              "scripts.pi05.waypoints.policy": units}), patch(
                    "torch.cuda.is_available", return_value=True
                ), patch.object(sys, "path", list(sys.path)):
                    policy = dummy_eval.DummyPolicy(dummy_eval.DummyPolicyConfig())
                    rows = policy.get_actions(dict(prompt="lift the cube", state={"right_arm": q},
                                                   images={"front": rgb, "wrist": rgb}))
                np.testing.assert_allclose(rows, np.tile(q, (8, 1)))
                self.assertEqual(os.environ["PI05_REGISTER"], "0")

    def test_calibrated_joint_shift_requires_profile(self):
        with self.assertRaisesRegex(ValueError, "require use_station_profile"):
            pi05.DummyPolicy(dummy_eval.DummyPolicyConfig(), use_station_profile=False,
                             joint_offsets="calibrated")

    def test_pi05_chunk_uses_fitted_angles_and_keeps_left_right_order(self):
        sides = ("left_arm", "right_arm")
        policy = pi05.DummyPolicy.__new__(pi05.DummyPolicy)
        policy.task, policy.mode, policy.sides = "sort", "dual_arm", sides
        policy.grid = np.indices((480, 640), dtype="f")[::-1].transpose(1, 2, 0).copy()
        policy.spans = np.array([[1.1] * 5 + [1], [.9] * 5 + [1]])
        policy.shift = np.array([[1., 2., 3., 4., 5.], [-1., -2., -3., -4., -5.]])
        state = {side: np.arange(6, dtype=float) + i * 10 for i, side in enumerate(sides)}
        native = np.stack([state[s] for s in sides])
        native[:, :5] = (native[:, :5] + policy.shift) / policy.spans[:, :5]
        chunk = np.tile(native.ravel(), (8, 1)) + np.arange(8)[:, None]
        policy.policy = Mock()
        policy.policy.get_actions.return_value = chunk
        policy.profile = Mock(station=True, wrists={"left": {}, "right": {}})
        rgb = np.zeros((480, 640, 3), np.uint8)
        obs = dict(prompt="sort the cubes by color", state=state,
                   images={k: rgb for k in ("front", "left_wrist", "right_wrist")})
        with patch.object(cal, "align_wrist", side_effect=lambda image, *a, **k: image):
            result = policy.get_actions(obs)
        sent = policy.policy.get_actions.call_args.args[0]["state"]
        np.testing.assert_allclose([sent[s] for s in sides], native)
        np.testing.assert_array_equal(sent["arm"], sent["right_arm"])
        for t, row in enumerate(result):
            expected = np.stack([state[s] for s in sides]) + t * policy.spans
            np.testing.assert_allclose(row.reshape(2, 6), expected)


if __name__ == "__main__":
    unittest.main()
