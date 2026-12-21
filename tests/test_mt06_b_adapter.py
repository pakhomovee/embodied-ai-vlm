"""Offline v2 submission contract tests. No motor or camera I/O."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from console.mt06_b import calibrate as c
from console.mt06_b import dummy_eval as adapter

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(
    os.environ.get("TA_V2_SCRIPTS", ROOT / "guidance/track1_robot_console/scripts")
)


class Probe:
    def start_episode(self, slot, seed):
        self.requests = []

    def __call__(self, requests):
        (request,) = requests
        self.requests.append(request)
        state = request[-1]
        rows = np.repeat(state[None, :, :6], 5, axis=0)
        rows[:, :, :5] += np.arange(1, 6)[:, None, None] * 0.1
        rows[:, :, 5] = 1
        return rows[None]


class Jaw:
    def target(self, prev, measured, *, close, step):
        return measured if close else 46


class TestAdapter(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(os.environ, {"SO101_ALIGNMENT": "", "SO101_SCAN": ""})
        )
        self.enterContext(patch.object(sys, "path", [str(SCRIPTS), *sys.path]))
        self.model = Probe()
        cfg = {
            "tasks": ["lift", "stack", "sort"],
            "stride": 5,
            "targets": {
                "lower": [-110, -100, -97, -95, -158, 0],
                "upper": [110, 100, 97, 95, 163, 100],
                "slew": [3, 4, 4, 3, 3, 10],
            },
        }
        self.enterContext(
            patch.object(adapter, "_load", return_value=(self.model, Jaw(), cfg))
        )
        self.single = adapter.DummyPolicy(adapter.DummyPolicyConfig())
        self.obs = {
            "prompt": "lift the cube",
            "state": {"right_arm": np.array([3, 5, 7, 9, 11, 25], np.float32)},
            "images": {
                v: np.full((480, 640, 3), i, np.uint8)
                for i, v in enumerate(("front", "wrist", "left_wrist", "right_wrist"))
            },
        }

    def test_offsets_match_geometry(self):
        expected = yaml.safe_load((ROOT / "configs/setup/ta_fixed.yaml").read_text())[
            "arm"
        ]["ta"]
        for side in ("left", "right"):
            self.assertEqual(
                adapter.B[side + "_arm"], [*expected[side]["joint_delta_deg"], 0.0]
            )

    def test_chunk_feedback_reset(self):
        for i in range(6):
            self.obs["state"]["right_arm"][5] = 25 + i
            result = self.single.get_action(self.obs)
            self.assertEqual(result.shape, (6,))
            expected = self.obs["state"]["right_arm"].copy()
            expected[:5] += 0.1 * (i % 5 + 1)
            np.testing.assert_allclose(result, expected, atol=2e-6)
        self.assertEqual([x[2] for x in self.model.requests], [0, 5])
        self.assertEqual(self.model.requests[1][-1][0, -1], 1.0)
        self.single.reset()
        self.single.get_action(self.obs)
        self.assertEqual(self.model.requests[0][-1][0, -1], 0.0)

    def test_scan_mode_cannot_run_evaluation(self):
        with (
            patch.dict(os.environ, {"SO101_SCAN": "right"}),
            self.assertRaisesRegex(ValueError, "SO101_SCAN"),
        ):
            adapter.DummyPolicy(adapter.DummyPolicyConfig())

    def test_alignment_uses_raw_degrees_once_per_plan(self):
        with (
            patch.object(adapter, "_module") as module,
            patch.dict(os.environ, {"SO101_ALIGNMENT": "demo.npz"}),
        ):
            align = module.return_value.Alignment.return_value.apply
            module.return_value.Alignment.return_value.fitted_angles.return_value = None
            align.return_value = {k: v + 7 for k, v in self.obs["images"].items()}
            policy = adapter.DummyPolicy(adapter.DummyPolicyConfig())
            for _ in range(5):
                policy.get_action(self.obs)
            align.assert_called_once()
            raw = self.obs["state"]["right_arm"]
            np.testing.assert_array_equal(align.call_args.args[2]["right_arm"], raw)
            frames, state = self.model.requests[0][-2:]
            np.testing.assert_array_equal(frames[:, 0, 0, 0], [7, 8])
            np.testing.assert_allclose(
                state[0, :6], raw + adapter.B["right_arm"], atol=2e-6
            )

    @unittest.skipUnless(
        (SCRIPTS / "joint_units.py").exists(),
        "Set TA_V2_SCRIPTS to the v2 console scripts directory",
    )
    def test_normalized_sort(self):
        policy = adapter.DummyPolicy(adapter.DummyPolicyConfig("dual_arm"))
        policy.enable_normalized()
        scales = {
            "right_arm": np.array([1.2, 1.1, 0.9, 0.8, 1.7, 1]),
            "left_arm": np.array([1, 1.1, 1.2, 1.3, 1.4, 1]),
        }
        policy.set_normalized_scales(scales)
        self.obs["prompt"] = "sort the cubes by color"
        self.obs["state"]["left_arm"] = np.array([-2, 3, -4, 5, -6, 32], np.float32)
        result = policy.get_actions(self.obs).reshape(2, 6)
        _, task, _, frames, state = self.model.requests[0]
        self.assertEqual(task, 2)
        np.testing.assert_array_equal(frames[:, 0, 0, 0], [0, 2, 3])
        for i, side in enumerate(("left_arm", "right_arm")):
            raw = self.obs["state"][side]
            np.testing.assert_allclose(
                state[i, :6], raw * scales[side] + adapter.B[side], atol=2e-6
            )
            np.testing.assert_allclose(
                result[i], raw + np.array([0.1] * 5 + [0]) / scales[side], atol=3e-6
            )

    def test_fitted_profile_replaces_four_offsets_in_both_directions(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "angles.npz"
        self.enterContext(patch.dict(os.environ, {"SO101_ALIGNMENT": str(path)}))
        self.obs["state"]["left_arm"] = np.array([-2, 3, -4, 5, -6, 32], np.float32)
        for task, mode, prompt in [
            ("lift", "single_arm", "lift the cube"),
            ("stack", "single_arm", "stack the red cube on the green cube"),
            ("sort", "dual_arm", "sort the cubes by color"),
        ]:
            self.obs["prompt"] = prompt
            wrists = {side: c.wrist_model(task, side, np.r_[[sign]*4, np.zeros(7)])
                      for side, sign in [("right", 1), ("left", -1)] if task == "sort" or side == "right"}
            meta = dict(version=2, task=task, fitted_joints=c.JOINTS[:4], wrists=wrists)
            np.savez(path, metadata=json.dumps(meta), front=np.zeros((480,640,2),np.float32))
            for norm in (False, True):
                with self.subTest(task=task, normalized=norm):
                    policy = adapter.DummyPolicy(adapter.DummyPolicyConfig(mode))
                    scales = {s: np.ones(6) for s in policy.sides}
                    if norm:
                        policy.enable_normalized()
                        for i, scale in enumerate(scales.values()):
                            scale[:5] = 1.1 + i * .2
                        policy.set_normalized_scales(scales)
                    with patch.object(policy.alignment, "apply", side_effect=lambda t, im, q: im) as warp:
                        out = policy.get_action(self.obs).reshape(-1,6)
                    state = self.model.requests[0][-1]
                    for i, side in enumerate(policy.sides):
                        raw = self.obs["state"][side]
                        expected = np.array(adapter.B[side])
                        expected[:4] = wrists[side[:-4]]["joint_delta_deg"][:4]
                        np.testing.assert_allclose(warp.call_args.args[2][side], raw*scales[side], atol=2e-6)
                        np.testing.assert_allclose(state[i,:6], raw*scales[side]+expected, atol=3e-6)
                        np.testing.assert_allclose(out[i], raw+np.r_[[.1]*5,0]/scales[side], atol=3e-6)
                    policy.reset()
                    np.testing.assert_allclose(policy.get_action(self.obs).reshape(-1,6),out,atol=3e-6)

    def test_lift_profile(self):
        directory = (
            ROOT
            / "guidance/track1_details/track1_reference_scripts/calibration/robot_joints"
        )
        path = directory / "eai-robot-bi-follower_right.json"
        with patch.dict(os.environ, clear=True):
            default = adapter._lift_scale()
            os.environ["MT06_LIFT_PROFILE"] = str(path)
            np.testing.assert_array_equal(default, adapter._lift_scale())
            os.environ["MT06_LIFT_PROFILE"] = str(
                directory / "eai-robot-bi-follower_left.json"
            )
            self.assertFalse(np.array_equal(default, adapter._lift_scale()))
        self.assertEqual(default[5], 1.0)

    def test_invalid_layout_and_nonfinite(self):
        self.obs["prompt"] = "sort the cubes by color"
        with self.assertRaises(ValueError):
            self.single.get_action(self.obs)
        self.obs["prompt"] = "lift the cube"
        self.obs["state"]["right_arm"][0] = float("nan")
        with self.assertRaises(ValueError):
            self.single.get_action(self.obs)

    def test_sort_start_outside_model_envelope(self):
        policy = adapter.DummyPolicy(adapter.DummyPolicyConfig("dual_arm"))
        self.obs["prompt"] = "sort the cubes by color"
        self.obs["state"]["left_arm"] = np.array([-7, -103.736, 91, 72, -4, 15])
        first = policy.get_action(self.obs)
        self.assertAlmostEqual(first[1], -99.736, places=4)
        self.assertGreaterEqual(first[1], -100)
        second = policy.get_action(self.obs)
        self.assertLessEqual(abs(second[1] - first[1]), 4)
        policy.reset()
        self.obs["state"]["left_arm"][1] = -105
        with self.assertRaisesRegex(ValueError, "slew"):
            policy.get_action(self.obs)

    @unittest.skipUnless(
        (SCRIPTS / "joint_units.py").exists(),
        "Set TA_V2_SCRIPTS to the v2 console scripts directory",
    )
    def test_stack_requires_scales(self):
        self.single.enable_normalized()
        self.obs["prompt"] = "stack the red cube on the green cube"
        with self.assertRaises(ValueError):
            self.single.get_action(self.obs)
        self.single.set_normalized_scales(
            {"right_arm": np.r_[np.ones(4), 1.8000000000000003, 1.0]}
        )
        self.single.get_action(self.obs)
        self.assertEqual(self.model.requests[0][1], 1)


if __name__ == "__main__":
    unittest.main()
