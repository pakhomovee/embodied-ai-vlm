"""Fit the policy frame only. These tests never open a camera or serial port."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from scripts import check_course_home as checks
from scripts import try_home_lift as home
from scripts.lift_episode import STRIDE, LiftEpisode
from scripts.lift_home import PROFILE, normalized
from scripts.lift_reset_path import heights

START = np.array([2217, 1196, 2782, 2804, 2139, 2380])


class FittedHomeLift(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("serial.Serial", side_effect=AssertionError("unexpected serial open")))
        self.offset = home.home_correction(PROFILE, START)

    def test_startup_is_measured_and_reset_is_in_encoder_units(self):
        log = {}
        with patch.object(home, "read_rest", return_value=START):
            held = home.reset_preflight(None, None, log)
        np.testing.assert_array_equal(held, START)
        self.assertEqual(log["startup_hold_ticks"], START.tolist())
        self.assertEqual(log["course_reset_ticks"], home.LIFT_START.tolist())
        self.assertNotEqual(log["planned_reset_end"], START.tolist())
        np.testing.assert_allclose(self.offset, [6.341, -4.3, -5.1, -0.8, 0, 0], atol=0.001)
        np.testing.assert_allclose(home.home_correction(PROFILE, log["planned_reset_end"]), self.offset)

    def test_both_photographed_poses_match_the_fixed_finger_and_joint_angles(self):
        # Observations only. These readings must never become Reset targets.
        for ticks, angles, gap in (
            ([2240, 1049, 2875, 2853, 2140, 2363], [-93.83, 83.17, 70.64], 20),
            ([2150, 2030, 2119, 2857, 2143, 2363], [-7.37, 16.82, 71.18], 52.5),
        ):
            raw = normalized(PROFILE, ticks)
            fitted = raw + home.home_correction(PROFILE, ticks)
            np.testing.assert_allclose(fitted[1:4], angles, atol=0.3)
            np.testing.assert_array_equal(fitted[4:], raw[4:])
            self.assertAlmostEqual(heights(fitted)[0], gap, delta=2.0)

    def test_invalid_fit_fails_before_motion(self):
        with (
            patch.object(home, "HOME_FIT", Mock(read_bytes=lambda: b"{}")),
            self.assertRaisesRegex(RuntimeError, "fit changed"),
        ):
            home.home_correction(PROFILE, START)
        for bad in ([0] * 5, [np.nan] * 6, [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]):
            with self.assertRaisesRegex(RuntimeError, "angle offsets"):
                LiftEpisode(None, None, PROFILE, None, None, None, None, None, {}, correction=bad)

    def test_preview_has_no_hold_button_or_motor_output(self):
        # Use the same CLI as the Mac launcher. No real devices or GUI.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "preview.json"
            args = ["home", "--full", "--fitted", "--check-only", "--out", str(path)]
            pk = Mock(spec=["readTxRx"])
            with (
                patch("sys.argv", args),
                patch("scservo_sdk.PacketHandler", return_value=pk),
                patch("scservo_sdk.PortHandler"),
                patch.object(home, "read_rest", return_value=START),
                patch.object(home, "positions", return_value=START.tolist()),
                patch.object(home, "verify"),
                patch.object(home.phone, "cameras", return_value=[home.DEVICE]),
                patch.object(home.phone, "IPhone"),
                patch.object(home.phone, "LocalVideo"),
                patch.object(checks, "check_phone"),
                patch.object(checks, "check_pair", return_value=(5, 5)),
                patch("scripts.check_mt01_stack_inputs.load_model"),
                patch.dict("sys.modules", {"scripts.finetune_mt01_wrist": Mock()}),
                patch.object(LiftEpisode, "predict", return_value=np.zeros((STRIDE, 6))),
                patch.object(home, "StartPanel", side_effect=AssertionError("unexpected control panel")),
                patch.object(home, "run_once", side_effect=AssertionError("unexpected powered session")),
                redirect_stdout(io.StringIO()),
            ):
                home.main()
            report = json.loads(path.read_text())
            self.assertTrue(report["check_only"] and report["all_torque_off"])
            self.assertEqual(report["policy_angle_offset_deg"], self.offset[:5].tolist())
            self.assertEqual(report["targets_requested"], 0)
            self.assertEqual(report["steps"], [])

    def test_history_and_all_targets_are_transformed_once(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        registration = SimpleNamespace(valid=True, update=Mock(), warp=lambda f, grid: f)
        raw = torch.arange(30 * 6, dtype=torch.float32).reshape(1, 30, 1, 6)
        policy = Mock(return_value=(raw.clone(),))
        report = {}
        episode = LiftEpisode(
            policy, None, PROFILE, None, None, None, None, registration, report, correction=self.offset
        )
        self.enterContext(patch("scripts.lift_episode.rectify", side_effect=lambda f, lens: f))
        self.enterContext(patch("scripts.lift_episode.time.monotonic", return_value=10.05))
        history = []
        for i, ticks in enumerate((home.LIFT_START, home.LIFT_START + 1)):
            episode.close = bool(i)
            sample = (10.0 + i * 0.02, frame)
            episode.check_cameras = Mock(return_value=(sample, sample))
            q = normalized(PROFILE, ticks)
            history.append([*(q + self.offset), float(i)])
            result = episode.predict(q)
            inputs = policy.call_args.args[1].numpy()[0, :, 0]
            np.testing.assert_allclose(inputs, [history[0]] * (4 - len(history)) + history, atol=1e-5)
            np.testing.assert_allclose(result[:, :5], raw.numpy()[0, :STRIDE, 0, :5] - self.offset[:5])
            np.testing.assert_array_equal(result[:, 5], raw.numpy()[0, :STRIDE, 0, 5])
            np.testing.assert_array_equal(q, normalized(PROFILE, ticks))
        torch.testing.assert_close(policy.return_value[0], raw)
        self.assertEqual(report["policy_angle_offset_deg"], self.offset[:5].tolist())
