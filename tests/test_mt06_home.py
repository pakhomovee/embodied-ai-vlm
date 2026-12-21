"""Offline MT-06 integration tests. No cameras, serial ports or motion."""

import json
import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

from scripts import mt01_home_ta as home, mt06_course_policy as mt06
from scripts.mt06_wrist import training_view
from scripts.mt06_miss_study import arm_reference, first_close
from scripts.mt01_wrist_projection import FIT, wrist_grid
from test_mt01_grasp_study import fixture, parse


class EnsembleHome(unittest.TestCase):
    def test_file_adapter_history_and_feedback_match_release(self):
        controller = home.CorrectedMacController(
            {"right_arm": home.RIGHT}, {}, submission=home.MT06_POLICY, normalized=False
        )
        self.assertTrue(controller.uses_home_lift(home.ta.TASKS["lift"]))
        controller.policy.reset("lift")
        policy = controller.policy.policy
        reference = mt06._module("modeling_so101").load_policy(mt06.MODEL)
        reference.start_episode(0, seed=mt06.EPISODE_SEED)
        grip = mt06._module("gripper").BinaryGripper()
        rng = np.random.default_rng(16)
        q = np.array(home.HOME_LIFT_START, dtype=np.float32)
        prev, close = q.copy(), False
        lo, hi, slew = policy.bounds
        observer = Mock()
        policy.on_plan = observer
        for i in range(30):
            if i % 5 == 0:
                images = rng.integers(0, 256, (2, 480, 640, 3), dtype=np.uint8)
                rgb = np.stack([cv.resize(im, (192, 144), interpolation=cv.INTER_AREA) for im in images])
                state = np.array([[*q, close]], dtype=np.float32)
                plan = reference([(0, 0, i, rgb, state)])[0, :, 0]
            row = plan[i % 5].astype(float)
            close = bool(row[-1] > 0)
            row[5] = grip.target(prev[5], q[5], close=close, step=i)
            prev = np.clip(np.clip(row, prev - slew, prev + slew), lo, hi).astype(np.float32)
            got = policy.get_action({"prompt": "lift the cube", "state": {"right_arm": q},
                                     "images": dict(zip(("front", "wrist"), images))})
            np.testing.assert_array_equal(got, prev)
            q = (.6 * q + .4 * prev).astype(np.float32)
        self.assertEqual(policy.model.choices, reference.choices)
        self.assertEqual(len(set(policy.model.choices[0])), 3)
        self.assertEqual(observer.call_count, 6)
        policy.reset()
        self.assertEqual(policy.model.choices[0], [])
        self.assertFalse(policy.close)
        self.assertEqual(policy.step, 0)

    def test_home_projection_and_reset_are_independent(self):
        controller = home.CorrectedMacController(
            {"right_arm": home.RIGHT}, {}, submission=home.MT06_POLICY, normalized=False
        )
        controller.camera_ports = {"front": home.FRONT, "right_wrist": home.DEVICE}
        base = controller.base_offset()
        task = controller.reset_task(home.ta.TASKS["lift"], base)
        source = Mock(stride=5, episode_seed=mt06.EPISODE_SEED)
        source.model.seed = 42
        fitted = controller.fitted_lift(source, base)
        np.testing.assert_allclose(task.homes["right_arm"] + fitted.offset, home.HOME_LIFT_START)
        lens = json.loads(home.LENS.read_text())
        t, k = training_view(lens)
        np.testing.assert_allclose(t[:3, 3], [0, 38.3, -68])
        np.testing.assert_allclose(t[:3, 2], [.221256, -.668932, -.709631], atol=1e-5)
        self.assertAlmostEqual(k[1, 1], 240 / np.tan(np.deg2rad(25)))
        fit = json.loads(FIT.read_text())
        fit["projection_plane_z_mm"] = -110
        np.testing.assert_allclose(fitted.grid, wrist_grid(lens, fit, target_view=(t, k)))
        covered = np.all((fitted.grid >= 0) & (fitted.grid <= [639, 479]), axis=2)
        self.assertGreater(covered.mean(), .95)

    def test_next_command_uses_last_accepted_home_target(self):
        ctrl = home.CorrectedMacController(
            {"right_arm": home.RIGHT}, {}, submission=home.MT06_POLICY, normalized=False
        )
        ctrl.camera_ports = {"front": home.FRONT, "right_wrist": home.DEVICE}
        ctrl.home_angles = np.array([9.26, -1.34, -6.56, -0.74])
        policy = Mock(stride=5, episode_seed=mt06.EPISODE_SEED)
        policy.model.seed = 42
        fitted = ctrl.fitted_lift(policy, ctrl.base_offset())
        ctrl.policy.policy = fitted
        requested = np.array([4., -58., 63., 82., 3., 25.])
        ctrl.action_values["right_arm"] = home.ta.ActionValues(requested, requested)
        robot = Mock()
        robot.send_action.side_effect = lambda cmd: {**cmd, "elbow_flex.pos": 61., "gripper.pos": 26.}
        ctrl.send_policy_target("right_arm", robot, requested)
        accepted = np.array([4., -58., 61., 82., 3., 26.])
        np.testing.assert_allclose(policy.previous, accepted + fitted.offset)

    def test_five_logit_logs_preserve_member_seed(self):
        rows = fixture(12)
        rows.insert(6, dict(event="mt06_ensemble", episode_seed=9000000))
        rows.insert(7, dict(event="mt06_home_correction", wrist_plane_mm=110))
        for row in rows:
            if row["event"] == "mt01_grip_plan":
                row.update(event="mt06_grip_plan", close_logits=row["close_logits"][:5])
        session = parse(rows)
        self.assertEqual(session.ensemble_seed, 9000000)
        self.assertEqual(session.logits.shape, (3, 5))
        self.assertEqual(session.wrist_plane_mm, 110)
        # A stale frame can stop an episode halfway through its last plan.
        session.logits[:] = -1
        session.logits[-1, 2] = 1
        with self.assertRaises(ValueError):
            first_close(session)
        session.logits[-1, 1] = 1
        self.assertEqual(first_close(session), 11)
        ref = arm_reference(session, 240, 10)
        self.assertEqual(ref.shape, (110, 5))  # 0.50 s read minus 0.04 s first send
        np.testing.assert_allclose(ref[0], np.deg2rad((session.angles[0] + session.offset)[:5]))

    def test_window_opens_idle_with_selected_policy(self):
        import tempfile
        from pathlib import Path
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(home, "ROOT", Path(folder)),
            patch("sys.argv", ["home", "--run", "--corrected", "--mt06"]),
            patch.object(home.ta, "GUI_IMPORT_ERROR", None),
            patch.object(home.ta, "tk", create=True),
            patch.object(home, "MacConsole") as window,
            patch.object(home.ta.Controller, "execute", side_effect=AssertionError("auto-start")),
        ):
            home.main()
        root, controller = window.call_args.args
        self.assertEqual(controller.submission, home.MT06_POLICY)
        self.assertIn("MT-06", root.title.call_args.args[0])
        self.assertFalse(controller.chunk_21)
        self.assertIs(type(controller).home, home.MacController.home)
