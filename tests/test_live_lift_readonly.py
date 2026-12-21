import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts.lift_handoff import compare_course_targets, require_calibrated_target, target_digest
from scripts.lift_home import PROFILE, normalized
from scripts.live_lift_readonly import LiveInputs, OutputMonitor


class StationaryLift(unittest.TestCase):
    def controller(self, predict, *, correction=None):
        controller = LiveInputs(None, correction=correction)
        controller.policy.reset = Mock()
        controller.policy.normalized = False
        controller.camera_samples = Mock(return_value={})
        controller.gate.latched.wait = Mock()
        controller.policy.mode = "single_arm"
        controller.policy.policy = Mock()
        controller.policy.policy.get_action.side_effect = predict
        controller.run_lift = Mock(side_effect=AssertionError("would configure follower"))
        controller.send_policy_target = Mock(side_effect=AssertionError("motor output"))
        return controller

    def test_fitted_course_action_retains_full_target_without_actuation(self):
        ticks = [2215, 1017, 2896, 2826, 2139, 2380]
        q = normalized(PROFILE, ticks)
        delta = np.array([-0.066, -0.148, -2.329, 2.007, 0.088, 10.0])
        correction = np.array([6.341, 2.902, -6.848, -3.372, 0, 0])
        prediction = Mock(side_effect=lambda obs: obs["state"]["right_arm"] + delta)
        controller = self.controller(prediction, correction=correction)
        monitor = OutputMonitor(lambda: ticks, limit=1)
        with patch("serial.Serial", side_effect=AssertionError("unexpected serial open")):
            result = controller.check_loop(monitor)
        np.testing.assert_allclose(
            prediction.call_args.args[0]["state"]["right_arm"], q + correction, atol=1e-5
        )
        np.testing.assert_allclose(monitor.targets[0], q + delta, atol=1e-5)
        np.testing.assert_array_equal(monitor.q, q)
        self.assertEqual(result["physical_commands"], 0)
        self.assertEqual(result["lift_target_review"]["target_sha256"], target_digest(monitor.targets))
        self.assertEqual(
            compare_course_targets([monitor.q], monitor.targets)["first_over_lead"],
            {
                "step": 1,
                "gap_ticks": {"elbow_flex": -26, "wrist_flex": 23, "gripper": 134},
            },
        )

    def test_limit_endpoints_inclusive_before_encoder_rounding(self):
        for field, sign in (("range_min", -1), ("range_max", 1)):
            edge = normalized(PROFILE, [entry[field] for entry in PROFILE.values()])
            original = edge.copy()
            require_calibrated_target(edge)
            np.testing.assert_array_equal(original, edge)
            for i, joint in enumerate(PROFILE):
                over = edge.copy()
                over[i] += sign * 0.001
                with self.subTest(field=field, joint=joint), self.assertRaisesRegex(ValueError, joint):
                    require_calibrated_target(over)

    def test_inside_calibration_outside_local_corridor_passes_unchanged(self):
        ticks = [2215, 1017, 2896, 2826, 2139, 2380]
        # A course command may exceed the local shoulder corridor, the old
        # two-tick ramp and the tracking allowance while inside calibration.
        target = np.array([4.0, -24.56, 20.93, 85.0, 9.0, 46.0], dtype=np.float32)
        original = target.copy()
        monitor = OutputMonitor(lambda: ticks, limit=1)
        self.controller(lambda obs: target).check_loop(monitor)
        np.testing.assert_array_equal(monitor.targets[0], original)
        np.testing.assert_array_equal(target, original)

    def test_out_of_range_after_inverse_transform_rejects_entire_action(self):
        ticks = [2215, 1017, 2896, 2826, 2139, 2380]
        monitor = OutputMonitor(lambda: ticks, limit=1)
        # The fitted elbow value would be legal without the inverse transform.
        target = np.array([0, -50, 93, 65, 5, 40], dtype=np.float32)
        ctrl = self.controller(lambda obs: target, correction=[0, 0, -6.85, 0, 0, 0])
        with self.assertRaisesRegex(ValueError, "elbow_flex"):
            ctrl.check_loop(monitor)
        self.assertFalse(monitor.targets)

    def test_target_review_compares_with_feedback_and_keeps_order(self):
        start = np.array([2215, 1017, 2896, 2826, 2139, 2380])
        q = normalized(PROFILE, start)
        a = normalized(PROFILE, start + [0, 0, -8, 0, 0, 0])
        b = normalized(PROFILE, start + [0, 0, -20, 0, 0, 0])
        result = compare_course_targets([q, a, a], [a, b, b])
        self.assertEqual(result["first_over_lead"], {"step": 2, "gap_ticks": {"elbow_flex": -12}})
        self.assertEqual(result["steps_over_lead"], 2)
        self.assertEqual(result["readings_over_lag"], 1)
        self.assertEqual(result["target_sha256"], target_digest([a, b, b]))
        self.assertNotEqual(result["target_sha256"], target_digest([b, a, b]))

    def test_invalid_fitted_reference_rejected(self):
        for correction in ([0] * 5, [0] * 5 + [1], [float("nan")] * 5 + [0]):
            with self.assertRaisesRegex(ValueError, "offsets"):
                LiveInputs(None, correction=correction)

    def test_settled_pose_fails_before_inference(self):
        monitor = OutputMonitor(lambda: [2220, 1017, 2915, 2789, 2139, 2381])
        controller = LiveInputs(None)
        controller.policy.reset = Mock()
        with self.assertRaisesRegex(RuntimeError, "strict Lift reset"):
            controller.check_loop(monitor)
        controller.policy.reset.assert_not_called()
        self.assertFalse(monitor.proposals)

    def test_controller_cannot_open_motor_port(self):
        controller = LiveInputs(None)
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            controller.open_robots(["right_arm"], {})

    def test_course_loop_collects_proposals_without_applying_them(self):
        ticks = [2242, 1063, 2865, 2850, 2139, 2381]
        sample = Mock(return_value=ticks)
        monitor = OutputMonitor(sample, limit=5)
        controller = self.controller(lambda obs: obs["state"]["right_arm"] + [0, 0, -2, 1.5, 0, 10])
        with patch("serial.Serial", side_effect=AssertionError("serial port opened")):
            report = controller.check_loop(monitor)
        self.assertEqual(report["physical_commands"], 0)
        self.assertEqual(report["targets_seen"], 5)
        self.assertEqual(report["first_five_elbow_changes_deg"], [-2.0] * 5)
        self.assertEqual(report["ticks"], ticks)
        for attribute in ("bus", "configure", "send_action"):
            self.assertFalse(hasattr(monitor, attribute))
        sample.return_value = np.array(ticks) + [0, 0, 6, 0, 0, 0]
        with self.assertRaisesRegex(RuntimeError, "moved"):
            monitor.get_observation()

    def test_change_during_inference_prevents_recording(self):
        ticks = [2242, 1063, 2865, 2850, 2139, 2381]
        sample = Mock(return_value=ticks)
        monitor = OutputMonitor(sample, limit=1)

        def predict(obs):
            sample.return_value = np.array(ticks) + [0, 0, 6, 0, 0, 0]
            return obs["state"]["right_arm"]

        with self.assertRaisesRegex(RuntimeError, "moved"):
            self.controller(predict).check_loop(monitor)
        self.assertFalse(monitor.proposals)

    def test_no_physical_controller_registration(self):
        ctrl = self.controller(lambda obs: obs["state"]["right_arm"])
        ctrl.arms = {"right_arm": ("not-a-real-port", "home_right")}
        monitor = OutputMonitor(lambda: [2242, 1063, 2865, 2850, 2139, 2381])
        with self.assertRaisesRegex(ValueError, "port-free"):
            ctrl.check_loop(monitor)
        ctrl.policy.reset.assert_not_called()
        self.assertFalse(monitor.proposals)
