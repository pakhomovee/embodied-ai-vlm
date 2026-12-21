"""Verify course Reset -> Run sequencing without any motor, camera or GPU access."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from scripts.auto_lift_sim import HOME_SAMPLE, PROFILE, SAVED, SceneArm, SceneController, compare_path, r
from scripts.test_live_lift import check_supported_pose


class AutoLift(unittest.TestCase):
    def test_reference_checks_both_command_streams_independently_of_success(self):
        from scripts.reproduce_course_lift import LIFT_SHA, RESET_SHA, verify_reference

        result = {
            "reset_steps": 62,
            "reset_target_sha256": RESET_SHA,
            "lift_target_review": {"commands": 155, "target_sha256": LIFT_SHA},
            "reason": "success",
            "lift_mm": 50.75,
            "first_close": 139,
            "grasp": True,
            "continuous_simulated_hold": True,
            "physical_commands": 0,
        }
        self.assertTrue(all(verify_reference(result).values()))
        result["lift_target_review"]["target_sha256"] = RESET_SHA
        self.assertFalse(verify_reference(result)["lift_matches"])
        result["reset_target_sha256"] = LIFT_SHA
        self.assertFalse(verify_reference(result)["reset_matches"])
        result["physical_commands"] = 1
        self.assertFalse(verify_reference(result)["outcome_matches"])

    def test_controller_replay_update_interval_is_bounded_by_chunk_length(self):
        for update in (0, 31, 1.5):
            with self.assertRaisesRegex(ValueError, "30-step"):
                r.simulate(None, None, PROFILE, [250, 2], native=False, aligned=True, update_every=update)

    def test_replay_names_rejected_wrist_step(self):
        from scripts.lift_episode import check_workspace

        q = r.normalized(PROFILE, [2207, 1084, 2633, 3085, 2132, 2674])
        check_workspace(q)
        q[3] += 360 / 4095
        with self.assertRaisesRegex(RuntimeError, r"wrist_flex at 92\.044°"):
            check_workspace(q)

    def test_limit_is_transactional_and_does_not_mask_measured_overshoot(self):
        ticks = np.array([2214, 1130, 2587, 3085, 2127, 2674])
        q = r.normalized(PROFILE, ticks)
        grip = Mock()
        grip.target.return_value = q[5]
        proposal = np.r_[q[:5] + [0, 0, -0.5, 1, 0], 1]
        ctrl = r.LiftControl(grip, PROFILE, ticks, ticks)
        ctrl.started = True
        ctrl.observe(ticks, 0)
        with self.assertRaises(r.JointTargetLimit) as error:
            ctrl.advance(ticks, proposal, 0)
        self.assertEqual(error.exception.requested[3], 3086)
        self.assertEqual(error.exception.limited[3], 3085)
        np.testing.assert_array_equal(ctrl.goal, ticks)
        np.testing.assert_array_equal(ctrl.fraction, np.zeros(5))
        self.assertFalse(ctrl.close)
        with self.assertRaisesRegex(RuntimeError, r"wrist_flex at 92\.044°") as error:
            ctrl.observe(ticks + [0, 0, 0, 1, 0, 0], 0.02)
        self.assertNotIsInstance(error.exception, r.JointTargetLimit)

    def test_simulation_clipping_preserves_inward_motion_and_feedback_checks(self):
        ticks = np.array([2214, 1130, 2587, 3085, 2127, 2674])
        q = r.normalized(PROFILE, ticks)
        grip = Mock()
        grip.target.return_value = q[5]
        for clip_policy in (False, True):
            ctrl = r.ClippedReplay(grip, PROFILE, ticks, ticks, clip_policy=clip_policy)
            ctrl.started = True
            proposal = np.r_[q[:5], -1]
            proposal[3] += 1
            np.testing.assert_array_equal(ctrl.advance(ticks, proposal, 0), ticks)
            self.assertEqual(ctrl.target_clips[3], int(clip_policy))
            self.assertEqual(ctrl.stats["clipped_steps"], int(not clip_policy))
            self.assertEqual(ctrl.fraction[3], 0)
            with self.assertRaisesRegex(RuntimeError, "wrist_flex"):
                ctrl.observe(ticks + [0, 0, 0, 1, 0, 0], 0.02)
            proposal[3] += 25
            with self.assertRaisesRegex(RuntimeError, "Unexpected target"):
                ctrl.advance(ticks, proposal, 1)
            proposal[3] = q[3] - 1
            self.assertEqual(ctrl.advance(ticks, proposal, 1)[3], 3083)

    def test_controller_replay_keeps_reference_separate_from_hardware_start(self):
        baseline = r.LIFT_START.copy()
        reference = [2215, 1015, 2892, 2825, 2139, 2380]
        np.testing.assert_array_equal(r.simulation_reference(PROFILE, reference), reference)
        np.testing.assert_array_equal(r.simulation_reference(PROFILE, None), baseline)
        np.testing.assert_array_equal(r.LIFT_START, baseline)

    def test_controller_replay_rejects_unverified_reference(self):
        for ticks in ([2218, 1195, 2781, 2803, 2139, 2380], HOME_SAMPLE[:5], [0.0] * 6):
            with self.assertRaises(ValueError):
                r.simulation_reference(PROFILE, ticks)

    def controller(self, ticks, *, compare=False):
        state = r.normalized(PROFILE, ticks)
        drive = SimpleNamespace(read=lambda: state.copy(), apply=lambda q: np.copyto(state, q))
        env = SimpleNamespace(
            drives={"right": drive}, substeps=1, world=SimpleNamespace(scene=Mock()), done=False, steps=0
        )

        def step(goal):
            drive.apply(goal)
            env.steps += 1
            env.done = env.steps == 3
            return (
                None,
                None,
                None,
                None,
                {
                    "reason": "timeout" if env.done else None,
                    "grasped": False,
                    "contact_jaws": [],
                    "bottom_height_m": 0,
                },
            )

        env.step = step
        arm = SceneArm(env, None, None, compare=compare)
        arm.images = Mock(return_value={})
        ctrl = SceneController(arm, np.zeros(6))
        ctrl.gate.latched.wait = Mock()
        ctrl.policy.reset = Mock()
        ctrl.policy.normalized = False
        ctrl.policy.mode = "single_arm"
        ctrl.policy.policy = SimpleNamespace(close=False, get_action=lambda obs: obs["state"]["right_arm"])
        return ctrl

    def test_in_range_needs_no_travel(self):
        ctrl = self.controller(HOME_SAMPLE)
        with patch("serial.Serial", side_effect=AssertionError("unexpected serial open")):
            result = ctrl.automatic()
        self.assertEqual(result["reset_steps"], 0)
        self.assertNotIn("reset", result["simulated_ticks"])
        self.assertEqual(result["simulated_ticks"]["lift"]["commands"], 3)
        self.assertEqual(result["reset_matches"], 6)
        self.assertEqual(result["steps"], 3)
        self.assertEqual(result["reason"], "timeout")
        ctrl.policy.reset.assert_called_once_with(task_name="lift", normalized=False)
        with self.assertRaisesRegex(RuntimeError, "Course Reset already satisfied"):
            check_supported_pose(np.array(HOME_SAMPLE))

    def test_paired_course_comparison_only_clips_lift(self):
        arm = self.controller(HOME_SAMPLE, compare=True).arm
        arm.clip_lift = True
        arm.send_action(arm.get_observation())
        arm.bus.enable_torque()
        arm.send_action({"gripper.pos": 50.0})
        self.assertEqual(arm.target[5], 50.0)
        arm.running = True
        arm.send_action({"shoulder_lift.pos": -20.0, "elbow_flex.pos": 24.0, "gripper.pos": 40.0})
        np.testing.assert_array_equal(arm.target[[1, 2, 5]], [-27, 32, 40])
        arm.send_action({"shoulder_lift.pos": -28.0, "elbow_flex.pos": 33.0})
        np.testing.assert_array_equal(arm.target[[1, 2, 5]], [-28, 33, 40])
        stats = arm.summary["clipped_lift"]
        self.assertEqual(stats["steps"], 1)
        self.assertEqual(stats["first_step"], 1)
        self.assertEqual(stats["joints"]["shoulder_lift"], 1)
        self.assertEqual(stats["joints"]["elbow_flex"], 1)
        self.assertEqual(stats["joints"]["gripper"], 0)

    def test_change_and_lag_are_distinct_across_handoff(self):
        arm = self.controller(HOME_SAMPLE, compare=True).arm
        arm.send_action(arm.get_observation())
        arm.bus.enable_torque()
        # A partial Reset command leaves an eight-tick tracking error.
        arm.env.drives["right"].apply = lambda q: None
        elbow = arm.target[2]
        arm.send_action({"elbow_flex.pos": elbow - 8 * 360 / 4095})
        arm.running = True
        arm.send_action({"elbow_flex.pos": elbow - 10 * 360 / 4095})
        arm.send_action({"gripper.pos": arm.target[5] + 10})
        phases = arm.summary["simulated_ticks"]
        self.assertEqual(phases["reset"]["commands"], 1)
        self.assertEqual(phases["reset"]["arm_changes_over_two"], 1)
        lift = phases["lift"]
        self.assertEqual(lift["commands"], 2)
        self.assertEqual(lift["first_target_change"], [0, 0, -2, 0, 0, 0])
        self.assertEqual(lift["first_target_minus_position"], [0, 0, -10, 0, 0, 0])
        self.assertEqual(lift["max_abs_previous_target_minus_position"][2], 10)
        self.assertEqual(lift["arm_changes_over_two"], 0)
        self.assertEqual(lift["jaw_changes_over_two"], 1)
        self.assertEqual(len(arm.paths["reset"]["virtual_position"]), 1)
        targets = arm.paths["lift"]["virtual_target"]
        self.assertAlmostEqual(float(targets[1][5] - targets[0][5]), 10.0, places=4)
        self.assertGreater(arm.paths["lift"]["virtual_position"][0][2], targets[0][2])

    def test_comparison_distinguishes_local_limit_from_encoder_range(self):
        state = r.normalized(PROFILE, HOME_SAMPLE)
        opened = state.copy()
        opened[-1] = 50
        summary = compare_path([state, opened], np.zeros(6))
        self.assertEqual(summary["first_local_rejection"][0], 2)
        self.assertIn("gripper", summary["first_local_rejection"][1])
        self.assertGreater(min(summary["min_calibration_margin_ticks"]), 0)
        self.assertEqual(set(summary["jaw_table_model_mm"]), {"console", "fitted"})

    def test_one_session_from_reset_through_the_last_action(self):
        ctrl = self.controller(SAVED)
        bus = ctrl.arm.bus
        ctrl.arm.configure = Mock(side_effect=AssertionError("would cycle torque"))
        with (
            patch.object(bus, "disconnect", wraps=bus.disconnect) as close,
            patch.object(bus, "enable_torque", wraps=bus.enable_torque) as enables,
            patch.object(ctrl, "open_robots", wraps=ctrl.open_robots) as opens,
        ):
            result = ctrl.automatic()
        self.assertTrue(result["continuous_simulated_hold"])
        self.assertEqual(opens.call_count, 1)
        self.assertEqual(enables.call_count, 6)
        close.assert_called_once_with(disable_torque=True)
        self.assertFalse(bus.enabled)
        ctrl.arm.configure.assert_not_called()

    def test_broad_start_without_strict_reset_never_starts(self):
        ctrl = self.controller([2216, 1194, 2779, 2802, 2137, 2380])
        ctrl.home = lambda task, robots: ctrl.arm.bus.enable_torque()
        with self.assertRaisesRegex(RuntimeError, "strict Reset"):
            ctrl.automatic()
        ctrl.policy.reset.assert_not_called()
        self.assertEqual(ctrl.arm.env.steps, 0)
        self.assertFalse(ctrl.arm.bus.enabled)

    def test_strict_reference_is_reached_before_policy(self):
        ctrl = self.controller([2216, 1194, 2779, 2802, 2137, 2380])
        target = [2215, 1015, 2892, 2825, 2139, 2380]
        result = ctrl.automatic(settle_ticks=target)
        self.assertEqual(result["settle_ticks"], target)
        np.testing.assert_allclose(result["after_reset"], r.normalized(PROFILE, target), atol=0.001)
        self.assertEqual(result["reset_matches"], 6)
        self.assertTrue(result["continuous_simulated_hold"])

    def test_invalid_settling_pose_does_not_run(self):
        for ticks in ([2216, 1194, 2779, 2802, 2137, 2380], [*HOME_SAMPLE[:5], 9999]):
            ctrl = self.controller(HOME_SAMPLE)
            with self.assertRaises((ValueError, RuntimeError)):
                ctrl.automatic(settle_ticks=ticks)
            ctrl.policy.reset.assert_not_called()
            self.assertFalse(ctrl.arm.bus.enabled)

    def test_loss_of_hold_during_inference_prevents_first_send(self):
        ctrl = self.controller(HOME_SAMPLE)

        def drop(obs):
            ctrl.arm.bus.enabled.clear()
            return obs["state"]["right_arm"]

        ctrl.policy.policy.get_action = drop
        with self.assertRaisesRegex(RuntimeError, "Lost simulated hold"):
            ctrl.automatic()
        self.assertEqual(ctrl.arm.env.steps, 0)

    def test_leaving_reset_during_inference_prevents_first_send(self):
        ctrl = self.controller(HOME_SAMPLE)

        def shift(obs):
            ctrl.arm.env.drives["right"].apply(r.normalized(PROFILE, [2217, 1196, 2782, 2803, 2139, 2380]))
            return obs["state"]["right_arm"]

        ctrl.policy.policy.get_action = shift
        with self.assertRaisesRegex(RuntimeError, "Left strict Reset"):
            ctrl.automatic()
        self.assertEqual(ctrl.arm.env.steps, 0)
        self.assertFalse(ctrl.arm.bus.enabled)

    def test_v2_wrist_preserves_rgb_and_handedness(self):
        ctrl = self.controller(HOME_SAMPLE)
        rgb = np.zeros((480, 640, 3), np.uint8)
        rgb[50, 3] = [251, 17, 0]
        ctrl.arm.images.return_value = {"front": np.zeros_like(rgb), "wrist": rgb}
        frames = ctrl.images("lift")
        np.testing.assert_array_equal(frames["wrist"], rgb)
        self.assertFalse(frames["front"].any())

    def test_off_target_travels_before_run(self):
        ctrl = self.controller(SAVED)
        result = ctrl.automatic()
        self.assertGreater(result["reset_steps"], 0)
        self.assertEqual(result["reset_matches"], 6)
        self.assertEqual(result["steps"], 3)
        self.assertEqual(result["physical_commands"], 0)

    def test_failed_reset_never_starts_policy(self):
        ctrl = self.controller(SAVED)
        ctrl.arm.env.drives["right"].apply = lambda q: None
        with self.assertRaisesRegex(RuntimeError, "Reset stalled"):
            ctrl.automatic()
        ctrl.policy.reset.assert_not_called()
        self.assertEqual(ctrl.arm.env.steps, 0)

    def test_return_and_lift_keeps_angle_correction_out_of_reset(self):
        ctrl = self.controller(SAVED)
        ctrl.correction = np.array([6.34, 2.90, -6.85, -3.37, 0.0, 0.0])
        result = ctrl.automatic(match_sample=True)
        self.assertTrue(result["match_sample"])
        self.assertGreater(result["reset_steps"], 15)
        np.testing.assert_allclose(result["after_reset"], r.normalized(PROFILE, HOME_SAMPLE), atol=0.001)
        np.testing.assert_allclose(result["initial_delta"], np.zeros(6), atol=0.001)
