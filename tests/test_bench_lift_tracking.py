import unittest
from types import SimpleNamespace
from unittest.mock import patch

from test_lift_pause import Bench, after_hold

from scripts.bench_lift_tracking import PROFILE, REST, LiftPause, TrackingPause, attempt, plan


class BenchTracking(unittest.TestCase):
    def setUp(self):
        self.bus = Bench(REST)
        self.log = {}
        self.keys = after_hold(ord("s"), ord("d"))
        self.panel = SimpleNamespace(pressed=True, emergency=False, show=self.show)
        self.enterContext(patch.object(LiftPause, "poll", side_effect=self.key))
        self.enterContext(patch.object(LiftPause, "draw"))

    def show(self, phase):
        self.bus.now += 0.012
        return True

    def key(self):
        self.bus.now += 0.0625
        return next(self.keys)

    def trial(self, q=REST):
        try:
            return attempt(self.bus, None, q.copy(), self.panel, self.log, lambda: self.bus.now)
        finally:
            for i, t in enumerate(REST, 1):
                self.assertEqual(self.bus.data[i][40], 0)
                self.assertIn(self.bus.goals[i], [[], [t], [t, t - 8]] if i == 3 else [[], [t]])

    def test_only_elbow_may_move(self):
        self.assertTrue(self.trial())
        self.assertEqual(self.bus.goals[3], [2783, 2775])
        self.assertGreaterEqual(self.log["pause"]["monitored_s"], 5)

    def test_stalled_at_lead_limit(self):
        self.bus.stuck = True
        with self.assertRaisesRegex(RuntimeError, "Tracking stop on ID 3"):
            self.trial()
        self.assertLess(self.log["elbow"][-1]["seconds"], 0.4)
        self.assertNotIn("pause", self.log)
        self.assertEqual(self.bus.goals[3], [2783, 2775])

    def test_wrong_start_or_changed_limit_rejected_before_writes(self):
        with self.assertRaisesRegex(RuntimeError, "Different pose"):
            self.trial(REST + [0, -3, 0, 0, 0, 0])
        with patch("scripts.bench_lift_tracking.MAX_LEAD", 9), self.assertRaises(RuntimeError):
            plan(REST)
        self.assertFalse(any(self.bus.goals))

    def test_cancel_before_start(self):
        self.panel.pressed = False
        self.assertFalse(self.trial())
        self.assertFalse(any(self.bus.goals))

    def test_release_during_tracking_cancels_travel(self):
        self.bus.stuck = True
        self.panel.show = lambda phase: self.show(phase) and len(self.bus.goals[3]) < 2
        self.assertFalse(self.trial())
        self.assertEqual(self.bus.batches, [[3, *(2783).to_bytes(2, "little"), 0, 0, 50, 0]])
        self.assertEqual(self.log["pause"]["ticks"], REST.tolist())

    def test_bad_feedback_stops_instead_of_waiting(self):
        def dip(phase):
            if len(self.bus.goals[3]) == 2:
                self.bus.data[6][62] = 107
            return self.show(phase)

        self.panel.show = dip
        with self.assertRaisesRegex(RuntimeError, "10.7 V"):
            self.trial()
        self.assertNotIn("pause", self.log)

    def test_brief_gripper_dip_only_in_verified_hold(self):
        def dip():
            samples = self.log.get("pause", {}).get("samples", 0)
            self.bus.data[6][62] = 108 if 64 <= samples < 72 else 120
            return self.key()

        with patch.object(LiftPause, "poll", side_effect=dip):
            self.assertTrue(self.trial())
        (event,) = self.log["gripper_dips"]
        self.assertEqual(event["min_V"], 10.8)
        self.assertEqual(event["elapsed_s"], 0.5)
        self.assertEqual(event["recovery_V"], 12)

    def test_seven_volts_immediately_stops_a_verified_hold(self):
        def dip():
            samples = self.log.get("pause", {}).get("samples", 0)
            self.bus.data[6][62] = 70 if samples == 35 else 120
            return self.key()

        with (
            patch.object(LiftPause, "poll", side_effect=dip),
            self.assertRaisesRegex(RuntimeError, "7.0 V"),
        ):
            self.trial()
        self.assertEqual(self.log["pause"]["samples"], 35)
        self.assertNotIn("gripper_dips", self.log)

    def test_persistent_dip_shuts_down(self):
        def dip(remaining):
            if remaining == 4:
                self.bus.data[6][62] = 107

        with patch.object(LiftPause, "draw", side_effect=dip), self.assertRaisesRegex(RuntimeError, "1 s"):
            self.trial()
        self.assertEqual(self.log["gripper_dips"][0]["elapsed_s"], 1)

    def test_only_small_idle_gripper_dips_can_be_filtered(self):
        for motor, reg, value in [
            (5, 62, 108),
            (6, 62, 106),
            (6, 62, 129),
            (6, 63, 48),
            (6, 65, 1),
            (6, 66, 1),
            (6, 58, 1),
            (6, 55, 0),
        ]:
            with self.subTest(motor=motor, reg=reg, value=value):
                bus = Bench(REST)
                pause = TrackingPause(self.panel, PROFILE, {"pause": {"samples": 1}}, lambda: 0.0)
                pause.used = True
                bus.data[6][62] = 108
                bus.data[motor][reg] = value
                with self.assertRaises(RuntimeError):
                    pause.feedback(bus, None, motor)

    def test_recovery_before_deadline_and_separate_events(self):
        log = {"pause": {"samples": 1}}
        pause = TrackingPause(self.panel, PROFILE, log, lambda: self.bus.now)
        pause.used = True
        for t, v in [(0, 107), (0.999, 120), (2, 109), (2.1, 120)]:
            self.bus.now = t
            self.bus.data[6][62] = v
            self.assertEqual(pause.feedback(self.bus, None, 6), 2380)
        self.assertEqual(len(log["gripper_dips"]), 2)

    def test_dip_during_motion_of_another_joint_stops(self):
        def move(remaining):
            if remaining == 3:
                self.bus.data[6][62] = 108
                self.bus.data[1][56] += 1

        with (
            patch.object(LiftPause, "draw", side_effect=move),
            self.assertRaisesRegex(RuntimeError, "Motion"),
        ):
            self.trial()
