"""Use the supervised hardware code on an in-memory bus. Never open devices."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from test_lift_pause import Bench, after_hold

from scripts import lift_episode
from scripts import try_home_lift as home
from scripts.course_lift_reset import check_path
from scripts.lift_episode import LiftEpisode
from scripts.lift_home import PROFILE, normalized, require_course_reset
from scripts.lift_pause import LiftPause

LIVE = np.array([2217, 1196, 2782, 2803, 2139, 2380])
NEAR = np.array([2219, 1023, 2836, 2821, 2139, 2380])
REST = np.array([2219, 1023, 2853, 2821, 2139, 2380])


class CourseSession(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.report = {}
        self.bus = Bench(NEAR)
        self.clock = lambda: self.bus.now
        self.panel = SimpleNamespace(emergency=False)
        self.pause = LiftPause(self.panel, PROFILE, self.report, self.clock)
        self.pause.draw = Mock()
        self.keys = after_hold(ord("s"), ord("d"))
        self.pause.poll = self.poll
        grip = Mock()
        grip.target.side_effect = lambda prev, q, **_: min(46, prev + 10)
        self.ep = LiftEpisode(None, grip, PROFILE, None, None, None, None, None, self.report)
        self.ep.check_cameras = Mock()
        self.ep.predict = Mock(side_effect=self.predict)
        self.enterContext(patch("serial.Serial", side_effect=AssertionError("unexpected serial open")))

    def poll(self):
        self.bus.now += 0.0625
        return next(self.keys)

    def predict(self, state):
        self.assertTrue(all(self.bus.data[i][40] for i in home.IDS))
        self.events.append("inference")
        return np.tile([*(state[:5] + [-0.1, -0.2, -2.1, 1.94, 0.1]), -3], (5, 1))

    def run_session(self, start=NEAR, *, auto=False, stop=None, stuck_elbow=False):
        self.bus = Bench(start)
        self.bus.auto = auto
        original = self.bus.writeTxRx

        def write(port, motor, reg, n, payload):
            if reg == 40:
                self.events.append(("enable" if payload[0] else "off", motor))
            if reg == 42:
                self.events.append(("goal", motor))
            result = original(port, motor, reg, n, payload)
            if stuck_elbow and motor == 3 and reg == 42:
                self.bus.data[3][56:58] = int(start[2]).to_bytes(2, "little")
            return result

        def held():
            self.bus.now += 0.005
            if stop:
                return not stop()
            return (
                not self.ep.predict.called
                or ("goal", 3) not in self.events[self.events.index("inference") :]
            )

        self.bus.writeTxRx = write
        try:
            return home.run_once(
                self.bus, None, start, None, held, [], self.clock, episode=self.ep, pause=self.pause
            )
        finally:
            self.assertTrue(all(self.bus.data[i][40] == 0 for i in home.IDS))

    def test_nonzero_reset_policy_and_normal_stop_do_not_cycle_torque(self):
        self.assertEqual(self.run_session(), "operator released")
        at = self.events.index("inference")
        self.assertEqual(self.events[-6:], [("off", i) for i in home.IDS])
        for i in home.IDS:
            self.assertIn(("enable", i), self.events[:at])
            self.assertEqual(self.events.count(("enable", i)), 1)
            self.assertEqual(self.events.count(("off", i)), 1)
            self.assertEqual(self.bus.goals[i][0], NEAR[i - 1])
        self.assertIn(("goal", 3), self.events[at + 1 :])
        self.assertTrue(self.report["handoff_verified"])
        self.assertEqual(self.report["reset_steps"], 7)
        state = require_course_reset(self.report["after_reset"])
        self.assertFalse(np.array_equal(state, normalized(PROFILE, NEAR)))
        np.testing.assert_array_equal(self.ep.predict.call_args.args[0], state)
        self.assertEqual(self.report["pause"]["exit"], "operator confirmed support")

    def test_already_reset_uses_current_hold_with_auto_enable(self):
        self.assertEqual(self.run_session(REST, auto=True), "operator released")
        self.assertEqual(self.report["reset_steps"], 0)
        self.assertEqual(self.report["after_reset"], REST.tolist())
        self.assertFalse(any(event[0] == "enable" for event in self.events))

    def reach_target_limit(self):
        # Bring the test boundary to within a single tick of the measured
        # Reset. Use the actual inference, write and pause control flow.
        upper = lift_episode.HI.astype(float)
        upper[3] = normalized(PROFILE, REST)[3] + 0.01
        with patch.object(lift_episode, "HI", upper):
            return self.run_session(REST, stop=lambda: False)

    def test_limit_cancels_the_entire_step_and_enters_verified_hold(self):
        self.assertEqual(self.reach_target_limit(), "joint target limited")
        limit = self.report["target_limit"]
        self.assertEqual(limit["step"], 1)
        self.assertEqual(limit["requested_ticks"][3], REST[3] + 1)
        self.assertEqual(limit["limited_ticks"][3], REST[3])
        self.assertNotEqual(limit["limited_ticks"][2], REST[2])
        self.assertEqual(limit["last_sent_ticks"], REST.tolist())
        self.assertEqual(self.report["targets_requested"], 0)
        for i in home.IDS:
            self.assertEqual(self.bus.goals[i], [REST[i - 1]])
            self.assertEqual(self.events.count(("off", i)), 1)
        self.assertFalse(self.bus.batches)
        self.assertGreaterEqual(self.report["pause"]["monitored_s"], 5)
        self.assertEqual(self.report["pause"]["exit"], "operator confirmed support")

    def test_drive_fault_during_limit_hold_still_stops_immediately(self):
        def dip(_remaining):
            self.bus.data[3][62] = 70

        self.pause.draw.side_effect = dip
        with self.assertRaisesRegex(RuntimeError, "7.0 V"):
            self.reach_target_limit()
        self.assertIn("target_limit", self.report)
        self.assertNotIn("prompt_after_s", self.report["pause"])
        self.assertEqual(self.report["pause"]["samples"], 1)

    def test_alternate_route_uses_same_course_target(self):
        report = {}
        path = check_path(LIVE, report)
        self.assertLess(report["reset_clearance_mm"]["direct"]["console"]["min_mm"], 0)
        self.assertEqual(report["reset_path"], "shoulder_first")
        for result in report["reset_clearance_mm"]["shoulder_first"].values():
            self.assertGreater(result["min_mm"], 0)
        np.testing.assert_array_equal(path[0], LIVE)
        require_course_reset(path[-1])
        self.assertLessEqual(np.max(abs(np.diff(path, axis=0))), 1)
        self.assertTrue((np.diff(abs(path - home.LIFT_START), axis=0) <= 0).all())

    def test_entire_measured_approach_keeps_all_six_holds(self):
        self.assertEqual(self.run_session(LIVE), "operator released")
        self.assertEqual(self.report["reset_steps"], 209)
        self.assertEqual(self.report["after_reset"], [2235, 1048, 2843, 2835, 2138, 2365])
        at = self.events.index("inference")
        for motor in home.IDS:
            self.assertEqual(self.events.count(("enable", motor)), 1)
            self.assertEqual(self.events.count(("off", motor)), 1)
            self.assertNotIn(("off", motor), self.events[:at])
            self.assertEqual(self.bus.goals[motor][0], LIVE[motor - 1])
        self.assertTrue(self.report["handoff_verified"])

    def test_elbow_stall_during_reset_prevents_inference(self):
        with self.assertRaisesRegex(RuntimeError, "Tracking stop on ID 3"):
            self.run_session(LIVE, stuck_elbow=True)
        self.ep.predict.assert_not_called()
        self.assertEqual(max(self.bus.goals[3]), LIVE[2] + home.MAX_LEAD)
        self.assertNotIn("handoff_verified", self.report)

    def test_no_clear_route_rejects_before_any_write(self):
        with (
            patch("scripts.course_lift_reset.geometry", return_value={"console": {"min_mm": -1}}),
            self.assertRaisesRegex(RuntimeError, "table contact"),
        ):
            self.run_session()
        self.assertFalse(self.events)
        self.ep.predict.assert_not_called()

    def test_release_in_reset_never_starts_policy(self):
        self.assertEqual(self.run_session(stop=lambda: len(self.bus.goals[3]) > 2), "interrupted")
        self.ep.predict.assert_not_called()
        self.assertEqual(self.report["pause"]["exit"], "operator confirmed support")

    def test_torque_loss_during_first_inference_is_not_recovered(self):
        def lose_hold(state):
            result = self.predict(state)
            self.bus.data[2][40] = 0
            return result

        self.ep.predict.side_effect = lose_hold
        with self.assertRaisesRegex(RuntimeError, "Motor settings changed"):
            self.run_session()
        self.assertEqual(self.events[self.events.index("inference") + 1 :], [("off", i) for i in home.IDS])

    def test_leaving_reset_during_inference_prevents_policy_write(self):
        def drift(state):
            result = self.predict(state)
            self.bus.data[3][56:58] = (2842).to_bytes(2, "little")
            return result

        self.ep.predict.side_effect = drift
        with self.assertRaisesRegex(RuntimeError, "strict course Reset"):
            self.run_session()
        self.assertNotIn("handoff_verified", self.report)
