"""Exercise Lift release with an in-memory servo bus only."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from test_try_home_lift import Bus

from scripts.hold_home_pose import HoldFeedback, hold, stationary_check
from scripts.lift_episode import LiftEpisode, command
from scripts.lift_pause import LiftPause
from scripts.test_live_lift import PROFILE, REST, follow
from scripts.try_home_lift import IDS, LIFT_START, START, run_once


def after_hold(*keys):
    # One poll before freeze followed by >5 seconds of regular verified samples.
    return iter([-1] * 83 + list(keys))


class Bench(Bus):
    def __init__(self, ticks=REST):
        super().__init__()
        self.batches = []
        for i, t in enumerate(ticks, 1):
            self.data[i][56:58] = int(t).to_bytes(2, "little")

    def syncWriteTxOnly(self, port, address, width, packet, size):
        assert address == 42 and width == 6 and size == len(packet) and size % 7 == 0
        self.batches.append(packet)
        for k in range(0, size, 7):
            i = packet[k]
            row = self.data[i]
            assert row[40] == 1
            assert bytes(packet[k + 1 : k + 7]) == command(int.from_bytes(row[56:58], "little"))
            row[42:48] = bytes(packet[k + 1 : k + 7])
        return 0


class PauseTest(unittest.TestCase):
    def setUp(self):
        self.bus = Bench()
        self.panel = SimpleNamespace(emergency=False, window="test")
        self.report = {"samples": []}
        self.clock = lambda: self.bus.now
        self.pause = LiftPause(self.panel, PROFILE, self.report, self.clock)
        self.pause.draw = Mock()
        self.keys = after_hold(ord("s"), ord("d"))
        self.enterContext(patch("scripts.lift_pause.cv.getWindowProperty", return_value=1))
        self.enterContext(patch("scripts.lift_pause.cv.waitKey", side_effect=self.key))

    def key(self, delay):
        self.assertTrue(all(self.bus.data[i][40] == 1 for i in IDS))
        self.bus.now += 0.0625
        return next(self.keys)

    def stationary(self, *, release_at=5):
        q = np.array([2217, 1195, 2787, 2803, 2139, 2380])
        self.bus = Bench(q)
        for i in IDS:
            self.bus.data[i][42:44] = int(q[i - 1] + 81).to_bytes(2, "little")

        def held(phase):
            self.bus.now += 0.012
            return self.bus.now < release_at

        self.panel.show = held
        self.panel.pressed = True
        self.trace = HoldFeedback(self.bus)
        try:
            with patch.object(LiftPause, "draw", self.pause.draw):
                return stationary_check(self.trace, None, q, self.panel, [], self.report, self.clock)
        finally:
            self.assertFalse(self.bus.batches)
            for i in IDS:
                self.assertEqual(self.bus.data[i][40], 0)
                self.assertEqual(self.bus.goals[i], [q[i - 1]])

    def test_stationary_keeps_original_targets_until_confirmation(self):
        self.assertTrue(self.stationary())
        self.assertGreaterEqual(self.report["pause"]["prompt_after_s"], 5.0)
        self.assertEqual(self.report["pause"]["exit"], "operator confirmed support")

    def test_stationary_incomplete_start_never_pauses(self):
        self.assertFalse(self.stationary(release_at=0.55))
        self.assertNotIn("pause", self.report)

    def test_stationary_escape_is_not_success(self):
        self.keys = iter([27])
        self.assertFalse(self.stationary())
        self.assertEqual(self.report["pause"]["exit"], "emergency")

    def test_stationary_logs_low_gripper_voltage_and_stops(self):
        def dip(remaining):
            self.bus.data[6][62] = 107

        self.pause.draw.side_effect = dip
        with self.assertRaisesRegex(RuntimeError, "10.7 V"):
            self.stationary()
        self.assertEqual(self.trace.rows[-1][1:5], (6, 55, 0, 0))
        self.assertEqual(self.trace.rows[-1][5][7], 107)

    def test_stationary_logs_corrupt_reply_without_retry(self):
        def corrupt(remaining):
            original = self.bus.readTxRx
            self.bus.readTxRx = lambda port, i, reg, n: (
                ([], -7, 0) if (i, reg) == (6, 55) else original(port, i, reg, n)
            )

        self.pause.draw.side_effect = corrupt
        with self.assertRaisesRegex(OSError, "ID 6 at 55"):
            self.stationary()
        self.assertEqual(self.trace.rows[-1][1:], (6, 55, -7, 0, []))

    def test_stationary_drift_cuts_torque_without_retargeting(self):
        def shift(remaining):
            self.bus.data[3][56:58] = (2787 + 5).to_bytes(2, "little")

        self.pause.draw.side_effect = shift
        with self.assertRaisesRegex(RuntimeError, "Drift while holding"):
            self.stationary()
        self.assertNotIn("prompt_after_s", self.report["pause"])

    def attempt(self, *, interrupt=False):
        model = Mock()
        end = REST + [-1, -3, -24, 20, 3, 134]
        model.predict.return_value = end

        def held():
            self.bus.now += 0.01
            return not (interrupt and len(self.bus.goals[4]) > 1)

        def move():
            return follow(self.bus, None, model, REST, end, held, self.report, self.clock, pause=self.pause)

        try:
            return hold(self.bus, None, REST, held, [], self.clock, after_hold=move)
        finally:
            self.assertTrue(all(self.bus.data[i][40] == 0 for i in IDS))
            model.predict.assert_called_once()

    def test_release_during_partial_write_cancels_only_outstanding_goals(self):
        self.bus.stuck = True
        self.assertFalse(self.attempt(interrupt=True))
        self.assertEqual(len(self.bus.batches), 1)
        self.assertEqual(self.bus.batches[0][::7], [3, 4])
        self.assertEqual(self.report["pause"]["ticks"], REST.tolist())
        self.assertEqual(self.report["pause"]["exit"], "operator confirmed support")
        self.assertGreaterEqual(self.report["pause"]["monitored_s"], 5.0)
        self.assertEqual(len(self.bus.goals[6]), 1)

    def test_completion_holds_until_explicit_confirmation(self):
        self.keys = after_hold(ord("d"), -1, ord("s"), ord("d"))
        self.assertTrue(self.attempt())
        self.assertGreaterEqual(self.report["pause"]["prompt_after_s"], 5.0)
        self.assertGreater(self.report["pause"]["monitored_s"], self.report["pause"]["prompt_after_s"])
        self.assertEqual(self.report["pause"]["exit"], "operator confirmed support")
        self.assertEqual(self.report["pause"]["ticks"], self.report["goal"])
        self.assertFalse(self.bus.batches)

    def test_emergency_does_not_command_a_pause(self):
        self.bus.stuck = True
        self.panel.emergency = True
        self.assertFalse(self.attempt(interrupt=True))
        self.assertFalse(self.bus.batches)
        self.assertNotIn("pause", self.report)

    def test_escape_during_hold(self):
        self.keys = iter([-1, 27])
        self.assertTrue(self.attempt())
        self.assertEqual(self.report["pause"]["exit"], "emergency")
        self.assertNotIn("prompt_after_s", self.report["pause"])

    def test_early_confirmations_never_schedule_release(self):
        self.keys = iter([-1, ord("s"), ord("d")] + [-1] * 105 + [ord("d"), 27])
        self.assertTrue(self.attempt())
        self.assertGreater(self.report["pause"]["monitored_s"], 6)
        self.assertEqual(self.report["pause"]["exit"], "emergency")
        self.assertEqual([call.args[0] for call in self.pause.draw.call_args_list], [5, 4, 3, 2, 1, 0])

    def test_keys_held_across_prompt_must_be_released(self):
        self.keys = iter([-1] * 70 + [ord("s")] * 20 + [ord("d"), -1, ord("d"), 27])
        self.assertTrue(self.attempt())
        self.assertEqual(self.report["pause"]["exit"], "emergency")

    def test_stale_confirmation_does_not_disable_torque(self):
        self.keys = after_hold(ord("s"), *([-1] * 81), ord("d"), 27)
        self.assertTrue(self.attempt())
        self.assertEqual(self.report["pause"]["exit"], "emergency")

    def test_loss_of_feedback_in_fourth_second_cuts_hold(self):
        def late_delay(remaining):
            if remaining == 2:
                self.bus.now += 0.2

        self.pause.draw.side_effect = late_delay
        with self.assertRaisesRegex(RuntimeError, "Lost pause feedback"):
            self.attempt()
        self.assertNotIn("prompt_after_s", self.report["pause"])

    def test_stall_does_not_enter_hold(self):
        self.bus.stuck = True
        with self.assertRaisesRegex(RuntimeError, "No progress"):
            self.attempt()
        self.pause.draw.assert_not_called()
        self.assertFalse(self.bus.batches)

    def test_dropped_stop_packet_never_reports_holding(self):
        self.bus.stuck = True
        self.bus.syncWriteTxOnly = Mock(return_value=0)
        with self.assertRaisesRegex(RuntimeError, "drive state"):
            self.attempt(interrupt=True)
        self.pause.draw.assert_not_called()
        self.bus.syncWriteTxOnly.assert_called_once()

    def test_drift_terminates_without_chasing(self):
        def drift(_):
            self.bus.data[3][56:58] = int(REST[2]).to_bytes(2, "little")

        self.pause.draw.side_effect = drift
        with self.assertRaisesRegex(RuntimeError, "Drift"):
            self.attempt()
        self.assertFalse(self.bus.batches)

    def test_hot_gripper_terminates_hold(self):
        def heat(_):
            self.bus.data[6][63] = 49

        self.pause.draw.side_effect = heat
        with self.assertRaisesRegex(RuntimeError, "Motor 6 outside test limits"):
            self.attempt()
        self.assertFalse(self.bus.batches)

    def test_feedback_delay_stops_hold(self):
        def delay(_):
            self.bus.now += 0.2

        self.pause.draw.side_effect = delay
        with self.assertRaisesRegex(RuntimeError, "Lost pause feedback"):
            self.attempt()

    def test_expired_sample_cannot_be_written(self):
        self.bus.stuck = True
        self.pause.clock = Mock(side_effect=[0, 0.12])
        with self.assertRaisesRegex(RuntimeError, "Stale pose"):
            self.attempt(interrupt=True)
        self.assertFalse(self.bus.batches)

    def test_close_window_before_freeze(self):
        self.bus.stuck = True
        with patch("scripts.lift_pause.cv.getWindowProperty", return_value=0):
            self.assertFalse(self.attempt(interrupt=True))
        self.assertNotIn("pause", self.report)
        self.assertFalse(self.bus.batches)

    def test_disabled_joint_is_never_reenabled(self):
        def disable(_):
            self.bus.data[2][40] = 0

        self.pause.draw.side_effect = disable
        self.pause.poll = Mock(return_value=-1)
        with self.assertRaisesRegex(RuntimeError, "drive state"):
            self.attempt()
        self.assertFalse(self.bus.batches)

    def test_ramp_and_continuous_paths_reach_the_same_hold(self):
        for full in (False, True):
            start = LIFT_START if full else START
            self.bus = Bench(start)
            self.keys = after_hold(ord("s"), ord("d"))
            report = {"targets_requested": 0, "policy_calls": 1}
            pause = LiftPause(self.panel, PROFILE, report, self.clock)
            pause.draw = Mock()
            ep = None
            if full:
                ep = LiftEpisode(None, Mock(), PROFILE, None, None, None, None, None, report)
                ep.grip.target.return_value = 46.0
                ep.check_cameras = Mock()
                ep.predict = Mock(return_value=np.tile([-4.4, -78, 83, 66, 5.8, -1], (5, 1)))

            def held():
                self.bus.now += 0.01
                return len(self.bus.goals[3]) < 2

            result = run_once(
                self.bus,
                None,
                start,
                start + [-1, -3, -24, 22, 3, 28],
                held,
                [],
                self.clock,
                episode=ep,
                pause=pause,
            )
            self.assertIn(result, ("interrupted", "operator released"))
            self.assertEqual(report["pause"]["exit"], "operator confirmed support")
            self.assertTrue(all(self.bus.data[i][40] == 0 for i in IDS))
