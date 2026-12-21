"""Simulated-only tests for the one-shot local Lift button."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts import try_home_lift as m


class Bus:
    def __init__(self):
        self.data = [bytearray(80) for _ in range(7)]
        self.now = 0
        self.goals = [[] for _ in range(7)]
        self.auto = True
        self.stuck = False
        self.fault = False
        self.expected_limits = [100] * 7
        for i in m.IDS:
            v = self.data[i]
            v[55] = 1
            v[56:58] = int(m.START[i - 1]).to_bytes(2, "little")
            v[62:64] = bytes([120, 32])

    def readTxRx(self, port, i, reg, n):
        return list(self.data[i][reg : reg + n]), 0, 0

    def writeTxRx(self, port, i, reg, n, payload):
        assert i in m.IDS and reg in (40, 42, 48)
        v = self.data[i]
        v[reg : reg + n] = bytes(payload)
        if reg == 42:
            assert v[48:50] == self.expected_limits[i].to_bytes(2, "little")
            assert v[44:48] == bytes([0, 0, 50, 0])
            self.goals[i].append(int.from_bytes(v[42:44], "little"))
            if self.auto:
                v[40] = 1
            if not self.stuck:
                v[56:58] = v[42:44]
            if self.fault and i == 4:
                return -1, 0
        return 0, 0

    def go(self, limit=5, stall=False):
        def held():
            self.now += 0.2 if stall else 0.012
            return self.now < limit

        self.log = []
        return m.run_once(
            self, None, m.START, m.START + [-1, -3, -24, 22, 3, 28], held, self.log, clock=lambda: self.now
        )


class Trial(unittest.TestCase):
    def preflight(self, ticks, *, after=None, full=True):
        bus = Bus()
        for i, t in enumerate(ticks, 1):
            bus.data[i][56:58] = int(t).to_bytes(2, "little")
            bus.data[i][48:50] = m.LIMIT.to_bytes(2, "little")
        with (
            patch.object(m, "verify"),
            patch.object(m, "positions", side_effect=[ticks, ticks if after is None else after]),
            patch.object(bus, "writeTxRx", side_effect=AssertionError("unexpected motor write")),
        ):
            return m.preflight(bus, None, full=full)

    def test_full_start_uses_course_reset_and_home_right_calibration(self):
        np.testing.assert_array_equal(m.LIFT_START, [2244, 1048, 2876, 2853, 2138, 2357])
        for ticks in (m.LIFT_START, [2215, 1015, 2892, 2825, 2139, 2380]):
            np.testing.assert_array_equal(self.preflight(ticks), ticks)
        with self.assertRaisesRegex(RuntimeError, "shoulder_lift, elbow_flex, wrist_flex"):
            self.preflight([2217, 1196, 2782, 2803, 2139, 2380])
        with self.assertRaisesRegex(RuntimeError, "strict course Reset"):
            self.preflight([2102, 1183, 2841, 2767, 2113, 2369])

    def test_full_start_respects_edges_in_encoder_units(self):
        from scripts.lift_home import reset_ranges

        for j, bounds in enumerate(reset_ranges()):
            for bound, direction in zip(bounds, (-1, 1), strict=True):
                q = m.LIFT_START.copy()
                q[j] = bound
                m.require_course_reset(q)
                q[j] += direction
                with self.assertRaisesRegex(RuntimeError, "strict course Reset"):
                    self.preflight(q)

    def test_workspace_is_still_checked_inside_course_reset(self):
        q = m.LIFT_START.copy()
        q[2] = 2911
        m.require_course_reset(q)
        with self.assertRaisesRegex(RuntimeError, "Outside Lift workspace"):
            self.preflight(q)

    def test_actual_drift_takes_priority_over_reference_error(self):
        before = m.LIFT_START + 6
        with self.assertRaisesRegex(RuntimeError, "Arm moved during preflight"):
            self.preflight(before, after=before + 3)

    def test_one_target_fixture_is_unchanged(self):
        for sign in (-1, 1):
            at_limit = m.START + sign * 5
            np.testing.assert_array_equal(self.preflight(at_limit, full=False), at_limit)
            with self.assertRaisesRegex(RuntimeError, "recorded starting pose"):
                self.preflight(m.START + sign * 6, full=False)

    def test_postflight_records_delayed_drop_without_writes(self):
        bus = Bus()
        start = m.LIFT_START.tolist()
        dropped = (m.LIFT_START + [0, -35, 373, 0, 0, 0]).tolist()
        report = {"mode": "full", "steps": [[0.6, *start, *start]]}
        with (
            patch.object(m, "verify"),
            patch.object(m.time, "sleep"),
            patch.object(m, "positions", side_effect=[start] * 5 + [dropped] * 11),
        ):
            m.postflight(bus, None, {}, report)
        self.assertEqual(report["after"], dropped)
        self.assertEqual(report["peak_change_after_stop_ticks"], [0, 35, 373, 0, 0, 0])
        self.assertFalse(any(bus.goals))

    def test_full_screen_only_shortens_a_valid_move(self):
        state = np.array([0, 0, 0, 0, 0, 23.0])
        decoder = Mock()
        decoder.target.return_value = 33.0
        pred = np.tile([0, -0.4, -2.63, 2.54, 0, -3], (30, 1))
        with self.assertRaisesRegex(RuntimeError, "Outside reviewed motion"):
            m.target(m.LIFT_START, state, pred, decoder, 1343)
        end = m.target(m.LIFT_START, state, pred, decoder, 1343, full=True)
        np.testing.assert_equal(end - m.LIFT_START, [0, -5, -28, 28, 0, 28])
        for col, value in [(2, -4.1), (2, 1), (3, 0), (3, 19), (5, 1)]:
            changed = pred.copy()
            changed[0, col] = value
            with self.assertRaises(RuntimeError):
                m.target(m.LIFT_START, state, changed, decoder, 1343, full=True)

    def test_decoding(self):
        decoder = Mock()
        decoder.target.return_value = 32.78
        s = np.array([0.0, 0, 0, 0, 0, 22.78])
        pred = np.tile([-0.05, -0.3, -2.116, 1.96, 0.28, -4.7], (30, 1))
        q = m.target(m.START, s, pred, decoder, 1343)
        np.testing.assert_equal(q - m.START, [-1, -3, -24, 22, 3, 28])
        for j, k, x in [
            (0, 2, 2),
            (0, 3, -2),
            (0, 0, 10),
            (0, 1, -1),
            (0, 5, 1),
            (3, 5, 1),
            (1, 4, np.nan),
        ]:
            p = pred.copy()
            p[j, k] = x
            with self.assertRaises(RuntimeError):
                m.target(m.START, s, p, decoder, 1343)

    def test_hold(self):
        for auto in (True, False):
            bus = Bus()
            bus.auto = auto
            self.assertEqual(bus.go(), "first target reached")
            for i in m.IDS:
                self.assertEqual(bus.goals[i][0], m.START[i - 1])
                self.assertLessEqual(max(abs(np.diff(bus.goals[i]))), 2)
                self.assertLessEqual(max(abs(np.array(bus.goals[i]) - m.START[i - 1])), 28)
                self.assertEqual(bus.data[i][40], 0)

    def test_stops(self):
        for reason in ["no hold", "release", "stuck", "fault", "stall"]:
            bus = Bus()
            bus.stuck = reason == "stuck"
            bus.fault = reason == "fault"
            if reason == "no hold":
                self.assertEqual(bus.go(limit=0), "cancelled")
                self.assertFalse(any(bus.goals))
            elif reason == "release":
                self.assertEqual(bus.go(limit=0.5), "interrupted")
                self.assertLess(len(bus.goals[6]), 15)
            else:
                with self.assertRaises((RuntimeError, OSError)):
                    bus.go(stall=reason == "stall")
            self.assertTrue(all(v[40] == 0 for v in bus.data))

    def test_deadline_and_window_delay_are_distinct(self):
        last = [2.0899, 2104, 1189, 2834, 2769, 2114, 2371, 2104, 1190, 2841, 2767, 2113, 2369]
        m.check_deadline(2.0899, [last])
        with self.assertRaisesRegex(RuntimeError, "ID 3 was 7 ticks"):
            m.check_deadline(2.1, [last])
        bus = Bus()
        with self.assertRaisesRegex(RuntimeError, "Window stalled"):
            bus.go(stall=True)
        self.assertTrue(all(v[40] == 0 for v in bus.data))

    def test_button(self):
        with patch.multiple(
            m.cv,
            namedWindow=Mock(),
            setMouseCallback=Mock(),
            imshow=Mock(),
            waitKey=Mock(return_value=-1),
            getWindowProperty=Mock(return_value=1),
        ):
            panel = m.StartPanel()
            self.assertTrue(panel.show("ready"))
            self.assertFalse(panel.holding())
            panel.mouse(m.cv.EVENT_LBUTTONDOWN, 180, 210, 0, None)
            self.assertTrue(panel.holding())
            panel.mouse(m.cv.EVENT_LBUTTONUP, 180, 210, 0, None)
            self.assertFalse(panel.holding())


class EpisodeTest(unittest.TestCase):
    def setUp(self):
        import json

        from scripts.lift_episode import LiftEpisode

        self.bus = Bus()
        for i, q in enumerate(m.LIFT_START, 1):
            self.bus.data[i][56:58] = int(q).to_bytes(2, "little")
        profile = json.loads((m.D / "installed-home-right.json").read_text())
        self.trial = json.loads((m.D / "lift-full-01.json").read_text())
        # Replay the measured request relative to course Reset. Absolute goals
        # from the earlier fixture are invalid at the new starting position.
        original = np.array(self.trial["before"])
        shift = m.normalized(profile, m.LIFT_START) - m.normalized(profile, original)
        shift[5] = 0  # Last prediction entry is a closure logit.
        self.trial["first_prediction"] = (self.trial["first_prediction"] + shift).tolist()
        self.trial["target"] = (m.LIFT_START + (self.trial["target"] - original)).tolist()
        self.trial["before"] = m.LIFT_START.tolist()
        self.report = {"targets_requested": 0, "policy_calls": 1}
        self.ep = LiftEpisode(None, Mock(), profile, None, None, None, None, None, self.report)
        self.ep.grip.target.return_value = 46.0
        self.ep.check_cameras = Mock()
        self.ep.predict = Mock(return_value=np.tile(self.trial["first_prediction"], (5, 1)))
        self.limit = 16

    def execute(self):
        def held():
            self.bus.now += 0.009
            return self.bus.now < self.limit

        try:
            return m.run_once(
                self.bus,
                None,
                m.LIFT_START,
                np.array(self.trial["target"]),
                held,
                [],
                clock=lambda: self.bus.now,
                episode=self.ep,
            )
        finally:
            self.assertTrue(all(v[40] == 0 for v in self.bus.data))

    def test_complete(self):
        self.assertEqual(self.execute(), "episode deadline")
        self.assertTrue(self.report["continuation_started"])
        self.assertTrue(self.report["elbow_tracked"])
        self.assertEqual(self.report["decisions"][0]["goal"], self.trial["before"])
        self.assertEqual(self.report["decisions"][1]["step"], 5)
        self.assertNotEqual(self.report["decisions"][1]["goal"], self.trial["target"])
        self.assertEqual(self.report["policy_calls"], self.ep.predict.call_count + 1)
        self.assertGreater(self.ep.predict.call_count, 10)
        for i in m.IDS:
            self.assertLessEqual(max(abs(np.diff(self.bus.goals[i]))), 2)

    def test_recorded_stall_replans_but_stops_without_motion(self):
        original = self.bus.writeTxRx

        def no_elbow(*args):
            result = original(*args)
            self.bus.data[3][56:58] = int(m.LIFT_START[2]).to_bytes(2, "little")
            return result

        self.bus.writeTxRx = no_elbow
        with self.assertRaisesRegex(RuntimeError, "Tracking stop on ID 3 at 8 ticks"):
            self.execute()
        self.assertTrue(self.report["continuation_started"])
        self.assertFalse(self.report["elbow_tracked"])
        self.assertGreater(self.ep.predict.call_count, 1)
        self.assertEqual(self.bus.goals[3], (m.LIFT_START[2] - np.array([0, 1, 3, 4, 6, 7, 8])).tolist())
        self.assertGreater(self.report["held_ticks"], 0)
        self.assertLess(self.bus.now, 1.1)

    def test_elbow_begins_at_eight_and_recovers(self):
        original = self.bus.writeTxRx
        initial = self.trial["before"][2]

        def delayed(pk, i, reg, n, payload):
            result = original(pk, i, reg, n, payload)
            if i == 3 and reg == 42 and initial - self.bus.goals[3][-1] < 8:
                self.bus.data[3][56:58] = initial.to_bytes(2, "little")
            return result

        self.bus.writeTxRx = delayed
        self.limit = 1.9
        self.assertEqual(self.execute(), "operator released")
        self.assertTrue(self.report["elbow_tracked"])
        self.assertEqual(self.bus.goals[3][-1], self.trial["target"][2])
        self.assertLessEqual(max(abs(np.diff(self.bus.goals[3]))), 2)

    def test_early_close(self):
        proposal = np.tile(self.trial["first_prediction"], (5, 1))
        proposal[3, 5] = 2
        self.ep.predict.return_value = proposal
        with self.assertRaisesRegex(RuntimeError, "Closure before elbow motion"):
            self.execute()
        self.assertTrue(np.all(np.diff(self.bus.goals[6]) >= 0))

    def test_progress_is_per_joint_and_hard_lag_still_applies(self):
        from scripts.lift_episode import LiftControl

        control = LiftControl(self.ep.grip, self.ep.profile, m.LIFT_START, np.array(self.trial["target"]))
        control.goal += [0, 0, -8, 8, 0, 0]
        control.observe(m.LIFT_START, 0)
        for t in (0.1, 0.2, 0.3):
            actual = m.LIFT_START + [0, 0, -1, 4, 0, 0]
            control.observe(actual, t)
        with self.assertRaisesRegex(RuntimeError, "Tracking stop on ID 3"):
            control.observe(actual, 0.36)
        with self.assertRaisesRegex(RuntimeError, "Tracking error on ID 3"):
            control.observe(m.LIFT_START + [0, 0, 3, 0, 0, 0], 0.37)

    def test_progress_continues_at_seven_ticks_under_load(self):
        from scripts.lift_episode import LiftControl

        control = LiftControl(self.ep.grip, self.ep.profile, m.LIFT_START, np.array(self.trial["target"]))
        for step in range(10):
            shift = np.array([0, 0, -2 * step, 2 * step, 0, 0])
            actual = m.LIFT_START + shift
            control.goal = actual + [0, 0, -7, 7, 0, 0]
            control.observe(actual, step * 0.1)
        self.assertTrue(control.started)

    def test_movement_is_coordinated_and_bounded(self):
        from scripts.lift_episode import LiftControl

        control = LiftControl(self.ep.grip, self.ep.profile, m.LIFT_START, np.array(self.trial["target"]))
        actual = m.LIFT_START.copy()
        for step in range(5):
            control.observe(actual, step / 30)
            actual = control.advance(actual, self.ep.predict.return_value[0], step)
        delta = actual - m.LIFT_START
        self.assertEqual(delta[2], -7)
        self.assertLessEqual(abs(delta[1]), 2)
        self.assertLessEqual(abs(delta[2] + delta[3]), 1)

    def test_next_prediction_uses_updated_state(self):
        first = self.ep.predict.return_value
        self.ep.predict.side_effect = [first, RuntimeError("New frames lost")]
        with self.assertRaisesRegex(RuntimeError, "New frames lost"):
            self.execute()
        self.assertEqual(self.bus.goals[3][-1], m.LIFT_START[2] - 7)
        self.assertLess(
            self.ep.predict.call_args_list[1].args[0][2], self.ep.predict.call_args_list[0].args[0][2]
        )

    def test_release_during_episode(self):
        self.limit = 1.95
        self.assertEqual(self.execute(), "operator released")
        self.assertTrue(self.report["continuation_started"])

    def test_camera_stop(self):
        self.ep.check_cameras.side_effect = RuntimeError("Camera stale")
        with self.assertRaisesRegex(RuntimeError, "Camera stale"):
            self.execute()
        self.assertFalse(self.report["continuation_started"])

    def test_bad_output(self):
        self.ep.predict.side_effect = lambda q: np.full((5, 6), np.nan)
        with self.assertRaisesRegex(RuntimeError, "Unexpected target"):
            self.execute()
