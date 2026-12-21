import unittest
from unittest.mock import Mock, patch

import numpy as np
from test_try_home_lift import Bus

from scripts.hold_home_pose import hold
from scripts.lift_home import RESET_REST
from scripts.test_live_lift import (
    PROFILE,
    REST,
    SHOULDER_REST,
    check_elbow_path,
    follow,
    normalized,
    observe_rest,
    supported_step,
    target,
    telemetry,
)


class FirstMove(unittest.TestCase):
    def setUp(self):
        self.bus = Bus()
        for i, v in enumerate(REST, 1):
            self.bus.data[i][56:58] = int(v).to_bytes(2, "little")
        self.action = normalized(PROFILE, REST) + [0.1, -0.4, -3, 2.95, 0.3, 10]
        self.goal = target(REST, self.action)
        self.model = Mock()
        self.model.predict.return_value = self.goal.copy()
        self.log = {"samples": []}

    def step(self, limit=6):
        def held():
            self.bus.now += 0.015
            return self.bus.now < limit

        def clock():
            return self.bus.now

        def after():
            return follow(self.bus, None, self.model, REST, self.goal, held, self.log, clock)

        return hold(self.bus, None, REST, held, [], clock, after_hold=after)

    def test_one_target(self):
        self.assertTrue(self.step())
        self.assertEqual(len(self.log["samples"]), 1)
        for i in range(1, 7):
            self.assertEqual(self.bus.data[i][40], 0)
            self.assertEqual(self.bus.goals[i][0], REST[i - 1])
            self.assertEqual(self.bus.goals[i][-1], self.goal[i - 1])
            self.assertLessEqual(len(self.bus.goals[i]), 2)

    def test_errors(self):
        for column, amount in [(2, 8), (3, -5), (5, -12), (0, 10)]:
            action = self.action.copy()
            action[column] += amount
            with self.assertRaises(RuntimeError):
                target(REST, action)
        with self.assertRaises(RuntimeError):
            target(REST + 12, self.action)
        self.model.fresh.side_effect = RuntimeError("Camera failure")
        with self.assertRaisesRegex(RuntimeError, "Camera failure"):
            self.step()
        self.assertFalse(any(row[40] for row in self.bus.data))

    def test_stall_and_release(self):
        self.bus.stuck = True
        with self.assertRaisesRegex(RuntimeError, "No progress"):
            self.step()
        self.assertFalse(any(row[40] for row in self.bus.data))
        self.assertFalse(self.step(limit=self.bus.now + 0.2))
        self.assertFalse(any(row[40] for row in self.bus.data))

    def test_voltage_guard_has_no_writes(self):
        self.bus.data[6][62] = 102
        with patch("time.sleep"), self.assertRaisesRegex(RuntimeError, "ID 6: 10.2 V"):
            telemetry(self.bus, None)
        self.assertFalse(any(self.bus.goals))


class ElbowOnly(unittest.TestCase):
    def setUp(self):
        self.q = RESET_REST.copy()
        self.action = normalized(PROFILE, self.q) + [-0.14, 0.12, -2.11, 1.53, 0.22, 10]
        self.goal = target(self.q, self.action, elbow_only=True)
        self.bus = Bus()
        for i, t in enumerate(self.q, 1):
            self.bus.data[i][56:58] = int(t).to_bytes(2, "little")
        self.model = Mock(elbow_only=True)
        self.model.predict.return_value = self.goal.copy()
        self.log = {"samples": []}

    def attempt(self):
        def held():
            self.bus.now += 0.015
            return True

        def clock():
            return self.bus.now

        def move():
            return follow(self.bus, None, self.model, self.q, self.goal, held, self.log, clock)

        return hold(self.bus, None, self.q, held, [], clock, after_hold=move)

    def test_isolated_and_bounded(self):
        np.testing.assert_array_equal(self.goal - self.q, [0, 0, -24, 0, 0, 0])
        self.assertTrue(self.attempt())
        self.assertEqual(self.log["elbow"][-1]["ticks"], self.goal[2])
        for i, t in enumerate(self.q, 1):
            self.assertEqual(self.bus.goals[i], [t, t - 24] if i == 3 else [t])
            self.assertEqual(self.bus.data[i][40], 0)

    def test_settling_blocks_trial_before_any_write(self):
        settled = np.array([2220, 1017, 2915, 2789, 2139, 2381])
        with (
            patch("time.sleep"),
            patch("scripts.test_live_lift.positions", side_effect=[self.q] * 16 + [settled]),
            self.assertRaisesRegex(RuntimeError, "settled away"),
        ):
            observe_rest(self.bus, None, self.q)
        with self.assertRaisesRegex(RuntimeError, "Different pose"):
            supported_step(
                self.bus, None, self.model, settled, self.goal, lambda: True, self.log, Mock(), trial=True
            )
        self.assertFalse(any(self.bus.goals))
        self.assertFalse(any(row[40] for row in self.bus.data))

    def test_stalled_without_retry(self):
        self.bus.stuck = True
        self.bus.data[3][69] = 15
        with self.assertRaisesRegex(RuntimeError, "did not track"):
            self.attempt()
        self.assertEqual(self.log["elbow"][-1]["current_raw"], 15)
        self.assertLess(self.log["elbow"][-1]["seconds"], 0.68)
        self.assertEqual(len(self.bus.goals[3]), 2)
        self.assertFalse(any(row[40] for row in self.bus.data))

    def test_mismatch_and_changed_target(self):
        with self.assertRaises(RuntimeError):
            target(REST, self.action, elbow_only=True)
        self.model.predict.return_value[3] += 1
        with self.assertRaisesRegex(RuntimeError, "only an upward"):
            self.attempt()
        self.assertTrue(all(len(goals) == 1 for goals in self.bus.goals[1:]))
        self.assertFalse(any(row[40] for row in self.bus.data))

    def trial(self, fail_cap=False):
        writes = []
        original = self.bus.writeTxRx

        def write(port, motor, reg, size, data):
            self.assertIn(reg, (40, 42, 48))
            if reg == 48:
                limit = int.from_bytes(data, "little")
                if limit != 100:
                    self.assertEqual((motor, limit), (3, 150))
                    self.assertTrue(all(row[40] == 1 for row in self.bus.data[1:]))
                    self.bus.expected_limits[3] = 150
                elif writes and writes[-1] == 150:
                    self.assertFalse(any(row[40] for row in self.bus.data))
                writes.append(limit)
            result = original(port, motor, reg, size, data)
            if fail_cap and reg == 48 and writes[-1] == 150:
                return -1, 0
            return result

        def held():
            self.bus.now += 0.01
            return True

        keys = iter([-1] * 83 + [ord("s"), ord("d")])

        def poll():
            self.bus.now += 0.0625
            return next(keys)

        self.bus.writeTxRx = write
        try:
            with (
                patch("scripts.lift_pause.LiftPause.draw"),
                patch("scripts.lift_pause.LiftPause.poll", side_effect=poll),
            ):
                return supported_step(
                    self.bus,
                    None,
                    self.model,
                    self.q,
                    self.goal,
                    held,
                    self.log,
                    Mock(emergency=False),
                    trial=True,
                    clock=lambda: self.bus.now,
                )
        finally:
            self.assertEqual(writes, [100] * 6 + [150, 100])
            self.assertEqual(self.log["elbow_limit_restored"], 100)
            self.assertFalse(any(row[40] for row in self.bus.data))

    def test_trial_restores_after_verified_off(self):
        self.assertTrue(self.trial())
        self.assertEqual(self.log["pause"]["exit"], "operator confirmed support")

    def test_trial_restores_after_stall(self):
        self.bus.stuck = True
        with self.assertRaisesRegex(RuntimeError, "did not track"):
            self.trial()

    def test_trial_restores_after_bad_ack(self):
        with self.assertRaisesRegex(RuntimeError, "limit readback"):
            self.trial(fail_cap=True)
        self.assertEqual(len(self.bus.goals[3]), 1)

    def test_trial_never_applies_to_multijoint_step(self):
        self.model.elbow_only = False
        with self.assertRaisesRegex(RuntimeError, "only for the isolated"):
            supported_step(
                self.bus, None, self.model, self.q, self.goal, lambda: True, self.log, Mock(), trial=True
            )
        self.assertFalse(any(self.bus.goals))

    def test_supported_reset_is_separate_and_elbow_only(self):
        check_elbow_path(SHOULDER_REST, after_reset=True)
        with self.assertRaises(RuntimeError):
            check_elbow_path(SHOULDER_REST, after_reset=False)
        with self.assertRaises(RuntimeError):
            check_elbow_path(RESET_REST, after_reset=True)
        for change in ([0, -1, 0, 0, 0, 0], [0, 0, 3, 0, 0, 0]):
            with self.assertRaises(RuntimeError):
                check_elbow_path(SHOULDER_REST + change, after_reset=True)
        proposal = normalized(PROFILE, SHOULDER_REST) + [-0.146, 0.156, -2.098, 1.444, 0.228, 10.0]
        with self.assertRaisesRegex(RuntimeError, "Different start"):
            target(SHOULDER_REST, proposal)
        self.q = SHOULDER_REST.copy()
        self.goal = target(self.q, proposal, elbow_only=True)
        np.testing.assert_array_equal(self.goal - self.q, [0, 0, -24, 0, 0, 0])
        self.model.predict.return_value = self.goal.copy()
        for i, t in enumerate(self.q, 1):
            self.bus.data[i][56:58] = int(t).to_bytes(2, "little")
        self.assertTrue(self.trial())
        self.assertEqual(self.bus.goals[3], [2892, 2868])
        for i in [1, 2, 4, 5, 6]:
            self.assertEqual(len(self.bus.goals[i]), 1)

    def test_both_fingers_must_rise(self):
        with (
            patch("scripts.test_live_lift.heights", side_effect=[[i / 4, -i / 4] for i in range(25)]),
            self.assertRaisesRegex(RuntimeError, "finger travel"),
        ):
            check_elbow_path(SHOULDER_REST, after_reset=True)

    def test_recorded_quantization_case_has_no_wrist_command(self):
        delta = np.array([-2, 1, -25, 16, 2, 134])
        for start in [SHOULDER_REST, REST]:
            proposal = normalized(PROFILE, start + delta + 0.25)
            if start is REST:
                with self.assertRaisesRegex(RuntimeError, "Outside reviewed"):
                    target(start, proposal)
            else:
                limited = target(start, proposal, elbow_only=True)
                np.testing.assert_array_equal(limited - start, [0, 0, -24, 0, 0, 0])
                for index, value in [(2, -27), (2, -19), (3, 15), (5, 136)]:
                    changed = delta.copy()
                    changed[index] = value
                    with self.assertRaises(RuntimeError):
                        target(start, normalized(PROFILE, start + changed + 0.25), elbow_only=True)

    def test_bad_prediction_does_not_change_cap(self):
        def held():
            self.bus.now += 0.01
            return True

        self.model.predict.side_effect = RuntimeError("Bad proposal")
        with (
            patch("scripts.test_live_lift.set_elbow_cap") as change,
            self.assertRaisesRegex(RuntimeError, "Bad proposal"),
        ):
            supported_step(
                self.bus,
                None,
                self.model,
                self.q,
                self.goal,
                held,
                self.log,
                Mock(),
                trial=True,
                clock=lambda: self.bus.now,
            )
        change.assert_not_called()
        self.assertEqual(self.log["elbow_limit"], 100)
        self.assertEqual(self.bus.goals[3], [self.q[2]])
        self.assertFalse(any(row[40] for row in self.bus.data))
