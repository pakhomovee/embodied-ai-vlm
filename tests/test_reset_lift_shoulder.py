"""Use the v2 controller and in-memory servo registers. No USB access."""

import unittest
from unittest.mock import patch

from test_home_motor import SimBus

from scripts import reset_lift_shoulder as m


class ResetTest(unittest.TestCase):
    def setUp(self):
        m.validate()
        self.q = list(m.MOVE.baseline)
        self.bus = SimBus(m.MOVE)
        self.report = {"samples": []}
        self.reset = m.ShoulderReset(self.bus, None, self.bus.held, self.report, clock=lambda: self.bus.now)

    def goals(self):
        return [int.from_bytes(bytes(data[:2]), "little") for addr, data in self.bus.moves if addr == 42]

    def test_shortens_v2_step_and_stops_at_first_match(self):
        self.reset.once(self.q)
        self.assertEqual(self.goals(), [1013, 1015])
        self.assertEqual(self.bus.moves[0], (48, [100, 0]))
        self.assertEqual(self.bus.moves[-1], (40, [0]))
        self.assertTrue(all(not row[40] for row in self.bus.data))
        with self.assertRaises(RuntimeError):
            self.reset.once(self.q)
        self.assertEqual(len(self.goals()), 2)

    def test_no_write_when_already_in_reset(self):
        self.q[1] = 1015
        self.reset.once(self.q)
        self.assertFalse(self.bus.moves)

    def test_different_start_refused(self):
        for i, value in [(0, 2210), (1, 1008), (2, 2970), (3, 2829), (5, 2450)]:
            q = self.q.copy()
            q[i] = value
            with self.subTest(i=i), self.assertRaises(RuntimeError):
                self.reset.once(q)
        self.assertFalse(self.bus.moves)

    def test_post_release_pose_does_not_arm(self):
        with self.assertRaisesRegex(RuntimeError, "near limit"):
            self.reset.once([2216, 1014, 2966, 2803, 2137, 2380])
        self.assertFalse(self.bus.moves)

    def test_precommand_drift_and_excess_descent(self):
        self.bus.data[1][56] += 1
        with self.assertRaisesRegex(RuntimeError, "Start changed"):
            self.reset.once(self.q)
        with (
            patch.object(m, "geometry", side_effect=[{"a": {"end_mm": 4}}, {"a": {"min_mm": 1}}]),
            self.assertRaisesRegex(RuntimeError, "descent"),
        ):
            self.reset.once(self.q)
        self.assertFalse(self.bus.moves)

    def test_release_before_start(self):
        self.reset.held = lambda n: False
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            self.reset.once(self.q)
        self.assertFalse(self.bus.moves)

    def test_no_repeat_when_shoulder_stalls(self):
        self.bus.jam = True
        with self.assertRaisesRegex(RuntimeError, "deadline"):
            self.reset.once(self.q)
        self.assertEqual(self.goals(), [1013, 1015, 1017, 1019, 1021])
        self.assertEqual(self.bus.data[2][40], 0)

    def test_release_or_passive_motion(self):
        self.bus.jam = True

        def held(n):
            if n:
                self.bus.data[3][56] += 3
            return self.bus.held(n)

        self.reset.held = held
        with self.assertRaisesRegex(RuntimeError, "Passive joint moved"):
            self.reset.once(self.q)
        self.assertEqual(self.goals(), [1013, 1015])
        self.assertEqual(self.bus.data[2][40], 0)

    def test_release_midstroke(self):
        self.bus.jam = True
        self.reset.held = lambda n: self.bus.held(n) and not n
        with self.assertRaisesRegex(RuntimeError, "released"):
            self.reset.once(self.q)
        self.assertEqual(self.goals(), [1013, 1015])
        self.assertEqual(self.bus.data[2][40], 0)

    def test_lost_acknowledgement(self):
        self.bus.drop = True
        with self.assertRaises(OSError):
            self.reset.once(self.q)
        self.assertEqual(self.bus.data[2][40], 0)

    def test_rollback_on_release_is_not_success(self):
        self.reset.once(self.q)
        with patch.object(m.time, "sleep"):
            m.observe(self.bus, None, self.report, 3)
            self.assertTrue(self.report["settled_reset"])
            self.bus.data[2][56:58] = self.q[1].to_bytes(2, "little")
            m.observe(self.bus, None, self.report, 3)
            self.assertFalse(self.report["settled_reset"])
        self.assertEqual(self.goals(), [1013, 1015])
