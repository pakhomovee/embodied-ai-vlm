import unittest
from unittest.mock import patch

from test_try_home_lift import Bus

from scripts.reset_lift_wrist import MAX_GOAL, START, WristReset, validate


class Bench(Bus):
    def __init__(self):
        super().__init__()
        self.writes = []
        for i, value in enumerate(START, 1):
            self.data[i][56:58] = int(value).to_bytes(2, "little")

    def writeTxRx(self, port, i, reg, n, payload):
        self.writes.append((i, reg))
        return super().writeTxRx(port, i, reg, n, payload)


class Wrist(unittest.TestCase):
    def run_reset(self, bus, until=5):
        reset = WristReset(bus, None, lambda: bus.now < until, lambda: bus.now)

        def wait(dt):
            bus.now += dt

        with patch.object(reset.gate.latched, "wait", side_effect=wait), patch("builtins.print"):
            reset.reset_once(START)
        return reset

    def test_only_wrist_and_only_in_range(self):
        for auto in (True, False):
            bus = Bench()
            bus.auto = auto
            reset = self.run_reset(bus)
            self.assertEqual(bus.goals[4][0], 2657)
            self.assertEqual({i for i, _ in bus.writes}, {4})
            self.assertLessEqual(max(bus.goals[4]), MAX_GOAL)
            self.assertGreaterEqual(reset.actual, 2718)
            self.assertEqual(bus.data[4][40], 0)

    def test_release_failure_and_drift(self):
        for case in ("release", "fault", "stall", "drift"):
            bus = Bench()
            bus.fault = case == "fault"
            bus.stuck = case == "stall"
            if case == "drift":
                bus.data[3][56] += 6
            with self.assertRaises(RuntimeError):
                self.run_reset(bus, 0.07 if case == "release" else 5)
            self.assertEqual(bus.data[4][40], 0)
            self.assertEqual({i for i, _ in bus.writes}, {4})

    def test_wrong_start(self):
        with self.assertRaises(RuntimeError), patch("builtins.print"):
            validate(START + [0, 30, 0, 0, 0, 0])
