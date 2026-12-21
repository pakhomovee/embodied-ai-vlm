import unittest

import numpy as np
from test_try_home_lift import Bus

from scripts.hold_home_pose import check_start, hold
from scripts.try_home_lift import LIFT_START


class SupportedHold(unittest.TestCase):
    def run_bus(self, bus, until=3):
        for i in range(1, 7):
            bus.data[i][56:58] = int(LIFT_START[i - 1]).to_bytes(2, "little")

        def held():
            bus.now += 0.012
            return bus.now < until

        log = []
        return hold(bus, None, LIFT_START, held, log, clock=lambda: bus.now)

    def test_exact_hold_both_firmware_behaviors(self):
        for auto in (False, True):
            bus = Bus()
            bus.auto = auto
            self.assertTrue(self.run_bus(bus))
            for i in range(1, 7):
                self.assertEqual(bus.goals[i], [LIFT_START[i - 1]])
                self.assertEqual(bus.data[i][40], 0)

    def test_release_and_failed_ack(self):
        for stop in (0, 0.12, 0.5):
            bus = Bus()
            self.assertFalse(self.run_bus(bus, stop))
            self.assertFalse(any(row[40] for row in bus.data))
        bus = Bus()
        bus.fault = True
        with self.assertRaises(RuntimeError):
            self.run_bus(bus)
        self.assertFalse(any(row[40] for row in bus.data))

    def test_folded_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "near limit"):
            check_start(np.array([2058, 886, 2966, 2772, 2092, 2361]))
