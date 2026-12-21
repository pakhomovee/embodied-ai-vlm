"""Simulate servo acknowledgements, motion and failure cases. Never open a serial port."""

import unittest
from unittest.mock import patch

from scripts import home_motor_check as g


class SimBus:
    def __init__(self, move=g.Move.GRIPPER):
        self.move = move
        self.log = []
        self.data = [bytearray(80) for _ in range(7)]
        for motor, q in enumerate(self.move.baseline, 1):
            self.data[motor][55] = 1
            self.data[motor][56:58] = q.to_bytes(2, "little")
            self.data[motor][62:64] = bytes([120, 31])
        self.moves = []
        self.auto = True
        self.jam = False
        self.drop = False
        self.now = 0
        self.stopped = False

    def held(self, _):
        self.now += 0.013
        return not self.stopped

    def readTxRx(self, port, motor, reg, n):
        return list(self.data[motor][reg : reg + n]), 0, 0

    def writeTxRx(self, port, motor, reg, n, payload):
        assert motor == self.move.motor and reg in (40, 42, 48)
        self.moves.append((reg, payload))
        m = self.data[motor]
        m[reg : reg + n] = bytes(payload)
        if reg == 42:
            if self.auto:
                m[40] = 1
            if not self.jam:
                m[56:58] = m[42:44]
            if self.drop:
                return -1, 0
        return 0, 0

    def run(self, held=None):
        return g.pulse(
            self,
            None,
            self.move,
            list(self.move.baseline),
            held or self.held,
            self.log,
            clock=lambda: self.now,
        )


class Pulse(unittest.TestCase):
    def test_operator_control(self):
        with patch.multiple(
            g.cv,
            namedWindow=lambda *a: None,
            setMouseCallback=lambda *a: None,
            imshow=lambda *a: None,
            waitKey=lambda *a: -1,
            getWindowProperty=lambda *a: 1,
        ):
            for move in g.Move:
                for event in (g.cv.EVENT_MOUSEMOVE, g.cv.EVENT_LBUTTONUP):
                    panel = g.Panel(move)
                    self.assertTrue(panel.show("ready"))
                    self.assertFalse(panel.pressed)
                    panel.mouse(g.cv.EVENT_LBUTTONDOWN, 10, 10, 0, None)
                    self.assertFalse(panel.pressed)
                    panel.mouse(g.cv.EVENT_LBUTTONDOWN, 200, 215, 0, None)
                    self.assertTrue(panel.held(2))
                    x = 25 if event == g.cv.EVENT_MOUSEMOVE else 200
                    panel.mouse(event, x, 215, 0, None)
                    self.assertFalse(panel.held(2))
                    panel.mouse(g.cv.EVENT_LBUTTONDOWN, 200, 215, 0, None)
                    self.assertFalse(panel.held(2))
                with patch.object(g.cv, "waitKey", return_value=27):
                    self.assertFalse(g.Panel(move).wait())

    def test_auto_and_explicit_enable(self):
        for auto in (True, False):
            bus = SimBus()
            bus.auto = auto
            self.assertEqual(bus.run(), "reached")
            targets = [int.from_bytes(bytes(p[:2]), "little") for a, p in bus.moves if a == 42]
            self.assertEqual(targets, list(range(2323, 2368, 2)))
            self.assertEqual(bus.data[6][40], 0)
            self.assertEqual(bus.moves[-1], (40, [0]))
            self.assertEqual(bus.moves[0], (48, [100, 0]))

    def test_release(self):
        bus = SimBus()
        self.assertEqual(bus.run(lambda n: False), "cancelled")
        self.assertEqual(bus.moves, [])
        self.assertEqual(bus.run(lambda n: bus.held(n) and n < 10), "released by operator")
        self.assertEqual(bus.data[6][40], 0)
        self.assertEqual(int.from_bytes(bus.data[6][56:58], "little"), 2333)

    def test_write_lost_after_effect(self):
        bus = SimBus()
        bus.drop = True
        with self.assertRaises(OSError):
            bus.run()
        self.assertEqual(bus.data[6][40], 0)

    def test_blocked_or_shift(self):
        for case in ["jam", "shift", "timeout"]:
            bus = SimBus()
            bus.jam = case == "jam"

            def held(n, case=case, bus=bus):
                if case == "shift" and n >= 4:
                    bus.data[1][56] += 12
                if case == "timeout" and n >= 4:
                    bus.now += 1
                return bus.held(n)

            with self.assertRaises(RuntimeError):
                bus.run(held)
            self.assertEqual(bus.data[6][40], 0)
            self.assertLessEqual(len([v for a, v in bus.moves if a == 42]), 6)

    def test_reject_unsafe_commands(self):
        bus = SimBus()
        for reg, payload in [(31, b"\0\0"), (42, bytes(6)), (40, b"\x80"), (48, bytes(2))]:
            with self.assertRaises((ValueError, RuntimeError)):
                g.write_test(bus, None, bus.move, reg, payload)
        self.assertEqual(bus.moves, [])

    def test_wrist_only(self):
        for auto in (True, False):
            bus = SimBus(g.Move.WRIST)
            bus.auto = auto
            self.assertEqual(bus.run(), "reached")
            self.assertEqual(bus.move.motor, 4)
            self.assertEqual(
                [int.from_bytes(bytes(p[:2]), "little") for a, p in bus.moves if a == 42],
                list(range(2790, 2759, -2)),
            )
            self.assertEqual(bus.log[-1][2:], [2104, 1190, 2841, 2760, 2113, 2363])
            self.assertEqual(bus.moves[-1], (40, [0]))
            self.assertTrue(all(m[40] == 0 for m in bus.data))

    def test_wrist_release(self):
        bus = SimBus(g.Move.WRIST)
        self.assertEqual(bus.run(lambda n: bus.held(n) and n < 10), "released by operator")
        self.assertEqual(int.from_bytes(bus.data[4][56:58], "little"), 2780)
        self.assertEqual(bus.data[4][40], 0)

    def test_wrist_abort(self):
        for change in ("gripper", "wrong direction", "stuck", "drop", "timeout", "other enabled"):
            bus = SimBus(g.Move.WRIST)
            bus.drop = change == "drop"
            bus.jam = change == "stuck"

            def held(n, change=change, bus=bus):
                if n >= 4:
                    if change == "gripper":
                        bus.data[6][56] += 12
                    if change == "other enabled":
                        bus.data[6][40] = 1
                    if change == "wrong direction":
                        bus.data[4][56:58] = (2796).to_bytes(2, "little")
                    if change == "timeout":
                        bus.now += 1
                return bus.held(n)

            with self.subTest(change=change), self.assertRaises((OSError, RuntimeError)):
                bus.run(held)
            self.assertEqual(bus.data[4][40], 0)

    def test_mismatched_pose_or_command(self):
        bus = SimBus(g.Move.WRIST)
        with self.assertRaises(RuntimeError):
            g.pulse(bus, None, bus.move, list(g.Move.GRIPPER.baseline), bus.held, [])
        for goal in [2323, 2747, 2803]:
            with self.assertRaises(RuntimeError):
                g.write_test(bus, None, bus.move, 42, goal.to_bytes(2, "little") + bytes([0, 0, 50, 0]))
        self.assertEqual(bus.moves, [])
