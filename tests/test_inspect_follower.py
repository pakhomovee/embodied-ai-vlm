"""Offline tests. No USB hardware or motor SDK required."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import inspect_follower as follower
from scripts import measure_follower as measure


class RegisterBus:
    def __init__(self):
        self.calls = []
        self.values = {3: 777, 9: 0, 11: 4095, 31: 2048 + 1124, 33: 0, 40: 0, 56: 885}

    def readTxRx(self, port, motor, register, size):
        self.calls.append((motor, register, size))
        return self.values[register].to_bytes(size, "little"), 0, 0


class FollowerInspection(unittest.TestCase):
    def test_optional_tracking_registers(self):
        bus = RegisterBus()
        bus.values.update({16: 1000, 21: 32, 22: 4, 23: 0, 24: 10, 26: 1, 27: 2,
                           42: 879, 46: 25, 48: 350, 65: 0})
        joint = follower.read_joint(bus, None, 3, tracking=True)
        self.assertEqual(joint["tracking"]["goal_ticks"], 879)
        self.assertEqual(joint["tracking"]["ccw_deadzone"], 2)
        self.assertEqual(joint["tracking"]["torque_limit"], 350)

    def test_manual_sample_reads_torque_and_position(self):
        bus = RegisterBus()
        self.assertEqual(measure.positions(bus, None), [885] * 6)
        self.assertEqual(bus.calls, [(i, r, n) for i in range(1, 7) for r, n in [(40, 1), (56, 2)]])
        bus.values[40] = 1
        with self.assertRaisesRegex(ValueError, "torque"):
            measure.positions(bus, None)
        bus.values.update({40: 0, 56: 4096})
        with self.assertRaisesRegex(ValueError, "single-turn"):
            measure.positions(bus, None)

    def test_manual_session_rejects_configuration_change(self):
        bus = RegisterBus()
        ref = {name: follower.read_joint(bus, None, i) for i, name in enumerate(follower.JOINTS, 1)}
        bus.values[56] += 100
        measure.verify(bus, None, ref)
        ref["wrist_flex"]["homing_offset"] = 0
        with self.assertRaisesRegex(ValueError, "homing_offset"):
            measure.verify(bus, None, ref)

    def test_reads_six_motors_then_closes(self):
        bus = RegisterBus()
        port = Mock(spec=["setBaudRate", "is_open", "closePort"])
        sdk = SimpleNamespace(PortHandler=lambda name: port, PacketHandler=lambda version: bus)
        with patch.dict("sys.modules", scservo_sdk=sdk):
            report = follower.inspect("test")
        self.assertEqual(list(report), list(follower.JOINTS))
        self.assertEqual(report["shoulder_lift"]["homing_offset"], -1124)
        self.assertEqual(report["shoulder_lift"]["position_ticks"], 885)
        self.assertEqual(len(bus.calls), 42)
        self.assertEqual({num for num, _, _ in bus.calls}, set(range(1, 7)))
        self.assertTrue(follower.diagnose("gripper", report["gripper"]))
        self.assertFalse(follower.diagnose("wrist_roll", report["wrist_roll"]))
        port.closePort.assert_called_once()

    def test_stop_on_wrong_model_or_short_data(self):
        bus = RegisterBus()
        bus.values[3] = 123
        with self.assertRaises(ValueError):
            follower.read_joint(bus, None, 1)
        self.assertEqual(bus.calls, [(1, 3, 2)])
        for data, error in ((b"\x00", 0), (b"\x09\x03", 2)):
            packet = SimpleNamespace(readTxRx=Mock(return_value=(data, 0, error)))
            with self.assertRaises(OSError):
                follower.read_joint(packet, None, 1)

    def test_signed_limits_and_torque_flag(self):
        self.assertEqual(follower.signed(0x8005, 15), -5)
        with self.assertRaises(ValueError):
            follower.signed(4096, 11)
        bus = RegisterBus()
        bus.values.update({9: 1000, 11: 3000, 33: 1, 40: 1})
        flags = follower.diagnose("gripper", follower.read_joint(bus, None, 6))
        self.assertEqual(len(flags), 3)


if __name__ == "__main__":
    unittest.main()
