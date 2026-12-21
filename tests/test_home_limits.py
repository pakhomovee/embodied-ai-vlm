"""Simulated register tests. No access to serial ports."""

import unittest
from unittest.mock import Mock

from scripts import calibrate_home_limits as home


class LimitCheck(unittest.TestCase):
    def setUp(self):
        self.target = home.profile()
        self.locks = dict.fromkeys(home.JOINTS, 1)
        self.registers = {}
        for name, row in self.target.items():
            self.registers[name] = {
                "Lock": 1,
                "Torque_Enable": 0,
                "Operating_Mode": 0,
                "Model_Number": 777,
                "Homing_Offset": row["homing_offset"],
                "Present_Position": row["range_min"] + 5,
                "Min_Position_Limit": 0,
                "Max_Position_Limit": 4095,
            }
        self.bus = Mock()
        self.bus.read.side_effect = lambda key, name, normalize: self.registers[name][key]
        self.bus.write.side_effect = lambda key, name, value, normalize: self.registers[name].update(
            {key: value}
        )

    def test_recorded_limits(self):
        self.assertEqual(self.target["shoulder_lift"]["range_min"], 875)
        self.assertEqual(self.target["elbow_flex"]["range_max"], 2969)
        self.assertEqual(self.target["wrist_roll"]["range_min"], 0)
        self.assertEqual(self.target["wrist_roll"]["range_max"], 4095)
        self.assertEqual(self.target["gripper"]["range_min"], 2057)
        self.assertEqual(self.target["gripper"]["range_max"], 3400)
        self.assertEqual(home.read_json(home.DATA / "reviewed-limits.json"), self.target)

    def test_no_motion_registers(self):
        home.check_still(self.bus, self.target)
        home.install(self.bus, self.target, self.locks)
        self.assertEqual(len(self.bus.write.call_args_list), 20)
        for call in self.bus.write.call_args_list:
            key, name, val = call.args
            self.assertNotEqual(name, "wrist_roll")
            self.assertIn(key, ["Lock", "Min_Position_Limit", "Max_Position_Limit"])
            self.assertFalse(call.kwargs["normalize"])
            if key != "Lock":
                self.assertEqual(val, self.target[name][home.LIMITS[key]])
        self.assertTrue(all(reg["Lock"] == 1 for reg in self.registers.values()))

    def test_torque_or_offset_change_blocks(self):
        self.registers["elbow_flex"]["Torque_Enable"] = 1
        with self.assertRaises(ValueError):
            home.check_still(self.bus, self.target)
        self.registers["elbow_flex"].update(Torque_Enable=0, Homing_Offset=0)
        with self.assertRaises(ValueError):
            home.check_still(self.bus, self.target)
        self.bus.write.assert_not_called()

    def test_failed_write_restores_lock(self):
        reg = self.registers["shoulder_pan"]

        def skip_limits(key, name, value, normalize):
            if key == "Lock":
                reg[key] = value

        self.bus.write.side_effect = skip_limits
        with self.assertRaisesRegex(ValueError, "Readback failed"):
            home.install(self.bus, self.target, self.locks)
        self.assertEqual(reg["Lock"], 1)
        self.assertEqual(len(self.bus.write.call_args_list), 3)
