"""Offline regression checks for the shared SO-101 configuration."""

import json
import re
import runpy
import shutil
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from console.mt06_b import arm_limits as settings
from console.mt06_b import home_scan as scan


class TestArmLimits(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.folder / settings.PATH.name
        self.original = settings.PATH.read_text()

    def edit(self, **changes):
        text = self.original
        for key, value in changes.items():
            text, count = re.subn(
                rf"^{key} *=.*$", f"{key} = {value}", text, count=1, flags=re.M
            )
            self.assertEqual(count, 1)
        self.path.write_text(text)

    def test_bad_settings(self):
        for key, value in [
            ("version", "2"),
            ("velocity_raw", "true"),
            ("torque_raw", "1001"),
            ("rate_hz", "30.5"),
            ("lag_native", "nan"),
            ("lag_native", "-1"),
            ("voltage_dv", "[120,110]"),
            ("center", "[0,1]"),
            ("diagnostic_s", "6"),
            ("spread_ratio", "1.1"),
            ("min_matches", "55"),
            ("timeout_s", "0.001"),
            ("tolerance", "[1,2,3,4,5,0]"),
        ]:
            with self.subTest(key=key, value=value):
                self.edit(**{key: value})
                with self.assertRaisesRegex(ValueError, "Invalid arm limits"):
                    settings.load(self.path)
        for text in (
            self.original.replace("velocity_raw =", "vel_raw =", 1),
            self.original + "\nunknown = 3",
            self.original + "\n[drive]",
        ):
            self.path.write_text(text)
            with self.assertRaises(ValueError):
                settings.load(self.path)

    def test_snapshot_matches_loaded_file(self):
        settings.snapshot(self.folder)
        self.assertEqual(
            json.loads((self.folder / "arm_limits.json").read_text()),
            tomllib.loads(self.original),
        )

    def test_portable_calibration_loads_adjacent_settings(self):
        for name in ("arm_limits.py", "calibrate.py"):
            shutil.copy(settings.PATH.with_name(name), self.folder / name)
        self.edit(square_mm="6.25")
        namespace = runpy.run_path(str(self.folder / "calibrate.py"))
        self.assertEqual(namespace["FRONT"].square_mm, 6.25)

    def test_health_boundaries(self):
        drive = settings.LIMITS.drive
        lo, hi = drive.voltage_dv
        cold, hot = drive.temperature_c
        for v in (lo, hi):
            self.assertTrue(drive.healthy(v, (cold + hot) / 2))
            self.assertFalse(drive.healthy(v, cold))
            self.assertFalse(drive.healthy(v, hot))
        self.assertFalse(drive.healthy(lo - 1, (cold + hot) / 2))

    def test_step_and_stall_with_tighter_settings(self):
        q = scan.START.copy()
        cfg = scan.arm.settings()
        targets, _ = scan.plan(q, cfg)
        for step, expected in [(0.17, 0.105), (0.08, 0.08)]:
            self.edit(
                speed_deg_s="3.5",
                max_step_deg=step,
                lag_native="0.42",
                advance_native="0.42",
                abort_native="0.85",
                settle_native="0.32",
                stall_s="0.35",
            )
            with (
                patch.object(scan, "SCAN", settings.load(self.path).scan),
                patch.object(scan.ta, "log_run"),
            ):
                sweep = scan.Sweep(q, targets, cfg, 0.0)
                sweep.advance(q, 0.03, None, 0.03)
                self.assertAlmostEqual(max(abs(sweep.goal - q)), expected)
                with self.assertRaisesRegex(RuntimeError, "stalled.*elbow_flex"):
                    for i in range(2, 34):
                        sweep.advance(q, 0.03 * i, None, 0.03 * i)
