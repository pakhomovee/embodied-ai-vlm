"""Offline recovery checks using saved numeric observations, without raw identifiers."""

import json
import unittest
from pathlib import Path

import numpy as np

from scripts.ta_session_audit import fit_lens, rigid_error, rigid_mount


class SessionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = (
            Path(__file__).resolve().parents[1]
            / "experiments/records/camera-diagnostic"
        )
        cls.audit = json.loads((base / "session.json").read_text())
        cls.prior = json.loads((base / "checker.json").read_text())["right"]

    def test_positions(self):
        frames = {r["capture"]: r for r in self.audit["front"] if "corners" in r}
        self.assertEqual(len(frames), 13)
        self.assertTrue(
            all(r["inliers"] >= 45 and r["tape_corr"] > 0.99 for r in frames.values())
        )

        def distance(first, last):
            return np.linalg.norm(
                np.subtract(frames[first]["center_mm"], frames[last]["center_mm"])
            )

        self.assertGreater(distance("16:36:45", "16:39:58"), 11)
        self.assertLess(distance("16:40:23", "16:44:18"), 0.5)
        self.assertGreater(distance("16:39:58", "16:44:18"), 2)

    def test_lens_and_mount(self):
        rows = self.audit["wrist"]["by_capture"]
        samples = []
        for r in rows.values():
            pts = np.array(r["world_mm_image_px"])
            samples.append(
                (
                    np.array(r["measured_degrees_pct"]),
                    pts[:, :3],
                    pts[:, 3:].astype("float32"),
                )
            )
        lens = fit_lens(samples)
        self.assertLess(lens["rms_px"], 1.5)
        self.assertAlmostEqual(lens["focal_px"], 1200.5, delta=1)
        mount = rigid_mount(samples, lens, self.prior)
        for sample, r in zip(samples, rows.values(), strict=True):
            self.assertAlmostEqual(
                rigid_error(sample, mount, lens, self.prior),
                r["rigid_in_sample_px"],
                delta=0.1,
            )

    def test_timing(self):
        rows = self.audit["timing"]
        self.assertEqual(sum(r["count"] for r in rows.values()), 12044)
        self.assertEqual(
            rows["sort_left_arm"]["front_ms"], rows["sort_right_arm"]["front_ms"]
        )
        self.assertGreater(rows["sort_right_arm"]["skew_ms"][1], 70)
