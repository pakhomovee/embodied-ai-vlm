"""Geometry and aggregation for the offline Sort perturbation audit."""
import unittest

import numpy as np

from scripts.ta_robustness import footprint_gap, offsets, resolve_overlap, shifted
from scripts.report_ta_robustness import summarize, verdict


class PerturbationTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(red_x_m=0., red_y_m=0., red_yaw_rad=0.,
                        green_x_m=.03, green_y_m=0., green_yaw_rad=0.)

    def test_paired_grid_and_units(self):
        grid = list(offsets())
        self.assertEqual(len(set(grid)), 13)
        self.assertEqual(grid.count((0, 0)), 1)
        for size in (.5, 1, 2):
            for x, y in ((size, 0), (0, size), (-size, 0), (0, -size)):
                self.assertIn((x, y), grid)
                moved = shifted(self.row, x, y)
                self.assertAlmostEqual(moved["green_x_m"], .03 + x / 1000)
                self.assertAlmostEqual(moved["green_y_m"], y / 1000)
                self.assertEqual(moved["red_x_m"], 0.)
        self.assertEqual(self.row["green_x_m"], .03)

    def test_overlap_only(self):
        self.assertAlmostEqual(footprint_gap(self.row)[0], 0)
        safe = shifted(self.row, .5, 0)
        self.assertEqual(resolve_overlap(safe), safe)
        rotated = dict(self.row, green_yaw_rad=np.pi / 4)
        self.assertLess(footprint_gap(rotated)[0], 0)
        corrected = resolve_overlap(rotated)
        self.assertAlmostEqual(footprint_gap(corrected)[0], .001)
        self.assertEqual(corrected["green_yaw_rad"], rotated["green_yaw_rad"])
        self.assertEqual(corrected["red_x_m"], 0.)

    def test_diagnostics_do_not_replace_score(self):
        row = dict(success=0, green_placed=0, held_frames=1, peak_mm=3, green_inside=0)
        self.assertEqual(verdict(row), "low")
        self.assertEqual(verdict(dict(row, success=1)), "pass")
        self.assertEqual(verdict(dict(row, green_placed=1)), "other")
        grid = {(0, "test", x, y): dict(row, success=int(x >= 0)) for x, y in offsets()}
        stats = summarize([0], grid, "test", .5)
        self.assertEqual(stats["trials"], 4)
        self.assertEqual(stats["lost_nominal"], 1)
        self.assertEqual(stats["all_directions"], 0)
