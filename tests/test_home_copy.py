import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import cv2 as cv
import numpy as np

from scripts import home_copy_setup as setup
from scripts.home_copy_plan import plan


class CopyTests(unittest.TestCase):
    def setUp(self):
        self.frame = setup.demo()
        self.points = setup.ordered_marks(setup.squares(self.frame))
        self.args = Namespace(lens="1x", height=600, demo=True)

    def test_alignment(self):
        h, err, margin, span, status = setup.register(self.points)
        self.assertEqual(status, "Plane checks OK")
        self.assertAlmostEqual(span, 46.4, places=3)
        self.assertAlmostEqual(margin, 88)
        self.assertLess(err, .01)
        np.testing.assert_allclose(setup.project(h, setup.MARKS), self.points)
        rotated = cv.rotate(self.frame, cv.ROTATE_180)
        np.testing.assert_allclose(setup.ordered_marks(setup.squares(rotated)), [1279,719]-self.points)

    def test_bad_fits(self):
        p = self.points.copy()
        p[4, 0] += 12
        self.assertGreater(setup.register(p)[1], 4)
        self.assertIn("Recenter", setup.register(self.points + [0,80])[-1])
        with self.assertRaises(ValueError):
            setup.register(self.points[[0,2,1,3,4]])

    def test_shift_and_export(self):
        guide = setup.Guide()
        guide.points = [tuple(p) for p in self.points.astype(int)]
        guide.locked = True
        guide.draw(self.frame, self.args)
        self.assertTrue(guide.ready)
        guide.draw(np.roll(self.frame, 12, axis=1), self.args)
        self.assertFalse(guide.ready)
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / setup.save(Path(d), self.frame, self.points, self.args)
            np.testing.assert_array_equal(cv.imread(str(folder / "raw.png")), self.frame)
            self.assertEqual(json.loads((folder / "layout.json").read_text())["copy_xy"], [235,0])

    def test_inventory(self):
        palette = ["r","g","b","y"]
        report = dict(columns=[["r","g"],["r"]], uncertain=False)
        self.assertEqual([p["color"] for p in plan(report, palette)], ["r","r","g"])
        report["columns"][0].append("r")
        with self.assertRaises(ValueError):
            plan(report, palette)
        self.assertEqual(len(plan(report, palette, physical_reference=False)), 4)
        report["uncertain"] = True
        with self.assertRaises(ValueError):
            plan(report, palette)

    def test_bare_table(self):
        from scripts.home_copy_aim import geometry
        guide = setup.Guide()
        frame = np.zeros_like(self.frame)
        cv.fillConvexPoly(frame, np.int32([[250,0],[1020,0],[996,719],[226,719]]), (180,180,180))
        self.args.demo = False
        view = guide.draw(frame, self.args)
        self.assertEqual(view.shape, (820,1280,3))
        h, angle = geometry(guide.aim.pair,600)
        self.assertAlmostEqual(angle,1.9,delta=.3)
        self.assertAlmostEqual(np.linalg.norm(setup.project(h,setup.MARKS)[1] -
                                              setup.project(h,setup.MARKS)[0]),411,delta=4)
        guide.aim.key(32)
        self.assertIsNotNone(guide.aim.fixed)
        blocked = guide.draw(np.zeros_like(frame),self.args)
        self.assertFalse(guide.aim.valid)
        self.assertGreater(np.count_nonzero(blocked[:,:540]),1000)
