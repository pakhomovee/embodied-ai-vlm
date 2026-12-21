"""Replay the print and tape without opening a device."""

import shutil
import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np
from test_stationary import fixtures

from console.mt06_b import stationary as s
from console.mt06_b.sheet_guide import AMBER, GREEN, SheetGuide


class GuideTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("pdftoppm"), "Requires Poppler")
    def test_placement_feedback(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty, board, _ = [
                cv.imread(str(path)) for path in fixtures(Path(tmp), "home")
            ]
        camera = s.Front("home", "lift")
        guide = SheetGuide(camera, empty, 96)
        original = board.copy()
        aligned = guide.evaluate(board)
        self.assertTrue(aligned.ready, aligned.message)
        self.assertTrue(np.any(np.all(guide.draw(board, aligned) == GREEN, axis=2)))
        np.testing.assert_array_equal(original, board)
        self.assertTrue(guide.matches(original, board))
        self.assertFalse(guide.matches(original, empty))
        self.assertFalse(guide.evaluate(empty).ready)

        # Translate the pattern along its long axis using the plane homography.
        pose = camera.prior.copy()
        pose[:3] += [3, -5, 2]
        xyz = np.c_[s.c.square_corners("right"), np.zeros(4)]
        transform = cv.getPerspectiveTransform(
            camera.project(xyz, pose).astype("float32"),
            camera.project(xyz + [32, 0, 0], pose).astype("float32"),
        )
        shifted = cv.warpPerspective(board, transform, camera.size)
        self.assertFalse(guide.matches(original, shifted))
        result = guide.evaluate(shifted)
        self.assertFalse(result.ready)
        self.assertIsNotNone(result.arrow, result.message)
        start, end = result.arrow
        self.assertTrue(np.all(end < start))
        self.assertTrue(np.any(np.all(guide.draw(shifted, result) == AMBER, axis=2)))
