"""Camera-free checks using the measured shelf geometry, synthetic tape and 3D cubes."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np

from scripts import align_iphone as guide


def projected_scene(strips=None, cubes=()):
    # Fixed independent edge locations from the initial clip.
    frame = np.full((720, 1280, 3), 91, np.uint8)
    cv.fillConvexPoly(frame, np.array([[156, 0], [1055, 0], [1050, 719], [152, 719]]), (201, 219, 225))
    for a, b, l, r in (guide.TAPES if strips is None else strips).values():
        quad = guide.project([[a, l, 0], [a, r, 0], [b, r, 0], [b, l, 0]])
        cv.fillConvexPoly(frame, np.rint(quad).astype(np.int32), (25, 28, 27))
    for name, depth, left, yaw in cubes:
        corners = cv.boxPoints(((0, 0), (29, 29), yaw))
        points = guide.project([[depth - y, left - x, z] for z in (0, 29) for x, y in corners])
        bgr = np.array((25, 29, 192) if name == "red" else (41, 136, 64))
        cv.fillConvexPoly(frame, cv.convexHull(np.rint(points).astype(np.int32)), (bgr * .7).astype(int).tolist())
        cv.fillConvexPoly(frame, np.rint(points[4:]).astype(np.int32), bgr.tolist())
    return cv.GaussianBlur(frame, (3, 3), .6)


def stable(g, frame):
    for t in (0, .35, .58, .86, 1.05):
        output = g.update(frame, t)
    return output


class Alignment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(3)
        cls.g = guide.Guide()

    def setUp(self):
        self.g.invalidate()
        self.g.last = None
        self.g.mode = "Lift"

    def test_registration(self):
        uv = guide.project([[0, 0, 0], [250, 2, 0], [250, 2, 29]])
        np.testing.assert_allclose(uv, [[153.36, 361.19], [523.54, 358.95], [516.8, 358.76]], atol=.02)
        frame = projected_scene()
        self.assertIsNotNone(guide.edge_pair(frame))
        self.assertIsNone(guide.edge_pair(frame[:, ::-1].copy()))
        with self.assertRaises(ValueError):
            guide.edge_pair(frame[:700])

    def test_stability_and_loss(self):
        frame = projected_scene(cubes=[("red", 250, 2, 0)])
        raw = frame.copy()
        self.g.update(frame, 0)
        self.assertFalse(any(self.g.passed.values()))
        self.g.update(frame, .56)
        self.assertFalse(any(self.g.passed.values()))
        self.g.update(frame, 1.05)
        for k in ("A", "B", "C", "D", "red"):
            self.assertTrue(self.g.passed[k], self.g.results[k])
        self.assertFalse(self.g.passed["Base"])
        np.testing.assert_array_equal(frame, raw)
        self.g.update(np.zeros_like(frame), 1.09)
        self.assertFalse(any(self.g.passed.values()))

    def test_no_tape_no_cube(self):
        stable(self.g, projected_scene(strips={}))
        self.assertTrue(self.g.reg.valid)
        self.assertFalse(any(self.g.passed.values()))

    def test_wrong_tape(self):
        strips = dict(guide.TAPES, A=(0, 352, 93, 113), B=(105, 352, -101, -81),
                      C=(148, 168, -81, 50), D=(332, 362, -81, 85))
        stable(self.g, projected_scene(strips))
        self.assertFalse(any(self.g.passed.values()), self.g.results)

    def test_one_missing_end_sample_is_not_reported_as_full_coverage(self):
        mask = np.zeros((guide.SIZE, guide.SIZE), np.uint8)
        cv.rectangle(mask, guide.point(0, 105), guide.point(352, 85), 1, -1)
        self.assertTrue(guide.strip_check(mask, "A").ok)
        mask[guide.point(2, 95)[1]] = 0
        result = guide.strip_check(mask, "A")
        self.assertFalse(result.ok)
        self.assertEqual(result.note, "Check strip end")

    def test_partial_cover_and_cable(self):
        frame = projected_scene()
        # A dark crossing joins A to the background. A light gripper hides C.
        for quad, shade in (([[77, 54], [77, 119], [109, 119], [109, 54]], 19),
                            ([[141, -35], [141, 8], [178, 8], [178, -35]], 224)):
            pts = guide.project([[x, y, 0] for x, y in quad])
            cv.fillConvexPoly(frame, np.rint(pts).astype(np.int32), (shade,) * 3)
        self.g.mode = "Tape"
        image = stable(self.g, frame)
        for k, target in (("A", (93, 95)), ("C", (158, -12))):
            self.assertFalse(self.g.passed[k])
            self.assertTrue(self.g.results[k].issues)
            self.assertNotIn("Move", self.g.results[k].note)
            x, y = guide.point(*target)
            self.assertTupleEqual(tuple(image[y, x]), guide.PINK)
        self.assertTrue(self.g.passed["B"] and self.g.passed["D"])
        self.g.update(projected_scene(), 1.15)
        self.assertFalse(self.g.passed["C"])
        self.g.update(projected_scene(), 1.61)
        self.assertTrue(all(self.g.passed[k] for k in guide.TAPES))
        self.assertFalse(self.g.passed["Base"])
        self.assertFalse(any(self.g.results[k].issues for k in guide.TAPES))

    def test_wrong_position_and_rotation(self):
        self.g.mode = "Stack"
        stable(self.g, projected_scene(cubes=[("red", 250, 45, 28), ("green", 270, -45, 0)]))
        self.assertFalse(self.g.passed["red"])
        self.assertFalse(self.g.passed["green"])
        self.assertIn("CCW", self.g.results["red"].detail)
        self.assertIn("nearer", self.g.results["green"].note)

    def test_two_cubes_and_marked_base(self):
        self.g.mode = "Stack"
        frame = projected_scene(cubes=[("red", 250, 45, 90), ("green", 250, -45, 0)])
        stable(self.g, frame)
        for x in (42.5, -42.5):
            self.g.on_click(cv.EVENT_LBUTTONDOWN, *guide.point(0, x), 0, None)
        self.g.update(frame, 1.1)
        self.g.update(frame, 1.55)
        self.assertTrue(all(self.g.passed.values()), self.g.results)
        self.g.update(frame, 2.4)
        self.assertFalse(self.g.clicks)
        self.assertFalse(self.g.reg.valid)

    def test_reject_incorrect_base(self):
        for corners in [[(0, 30), (0, -55)], [(0, 42), (10, -42)], [(0, 25), (0, -25)]]:
            self.assertFalse(guide.base_check([guide.point(*p) for p in corners]).ok)

    def test_device_names_no_screen_or_audio(self):
        listing = """[a] AVFoundation video devices:
[a] [0] MacBook Camera
[a] [1] iPhone Camera
[a] [2] iPhone Desk View Camera
[a] [3] Capture screen 0
[a] AVFoundation audio devices:
[a] [0] Microphone"""
        with patch.object(guide, "ffmpeg", return_value="ffmpeg"), patch.object(
                guide.subprocess, "run", return_value=SimpleNamespace(stderr=listing)):
            self.assertEqual(guide.cameras(), ["MacBook Camera", "iPhone Camera", "iPhone Desk View Camera"])
            for name in ("iPhone Desk View Camera", "MacBook Camera", "0"):
                with self.assertRaises(RuntimeError):
                    guide.IPhone(name)


if __name__ == "__main__":
    unittest.main()
