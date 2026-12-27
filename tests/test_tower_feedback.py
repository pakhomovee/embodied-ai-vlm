"""Offline geometry, camera and safety regressions for the home Tower policy."""
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from scripts.home_copy_stress import ContactStress
from so101.policy.scripted.home_follower import station_policy
from so101.policy.scripted.home_robust import StopMotion
from so101.policy.scripted.home_support import supports
from so101.policy.scripted.home_vision import CUBE, Seen, corners
from so101.simulator.home_copy import START


def block(x, y=0, angle=0):
    return Seen("blue", np.array([x, y]) / 1000, angle, .95)


class SupportTests(unittest.TestCase):
    def test_stack_and_rotation(self):
        stack = [block(235), block(235, angle=np.pi/4)]
        checks = supports(stack, block(235).xy, 0)
        self.assertTrue(all(c.safe for c in checks))
        self.assertAlmostEqual(checks[1].overlap, 2 * (np.sqrt(2) - 1), places=4)

    def test_accumulated_lean(self):
        # Each pair alone is acceptable. The total load falls outside
        # the margin of the bottom contact as another block is added.
        self.assertTrue(all(c.safe for c in supports([block(235)], block(243).xy, 0)))
        checks = supports([block(235), block(243)], block(251).xy, 0)
        self.assertTrue(checks[-1].safe)
        self.assertFalse(checks[1].safe)
        self.assertAlmostEqual(checks[1].margin, .00185, places=6)

    def test_diagonal_overlap(self):
        check = supports([block(235)], block(244, 9).xy, 0)[-1]
        self.assertGreater(check.margin, .004)
        self.assertFalse(check.safe)

    def test_replay_and_stop_before_pickup(self):
        p = station_policy()
        p.stack = [block(238.1, 1.3), block(239.5, 1.5), block(241., 2.8), block(234.1, 5.)]
        with self.assertRaisesRegex(StopMotion, "insufficient support"):
            next(p.carry_out({"goal": np.array([.2237, .0069, .1305]), "goal_yaw": 0.}))

    def test_release_includes_uncorrected_offset(self):
        p = station_policy()
        p.stack = [block(235)]
        p.destination = np.array([.243, 0, .0435])
        p.yaw = 0.
        p.residual_offset[0] = .003
        with (patch.object(p, "holding", return_value=True),
              patch.object(p, "held_at", return_value=p.destination),
              self.assertRaisesRegex(StopMotion, "insufficient support")):
            next(p.release())


class CameraTests(unittest.TestCase):
    def test_two_real_blue_outlines(self):
        # Separate real phone frames after console resize and segmentation.
        # Only the outline and calibration marks are needed, no room imagery.
        frames = [
            ([[437.5,179.5],[728,182],[722,544],[436,535],[579.5,178.5]],
             [[488,417],[487,418],[476,418],[475,419],[468,419],[467,420],[466,420],
              [465,421],[465,437],[466,438],[466,443],[468,443],[469,444],[473,444],
              [474,443],[490,443],[491,442],[492,442],[496,438],[496,418],[495,417]]),
            ([[437.5,179.5],[728,181.5],[722,544],[436,535.5],[579.5,178.5]],
             [[483,417],[482,418],[471,418],[470,419],[467,419],[465,421],[465,434],
              [466,435],[466,442],[467,443],[490,443],[492,441],[493,441],[495,439],
              [496,439],[496,438],[497,437],[497,427],[496,426],[496,419],[494,417],
              [493,418],[490,418],[489,417]])]
        p = station_policy()
        for i, (marks, outline) in enumerate(frames):
            p.phone.pose = p.phone._fit_marks(np.array(marks))
            p.phone._scale_window()
            mask = cv.fillPoly(np.zeros((720, 1280), np.uint8), [np.array(outline, np.int32)], 1)
            faded = cv.erode(mask, cv.getStructuringElement(cv.MORPH_CROSS, (3, 3)))
            with patch.object(p.phone, "mask", side_effect=lambda _, c: faded if c == "blue" else faded*0):
                found = p.phone.loose(np.zeros((720, 1280, 3), np.uint8))
            self.assertEqual(len(found), i)
        np.testing.assert_allclose(found[0].xy, [.145, -.076], atol=.002)
        self.assertTrue(any("rejected blue" in msg for msg in p.log))
        self.assertTrue(any("confirmed blue" in msg for msg in p.log))

    def test_wrist_projection_and_occlusion(self):
        p = station_policy()
        q = np.array(START[:5], float)
        q[3] += 28
        jaw = p.kin._matrix(q)[:2, 0]
        yaw = np.arctan2(jaw[1], jaw[0])
        p.obs = dict(state=q)
        expected = p.held_at()
        actual = expected + [.002, -.002, 0.]
        xyz = corners(actual[:2], yaw, 0) + [0, 0, actual[2] - CUBE / 2]
        hull = cv.convexHull(np.round(p.wrist.project(xyz, q)).astype(np.int32))
        img = np.zeros((480, 640, 3), np.uint8)
        self.assertIsNone(p.wrist.held_center(img, q, "blue", expected))
        cv.fillConvexPoly(img, hull, (0, 0, 255))
        measured = p.wrist.held_center(img, q, "blue", expected)
        self.assertIsNotNone(measured)
        np.testing.assert_allclose(measured, actual, atol=.001)
        img[:] = (0, 0, 255)
        self.assertIsNone(p.wrist.held_center(img, q, "blue", expected))

    def test_unreliable_measurement_stops(self):
        p = station_policy()
        p.obs = dict(state=np.array(START), wrist=np.zeros((480, 640, 3), np.uint8))
        with self.assertRaisesRegex(StopMotion, "wrist could not confirm"):
            list(p.measure_grip("blue", []))

    def test_seeded_contact_variation(self):
        a = ContactStress(989, "all")
        b = ContactStress(989, "all")
        self.assertEqual(a.friction, b.friction)
        self.assertNotEqual(a.friction, ContactStress(990, "all").friction)
        plant = {key: [1., .8, .03] for key in a.friction}
        a.configure(plant)
        for key, scale in a.friction.items():
            self.assertEqual(plant[key], [scale, .8*scale, .03])

    def test_recorded_wrist_grasps(self):
        """Check fit availability on the five archived physical single-cube runs.

        The archive has no ground truth for the block center. A valid fit
        is not permission to move. The offset and consensus gates still apply.
        """
        import json
        from scripts.home_copy_replay import read
        from so101.simulator.home_copy import REFINED

        p = station_policy()
        for key in ("2", "3a", "3b", "4", "5"):
            with self.subTest(take=key):
                folder, meta, _, measured = read(key)
                times = [r["t"] - REFINED["wrist_lag_s"] for r in map(
                    json.loads, (folder / "frames.jsonl").read_text().splitlines()) if r["camera"] == "wrist"]
                colour = meta["trial"]["color"]
                video = cv.VideoCapture(str(folder / "wrist.mp4"))
                estimates = []
                opened = False
                try:
                    for i, t in enumerate(times):
                        self.assertTrue(video.grab())
                        if i % 10:
                            continue
                        aperture = measured[abs(measured[:, 0] - t) < .25, -1]
                        if len(aperture) < 10:
                            continue
                        opened |= aperture.max() >= 18
                        if not opened or aperture.max() >= 18 or aperture.min() < 10:
                            continue
                        state = np.array([np.interp(t, measured[:, 0], q) for q in measured[:, 1:].T])
                        p.obs = dict(state=state)
                        ok, bgr = video.retrieve()
                        self.assertTrue(ok)
                        offset = p.wrist_offset(bgr[:, :, ::-1], colour)
                        if offset is not None:
                            estimates.append(offset)
                finally:
                    video.release()
                self.assertGreaterEqual(len(estimates), 2)
                self.assertTrue(np.isfinite(estimates).all())

    def test_merged_yellow_at_level_five(self):
        # Simplified outline of the merged fourth and fifth blocks in seed 90003.
        p = station_policy()
        q = np.array([-12.48, -37.19, 20.40, 87.38, -90.29])
        p.obs = dict(state=q)
        contour = np.array([[269, 276], [269, 407], [398, 407], [399, 303], [413, 302],
                            [415, 267], [389, 262], [324, 258], [318, 269], [279, 269]], np.int32)
        image = np.zeros((480, 640, 3), np.uint8)
        cv.fillPoly(image, [contour], (255, 255, 0))
        self.assertIsNone(p.wrist_offset(image, "yellow"))

    def test_offsets_bounded_and_disagreement_rejected(self):
        p = station_policy()
        p.obs = dict(state=np.array(START), wrist=np.zeros((480, 640, 3), np.uint8))
        rotation = p.kin._matrix(p.obs["state"][:5])[:3, :3]
        delta = rotation.T @ [.005, 0., .002]
        with patch.object(p, "wrist_offset", side_effect=[delta, delta]):
            list(p.measure_grip("red", []))
        np.testing.assert_allclose(p.grip_offset, [.003, 0., 0.], atol=1e-8)
        np.testing.assert_allclose(p.residual_offset, [.002, 0., 0.], atol=1e-8)
        with (patch.object(p, "wrist_offset", side_effect=[delta, -delta]),
              self.assertRaisesRegex(StopMotion, "could not confirm")):
            list(p.measure_grip("red", []))
        with (patch.object(p, "wrist_offset", return_value=2 * delta),
              self.assertRaisesRegex(StopMotion, "large lateral")):
            list(p.measure_grip("red", []))
