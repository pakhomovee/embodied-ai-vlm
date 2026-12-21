"""Offline geometry checks. No serial, display, camera or GPU access."""

import json
import unittest

import numpy as np

from scripts import align_iphone as phone
from scripts import verify_follower_pose as geo
from scripts.check_wrist_board import floor_xy
from scripts.follower_ranges import endpoint, normalized


class Geometry(unittest.TestCase):
    def test_recorded_fit(self):
        root = geo.OUT / "manual-check"

        def load(name):
            return json.loads((root / name).read_text())

        data = []
        for orientation, n in [("home", "01"), ("rotated", "02")]:
            xy = np.array(load(f"board-{orientation}.json")["xy_mm"])
            rows = [json.loads(line) for line in (root / f"wrist-board-{n}.jsonl").read_text().splitlines()]
            data.append((xy, rows))
        lens = json.loads((geo.OUT / "wrist.json").read_text())
        profile = json.loads((geo.OUT / "follower-candidate.json").read_text())
        spot = np.loadtxt(root / "offset.csv", delimiter=",")
        observed = geo.analyze(data, lens, profile, spot)
        expected = load("offset-check.json")
        self.assertEqual(len(observed["per_pose"]), 12)
        self.assertAlmostEqual(
            observed["summary_rms_px"]["held_out_px"], expected["summary_rms_px"]["held_out_px"], delta=0.1
        )
        self.assertAlmostEqual(
            observed["cube_check"]["predictions"]["fit"]["equivalent_table_error_mm"], 6.38, delta=0.15
        )
        self.assertGreater(observed["cube_check"]["predictions"]["range_midpoint"]["error_px"], 150)
        self.assertEqual(
            observed["cube_check"]["ticks_outside_candidate_range"], {"shoulder_lift": -5, "elbow_flex": 5}
        )

    def test_simulation_export(self):
        lens = json.loads((geo.OUT / "wrist.json").read_text())
        root = geo.OUT / "manual-check"
        report = json.loads((root / "center-check.json").read_text())
        run = json.loads((root / "sim-camera.json").read_text())
        camera = geo.simulation_camera(lens, report)
        np.testing.assert_allclose(geo.mount(camera), report["gripper_from_opencv_camera_mm"], atol=1e-8)
        np.testing.assert_allclose(geo.mount(camera), geo.mount(run), atol=1e-8)
        self.assertEqual(camera["K"], lens["K"])
        self.assertEqual(camera["D"], lens["D"])
        self.assertNotIn("angle_change_deg", camera)

    def test_correct_stabilization(self):
        points = np.array([[400, 101, 0], [344, -41, 0], [123, 4, 0]])
        for zoom, dx in [(1.0, 0.0), (0.97, 16.3)]:
            pixels = phone.project(points) * zoom + [dx, 359.5 * (1 - zoom)]
            np.testing.assert_allclose(floor_xy(pixels, (zoom, dx)), points[:, :2], atol=0.01)

    def test_joint_chain(self):
        # Independent SAPIEN model measurements at the rendered neutral pose.
        np.testing.assert_allclose(geo.gripper(np.zeros(5))[:3, 3], [315.599, -0.177, 236.770], atol=0.01)
        profile = json.loads((geo.OUT / "follower-candidate.json").read_text())
        mid = [(s["range_min"] + s["range_max"]) / 2 for s in profile.values()]
        np.testing.assert_allclose(normalized(profile, mid), [0, 0, 0, 0, 0, 50])
        self.assertEqual(normalized(profile, [*mid[:5], profile["gripper"]["range_max"]])[-1], 100)

    def test_grid_correspondence(self):
        lens = json.loads((geo.OUT / "wrist.json").read_text())
        M = geo.mount(lens)
        k, d = np.array(lens["K"]), np.array(lens["D"])
        q = np.array([2087.0, 1901.0, 1993.0, 2994.0, 994.0, 2324.0])
        T = geo.camera(q, M, np.zeros(10))
        pts = np.array([[300.0 + y * 21.0, 80.0 - x * 21.0, 0] for y in range(6) for x in range(9)])
        uv = geo.project(T, pts, k, d)
        for image in [uv, uv[::-1]]:
            rows = geo.observations([{"ticks": q, "xy_px": image}], pts, M, k, d)
            np.testing.assert_allclose(rows[0][1], uv)
        self.assertLess(geo.pose_from_board(pts, uv, k, d)[1], 0.001)

    def test_reject_spike(self):
        t = np.arange(21) * 0.06
        data = np.array([2010] * 10 + [3010] + [2000] * 10)
        self.assertEqual(endpoint(t, data, False), 2000)
        with self.assertRaises(ValueError):
            endpoint(t, data, True)
