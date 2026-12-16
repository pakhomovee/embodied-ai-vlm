"""Reproduce the TA session profiles without the demo videos or a policy."""

import csv
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np

from scripts.replay_ta_fixed import cases, replay_frames
from scripts.verify_ta_cameras import contact_rows, measurements, sample_times
from scripts.view_ta import Camera
from so101.config import compose_run
from so101.data.supervision import wrist_chain, wrist_pose
from so101.simulator.front import sensor_pixel, source_pixels
from so101.simulator.lift_env import LiftEnv
from so101.simulator.setup import station_from
from so101.simulator.sort_env import SortEnv
from so101.simulator.stack_env import StackEnv
from so101.simulator.wrist import focus_by_depth


def refined(task, *overrides):
    return compose_run(task + "_env", ["setup=ta_refined", *overrides])


class SessionTests(unittest.TestCase):
    def test_contact_intervals_preserve_misses_and_retries(self):
        state = np.zeros((30, 12))
        state[:8, 5] = 40
        state[8:21, 5] = 27.8
        held = np.zeros((30, 2), dtype=bool)
        held[6:10, 1] = True
        held[12:20, 1] = True
        red, green = contact_rows("sort", 1, state, held)
        self.assertIsNone(red["first_held"])
        self.assertIsNone(red["jaw_start"])
        self.assertEqual((green["jaw_start"], green["jaw_end"]), (8, 20))
        self.assertEqual((green["first_held"], green["last_held"], green["contact_spans"]), (6, 19, 2))

    def test_opening_plateau_and_retry_do_not_define_contact(self):
        state = np.zeros((90, 6))
        state[5:40, 5] = 31
        state[40:55, 5] = 44
        state[55:, 5] = 31
        track = np.zeros((90, 1), dtype=bool)
        track[4:11] = True
        track[54:] = True
        track[67] = False
        row, = contact_rows("lift", 0, state, track)
        self.assertEqual((row["jaw_start"], row["jaw_end"]), (55, 89))
        self.assertEqual((row["grip_start"], row["grip_end"]), (54, 89))
        self.assertEqual((row["first_held"], row["contact_spans"]), (4, 3))
        self.assertEqual(row["end_censored"], 1)
        self.assertIn(7, sample_times(state))

    def test_video_review_coverage_and_event_bounds(self):
        directory = Path(__file__).resolve().parents[1] / "experiments" / "records"
        with (directory / "ta-visual-labels.csv").open() as stream:
            labels = {(r["task"], int(r["episode"])): r for r in csv.DictReader(stream)}
        self.assertEqual(labels.keys(), cases().keys())
        self.assertEqual(labels["stack", 63]["right_object"], "green")
        expected = {(t, i, side) for t, i in labels
                    for side in (["right", "left"] if t == "sort" else ["right"])}
        with (directory / "ta-jaw-events.csv").open() as stream:
            for r in csv.DictReader(stream):
                key = r["task"], int(r["episode"])
                expected.remove((*key, r["side"]))
                n = int(labels[key]["frames"])
                self.assertTrue(0 <= int(labels[key]["review_frame"]) < n)
                if r["jaw_start"]:
                    end = int(r["last_plateau_sample"])
                    self.assertTrue(0 <= int(r["jaw_start"]) <= end < n)
                    self.assertEqual(int(r["end_censored"]), int(end == n - 1))
        self.assertFalse(expected)

    def test_green_refit_is_replay_only(self):
        with self.assertRaises(ValueError):
            cases("ta_refined", green_fit=True)
        old = cases("ta_contact")
        new = cases("ta_contact", green_fit=True)
        self.assertEqual(old.keys(), new.keys())
        for key, row in old.items():
            if key[0] != "sort":
                self.assertEqual(row, new[key])
            for field in ("green_yaw_rad", "red_x_m", "red_y_m", "red_yaw_rad"):
                self.assertEqual(new[key][field], row[field])
        self.assertEqual([k for k in old if old[k]["expected_pass"] != new[k]["expected_pass"]],
                         [("sort", 23), ("sort", 64)])
        self.assertEqual(cases("ta_contact"), old)

    def test_contact_profile_isolated(self):
        station = compose_run("sort_env", ["setup=ta_contact"]).setup
        original = refined("sort").setup
        self.assertEqual(station.arm.ta.left.jaw_damping, 0.46)
        self.assertEqual(station.arm.gripper_drive, original.arm.gripper_drive)
        self.assertNotIn("jaw_damping", station.arm.ta.right)
        self.assertNotIn("jaw_damping", original.arm.ta.left)
        self.assertEqual(station.layout, original.layout)
        new, old = cases("ta_contact"), cases()
        self.assertEqual(len(new), 250)
        self.assertEqual([key for key in old if new[key] != old[key]], [("sort", 28)])

    def test_video_samples_both_jaws_and_clips_at_end(self):
        state = np.zeros((90, 12))
        state[25:37, 11] = 31
        state[60:, 5] = 27.8
        state[5:9, 5] = 27.8
        self.assertEqual(sample_times(state), [0, 7, 27, 30, 42, 44, 62, 74, 83, 89])
        self.assertEqual(sample_times(np.zeros((23, 6))), [0, 22])

    def test_camera_measurement_preserves_missing_detections(self):
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        frame = blank.copy()
        frame[100:151, 200:251, 1] = 255
        row = measurements(frame, blank, "left_wrist", "sort")
        self.assertEqual(row["green_real_u"], 225)
        self.assertEqual(row["green_real_v"], 125)
        self.assertTrue(np.isnan(row["green_sim_u"]))
        self.assertGreater(row["mae80"], 0)

    def test_visual_audit_continues_after_first_terminal_tick(self):
        env = Mock()
        env.substeps = 2
        env.station.scene.physics_hz = 240
        env.drives = {}
        for stop, expected in ((True, ["success"]), (False, ["success", None])):
            env.physics_ticks = 0
            env.measure_tick.side_effect = [(None, "success"), (None, None)] + [(None, None)] * 2
            results = replay_frames(env, np.zeros((3, 1, 6)), None, stop_at_terminal=stop)
            self.assertEqual(list(results), expected)
            self.assertEqual(env.physics_ticks, 1 if stop else 4)

    def test_free_camera_and_orbit(self):
        cam = Camera(refined("sort").operator_view, overview=True)
        home = cam.pose().to_transformation_matrix()
        cam.move("w")
        moved = cam.pose().to_transformation_matrix()
        np.testing.assert_allclose(
            moved[:3, 3] - home[:3, 3], 0.035 * home[:3, 0], atol=1e-6
        )
        cam.mouse(cv2.EVENT_LBUTTONDOWN, 0, 0, cv2.EVENT_FLAG_LBUTTON, None)
        cam.mouse(cv2.EVENT_MOUSEMOVE, 40, 20, cv2.EVENT_FLAG_LBUTTON, None)
        np.testing.assert_allclose(cam.pose().p, moved[:3, 3], atol=1e-6)
        self.assertFalse(
            np.allclose(cam.pose().to_transformation_matrix()[:3, :3], home[:3, :3])
        )
        target = cam.target.copy()
        cam.mouse(
            cv2.EVENT_MOUSEMOVE,
            60,
            35,
            cv2.EVENT_FLAG_LBUTTON | cv2.EVENT_FLAG_SHIFTKEY,
            None,
        )
        np.testing.assert_allclose(cam.target, target)
        self.assertFalse(np.allclose(cam.pose().p, moved[:3, 3]))
        cam.move("r")
        np.testing.assert_allclose(cam.pose().to_transformation_matrix(), home)

    def test_isolation_and_scoring(self):
        for task in ("lift", "lift_hold", "stack", "sort"):
            fixed = compose_run(task + "_env", ["setup=ta_fixed"])
            cfg = refined(task)
            self.assertNotIn("response", fixed.setup.cameras)
            station = station_from(cfg.setup)
            self.assertIsNone(station_from(fixed.setup).cameras.front_edge_radius_px)
            self.assertEqual(station.cameras.front_edge_radius_px, 300.0)
            if task.startswith("lift"):
                self.assertEqual(set(station.cameras.response), {"right"})
                self.assertNotIn("rgb", station.cameras.response["right"])
                self.assertEqual(station.cameras.response["right"]["near_m"], 0.115)
            else:
                self.assertTrue(station.cameras.show_wrist_board)
                self.assertEqual(set(station.cameras.response), {"left", "right", "front"})
            self.assertEqual(station.arm.stiffness, 210 if task == "stack" else 80)
            self.assertEqual(station.arm.gripper_drive, fixed.setup.arm.gripper_drive)
            self.assertEqual(station.arm.jaw_material, fixed.setup.arm.jaw_material)
            self.assertEqual(cfg.setup.objects, fixed.setup.objects)
            self.assertEqual(cfg.setup.scene, fixed.setup.scene)
            for key in fixed:
                if key != "setup":
                    self.assertEqual(cfg[key], fixed[key], key)

    def test_front_edge_continuation(self):
        c = station_from(refined("sort").setup).cameras
        k = np.array([[c.fx_px, 0, c.cx_px], [0, c.fy_px, c.cy_px], [0, 0, 1.]])
        d = np.array(c.distortion)
        size = c.width_px, c.height_px
        p, _ = cv2.getOptimalNewCameraMatrix(k, d, size, c.rig.projection_alpha, size)
        p[:2, 2] = np.array(size) / 2
        grid = np.indices(size[::-1], dtype=np.float32)[::-1].transpose(1, 2, 0).copy()
        original = cv2.undistortPoints(grid.reshape(-1, 1, 2), k, d, P=p).reshape(grid.shape)
        np.testing.assert_array_equal(source_pixels(grid, k, d, None, p), original)
        radius = c.front_edge_radius_px
        result = source_pixels(grid, k, d, radius, p)
        central = np.linalg.norm(grid - k[:2, 2], axis=-1) <= radius
        np.testing.assert_array_equal(result[central], original[central])
        self.assertTrue(np.all((result >= 0) & (result <= np.array(size) - 1)))
        dy, dx = np.gradient(result, axis=(0, 1))
        self.assertTrue(np.all(dx[..., 0]*dy[..., 1] - dx[..., 1]*dy[..., 0] > 0))
        for axis in (0, 1):
            self.assertLess(np.linalg.norm(np.diff(result, axis=axis), axis=-1).max(), 4)
        for x, y in ((0, 0), (639, 479), (30, 240), (320, 240), (630, 6)):
            ray = (result[y, x] - p[:2, 2]) / p.diagonal()[:2]
            np.testing.assert_allclose(sensor_pixel(ray, k, d, radius), [x, y], atol=.02)

    def test_both_sort_camera_sessions_share_physics(self):
        early = refined("sort", "setup.front_view=sort_A")
        late = refined("sort")
        self.assertEqual(early.setup.arm, late.setup.arm)
        self.assertEqual(early.setup.cameras.front_from_near_m, 0.26363)
        self.assertEqual(late.setup.cameras.front_from_near_m, 0.25793)

    def test_lens_defocus(self):
        settings = station_from(refined("stack").setup).cameras.response["right"]
        image = np.zeros((120, 161, 3), dtype=np.uint8)
        image[:, 80:] = 255

        def render(depth):
            z = np.full(image.shape[:2], depth, dtype=np.float32)
            return focus_by_depth(image, z, 6.625 / 4, settings)

        close, middle, far = [render(d) for d in (0.10, 0.16, 0.3)]
        self.assertEqual(close.shape, image.shape)
        self.assertEqual(close.dtype, np.uint8)
        self.assertGreater(close[0, 79, 0], middle[0, 79, 0])
        self.assertGreater(middle[0, 79, 0], far[0, 79, 0])
        np.testing.assert_array_equal(render(0.0), far)

    def test_replay_fixture(self):
        root = Path(__file__).resolve().parents[1] / "experiments/records"
        with (root / "ta-refined-replays.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        cases = {(row["task"], int(row["episode"])): row for row in rows}
        self.assertEqual(len(rows), 250)
        self.assertEqual(len(cases), 250)
        for task, expected in (("lift", 50), ("stack", 85), ("sort", 77)):
            self.assertEqual(
                sum(int(r["expected_pass"]) for r in rows if r["task"] == task),
                expected,
            )
        for task, count in (("lift", 50), ("stack", 100), ("sort", 100)):
            for i in range(count):
                row = cases[task, i]
                split = "held_out" if i % 5 == 3 else "fit"
                if task == "lift":
                    split = "regression"
                    self.assertEqual(row["baseline_pass"], row["expected_pass"])
                self.assertEqual(row["sample"], split)
        with (root / "ta-fixed-replays.csv").open() as stream:
            for old in csv.DictReader(stream):
                case = cases[old["task"], int(old["episode"])]
                self.assertEqual(old["expected_pass"], case["baseline_pass"])
                for key in old:
                    if key.endswith(("_m", "_rad")):
                        self.assertEqual(old[key], case[key])
        with (root / "ta-refined-metrics.csv").open() as stream:
            metrics = list(csv.DictReader(stream))
        self.assertEqual(len(metrics), 200)
        for row in metrics:
            case = cases[row["task"], int(row["episode"])]
            self.assertEqual(row["passed_ta_fixed"], case["baseline_pass"])
            self.assertEqual(row["passed_ta_refined"], case["expected_pass"])

    def check_render(self, cls, task, roles):
        config = refined(task)
        env = cls(config)
        try:
            obs, _ = env.reset(seed=17)
            self.assertEqual(set(obs["images"]), roles)
            for image in obs["images"].values():
                self.assertEqual(image.shape, (480, 640, 3))
                self.assertEqual(image.dtype, np.uint8)
                self.assertGreater(float(image.std()), 1)
            for side, drive in env.drives.items():
                q = obs["state"][side + "_arm"]
                camera = env.world.wrist if side == "right" else env.world.left_wrist
                chain = wrist_chain(config.setup.arm, side=side)
                p, r = wrist_pose(config.setup.layout, chain, q, side=side)
                pose = camera.global_pose.to_transformation_matrix()
                np.testing.assert_allclose(pose[:3], np.c_[r, p], atol=2e-6)
                cal = config.setup.arm.ta[side]
                self.assertAlmostEqual(
                    camera.get_intrinsic_matrix()[0, 0], cal.wrist_focal_px, delta=0.001
                )
                self.assertAlmostEqual(drive.limits[5][0], cal.lower_pct, places=4)
                np.testing.assert_allclose(
                    drive.model_angles(q), drive.arm.qpos[drive.indices], atol=1e-6
                )
        finally:
            env.close()

    def test_stack_render(self):
        self.check_render(StackEnv, "stack", {"front", "wrist"})

    def test_lift_render(self):
        self.check_render(LiftEnv, "lift", {"front", "wrist"})

    def test_sort_render(self):
        self.check_render(SortEnv, "sort", {"front", "left_wrist", "right_wrist"})
