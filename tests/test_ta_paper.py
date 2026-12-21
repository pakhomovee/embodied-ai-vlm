"""Offline geometry, scanner and profile tests for the TA v2 calibration policy."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from console.mt06_b import calibrate as c
from console.mt06_b import ta_arm


def render(pixels, canvas=None):
    if canvas is None:
        canvas = np.full((480, 640, 3), 255, np.uint8)
    base = np.array([[0, 0], [119, 0], [119, 119], [0, 119]], np.float32)
    for i, quad in enumerate(pixels.reshape(36, 4, 2)):
        if np.any(quad < 1) or np.any(quad > [638, 478]):
            continue
        marker = cv2.aruco.generateImageMarker(c.dictionary(), i, 120)
        transform = cv2.getPerspectiveTransform(base, quad.astype(np.float32))
        im = cv2.warpPerspective(marker, transform, (640, 480), borderValue=255)
        np.minimum(canvas, im[:, :, None], out=canvas)
    return canvas


def synthetic(folder, task, side, shift=0):
    """Project known sheet corners into a front image and nine moving wrist poses."""
    folder.mkdir()
    prior = c.reference_pose("sort_B" if task == "sort" else "single")
    center = [250 + shift, 121 if side == "right" else 479]
    corners = np.vstack(
        [c.tag_xy(tag, np.array([0.98, 0.99]))[:, ::-1] for tag in range(36)]
    )
    xyz = np.c_[corners + center, np.zeros(len(corners))]
    front = render(c.project(xyz, prior))
    c.save_rgb(folder / "front.png", front)
    c.save_json(
        folder / "calibration.json",
        {
            "task": task,
            "reference": "sort_B" if task == "sort" else "single",
            "camera_center_mm": prior[:3].tolist(),
            "world_to_cv_rotation": c.rotation(prior).tolist(),
            "tape_fit": {"p95_mm": 1.0},
        },
    )
    model = c.wrist_model(
        task, side, np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, -1.0, 0.0, 15.0])
    )
    for number, q in enumerate(c.VIEWS, 1):
        sample = folder / f"pose-{number:02d}"
        sample.mkdir()
        state = np.array(c.HOMES[task])
        state[0 if side == "left" else -1, :5] = q
        c.save_json(sample / "state.json", {"measured": state.tolist(), "side": side})
        c.save_rgb(sample / "front.png", front)
        uv = c.wrist_residual(model, side, (q, xyz, np.zeros_like(corners)))
        c.save_rgb(
            sample / (f"{side}_wrist.png" if task == "sort" else "wrist.png"),
            render(uv),
        )


class PaperTests(unittest.TestCase):
    def test_ta_scan_waits_for_feedback_and_resumes(self):
        home = np.array(c.HOMES["lift"])
        q = home.copy()
        with tempfile.TemporaryDirectory() as root, patch.object(
            c.time, "monotonic", side_effect=np.arange(0, 46, 1 / 30)
        ):
            scan = c.Scan("lift", "right", q, Path(root))
            for i in range(1200):
                target = scan.advance(q, {}).reshape(q.shape)
                self.assertLessEqual(np.max(abs(target-q)), c.TA_SCAN.capture_deg + 1e-6)
                if i >= 15:
                    q += 0.16 * (target - q)
                if scan.stage == len(scan.path):
                    break
            self.assertGreater(scan.paced_updates, 0)
            self.assertEqual(scan.stage, len(scan.path))
            self.assertTrue((Path(root) / "scan_complete.json").exists())

    def test_ta_scan_records_stalled_or_displaced_follower(self):
        for displaced in (False, True):
            with self.subTest(displaced=displaced), tempfile.TemporaryDirectory() as root, patch.object(
                c.time, "monotonic", side_effect=np.arange(0, 46, 1 / 30)
            ):
                q = np.array(c.HOMES["lift"])
                scan = c.Scan("lift", "right", q, Path(root))
                if displaced:
                    q[0, 0] += c.TA_SCAN.tracking[0] + 1
                reason = "shoulder_pan" if displaced else "did not catch up"
                with self.assertRaisesRegex(RuntimeError, reason):
                    for _ in range(120):
                        scan.advance(q, {})
                stop = json.loads((Path(root) / "scan_stop.json").read_text())
                self.assertIn(reason, stop["reason"])
                self.assertEqual(stop["saved_views"], 0)
                self.assertFalse((Path(root) / "scan_complete.json").exists())

    def test_scan_paths(self):
        image = np.zeros((480, 640, 3), np.uint8)
        for task, side in c.WRIST:
            with (
                self.subTest(task=task, side=side),
                tempfile.TemporaryDirectory() as root,
            ):
                home = np.array(c.HOMES[task])
                q = home.copy()
                with patch.object(
                    c.time, "monotonic", side_effect=np.arange(0, 46, 1 / 30)
                ):
                    scan = c.Scan(task, side, q, Path(root))
                    for _ in range(1200):
                        target = scan.advance(q, {"front": image}).reshape(q.shape)
                        self.assertLessEqual(np.abs(target - q).max(), 0.751)
                        np.testing.assert_array_equal(target[:, 5], home[:, 5])
                        if task == "sort":
                            index = 1 if side == "left" else 0
                            np.testing.assert_array_equal(target[index], home[index])
                        q = target
                        if scan.stage == len(scan.path):
                            break
                    self.assertEqual(scan.stage, len(scan.path))
                    self.assertEqual(len(list(Path(root).glob("pose-*/state.json"))), 9)
                    np.testing.assert_allclose(q, home)

    def test_wrist_maps_reference_pixels_to_source(self):
        for task, side in c.WRIST:
            a = c.wrist_model(task, side, np.zeros(11))
            b = c.wrist_model(task, side, np.arange(11) * 0.1)
            for q in c.VIEWS:
                xyz = np.array([[250, 121 if side == "right" else 479, 15.0]], float)
                sample = q, xyz, np.zeros((1, 2))
                uv = c.wrist_residual(a, side, sample)
                expected = c.wrist_residual(b, side, sample)
                H = c.wrist_transform(q, task, side, b)
                np.testing.assert_allclose(
                    cv2.perspectiveTransform(uv[None], H)[0], expected, atol=1e-6
                )

    def test_scan_rejects_normalized(self):
        policy = c.DummyPolicy(c.DummyPolicyConfig())
        policy.enable_normalized()
        image = np.zeros((480, 640, 3), np.uint8)
        with (
            patch.dict("os.environ", {"SO101_SCAN": "right"}),
            self.assertRaisesRegex(ValueError, "no-normalized"),
        ):
            policy.get_action(
                {
                    "prompt": "lift the cube",
                    "state": {"right_arm": np.zeros(6)},
                    "images": {"front": image, "wrist": image},
                }
            )

    def test_both_sort_arms_required_and_ordered(self):
        with tempfile.TemporaryDirectory() as root:
            right, left, out = (Path(root) / k for k in ("right","left","sort.npz"))
            for folder in (right, left):
                synthetic(folder, "sort", folder.name)
                c.fit_wrist(folder, 137.2, 138.6)
                c.save_json(folder / "scan_complete.json", {"side": folder.name, "views": 9})
                c.save_json(folder / "settings.json", {"task": "sort", "side": folder.name, "devices": {}})
                (folder / "validated-run.txt").write_text(str(folder))
                (Path(root) / f"sort-{folder.name}.selected").write_text(str(folder))
                if folder == right:
                    with self.assertRaisesRegex(ValueError, "left registration"):
                        ta_arm.export_selected(Path(root), "sort", out)
            with self.assertRaisesRegex(ValueError, "requires wrist fits"):
                c.export_policy(right, [right], out)
            ta_arm.export_selected(Path(root), "sort", out)
            profile = c.Alignment(out)
            expected = [profile.wrists[s]["joint_delta_deg"][:4] for s in ("left","right")]
            np.testing.assert_allclose(profile.fitted_angles(("left_arm","right_arm")),expected)
            with self.assertRaises(ValueError):
                profile.fitted_angles(("right_arm",))
            station = Path(root) / "station.npz"
            ta_arm.export_selected(Path(root), "sort", station, station=True)
            shared = c.Alignment(station)
            np.testing.assert_allclose(shared.fitted_angles(("right_arm",)), expected[1:])
            np.testing.assert_allclose(shared.fitted_angles(("left_arm","right_arm")), expected)
            self.assertFalse(np.array_equal(shared.single, shared.front))
            for task in c.HOMES:
                sides = ["left", "right"] if task == "sort" else ["right"]
                frames = {"front": c.read_rgb(right/"front.png")}
                for side in sides:
                    name = f"{side}_wrist" if task == "sort" else "wrist"
                    frames[name] = frames["front"]
                aligned = shared.apply(task, frames, {s+"_arm": c.VIEWS[0] for s in sides})
                self.assertEqual(set(aligned),set(frames))
            bad = json.loads((left/"calibration.json").read_text())
            bad["camera_center_mm"][0] += 20
            c.save_json(left/"calibration.json",bad)
            with self.assertRaisesRegex(ValueError, "Front registrations"):
                ta_arm.export_selected(Path(root), "sort", station, station=True)
            c.save_json(left / "settings.json", {"task":"sort","side":"left","devices":{"left-id":"other"}})
            with self.assertRaisesRegex(ValueError, "different camera"):
                ta_arm.export_selected(Path(root), "sort", out)

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as root:
            run, repeat, out = (Path(root) / k for k in ("run", "repeat", "test.npz"))
            synthetic(run, "lift", "right")
            synthetic(repeat, "lift", "right", 3)
            c.fit_wrist(run, 137.2, 138.6, repeat)
            c.export_policy(run, [run], out)
            profile = c.Alignment(out)
            image = c.read_rgb(run / "pose-01/wrist.png")
            images = {"front": c.read_rgb(run / "front.png"), "wrist": image}
            corrected = profile.apply("lift", images, {"right_arm": c.VIEWS[0]})
            self.assertFalse(np.array_equal(corrected["wrist"], image))
            with self.assertRaises(ValueError):
                profile.apply("stack", images, {})
            invalid = json.loads((run / "wrist_fit.json").read_text())
            invalid["improved_and_under_3mm"] = False
            c.save_json(run / "wrist_fit.json", invalid)
            with self.assertRaisesRegex(ValueError, "validation failed"):
                c.export_policy(run, [run], Path(root) / "bad.npz")
