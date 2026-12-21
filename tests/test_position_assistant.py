"""Offline checks for the home read-only reference panel."""

import threading
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from console.mt06_b import position as pos
from console.mt06_b import position_ui as ui


def wrist_fixture():
    cfg = pos.arm.settings()
    k = np.array(cfg["lens"]["K"])
    d = np.array(cfg["lens"]["D"])
    xyz = np.c_[pos.arm.c.checker_xy(21.12, "right") - [0, 119], np.zeros(54)]
    camera = pos.arm.camera(pos.TARGET, cfg["manual_deg"], cfg)
    im = np.full((480, 640, 3), 235, np.uint8)
    for i, j in np.ndindex(10, 7):
        if (i + j) % 2 == 0:
            xy = (
                np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) + [i - 5, j - 3.5]
            ) * 21.12 + [250, 2]
            uv = pos.arm.geo.project(camera, np.c_[xy, np.zeros(4)], k, d)
            cv.fillConvexPoly(
                im,
                np.rint(uv * 16).astype(np.int32),
                (15, 15, 15),
                lineType=cv.LINE_AA,
                shift=4,
            )
    return cfg, xyz, im


class PositionTests(unittest.TestCase):
    def test_all_profiles(self):
        margins = pos.verify_limits()
        self.assertEqual(len(margins), 5)
        for key, profile in pos.profiles().items():
            self.assertGreater(min(margins[key][:5]), 11)
            for sign in (-1, 1):
                for i, name in enumerate(pos.JOINTS):
                    row = profile[name]
                    a, b = row["range_min"], row["range_max"]
                    value = pos.TARGET[i] + sign * pos.TOL[i]
                    tick = (
                        (a + b) / 2 + value * 4095 / 360
                        if i < 5
                        else a + (b - a) * value / 100
                    )
                    self.assertTrue(a < tick < b)
        with self.assertRaises(ValueError):
            pos.verify_limits(pos.TARGET + np.array([0, 0, 0, 6, 0, 0]))
        with self.assertRaises(ValueError):
            pos.verify_limits(pos.TARGET + np.array([0, 0, 0, 0, 40, 0]))

    def test_wide_window_and_sheet_specific_aim(self):
        cfg, xyz, _ = wrist_fixture()
        old = np.array([-12.0, -54.0, 38.0, 89.0, 10.0, 22.0])
        for offset in (-15, 15):
            board = xyz + [offset, 0, 0]
            aim = pos.framing_aim(board, cfg)
            self.assertTrue(np.all(abs(aim - pos.TARGET) < pos.TOL))
            self.assertGreaterEqual(
                pos.framing_margin(aim, board, cfg), pos.framing_margin(old, board, cfg)
            )
        for q in (
            old,
            np.array([-7.0, -50.0, 44.0, 88.0, 3.0, 22.0]),
            pos.TARGET - pos.TOL,
            pos.TARGET + pos.TOL,
        ):
            self.assertFalse(ui.eligible((1, q, [], True), 1))
        for i in range(6):
            q = pos.TARGET + pos.TOL
            q[i] += 0.1
            self.assertTrue(ui.eligible((1, q, [], True), 1))
        self.assertTrue(ui.eligible((1, np.full(6, np.nan), [], True), 1))

    def test_measurement_independent_of_prior(self):
        cfg, xyz, image = wrist_fixture()
        q = pos.TARGET.copy()
        _, row, msg = pos.observe(image, xyz, q, cfg)
        self.assertIsNotNone(row, msg)
        self.assertLess(row["distance_mm"], 1.0)
        self.assertLess(row["angle_deg"], 0.5)
        self.assertLess(row["rms_px"], 1.0)
        q[2] += 5
        _, other, _ = pos.observe(image, xyz, q, cfg)
        np.testing.assert_allclose(
            row["camera_to_table_mm"], other["camera_to_table_mm"], atol=0.2
        )
        self.assertGreater(other["distance_mm"], 5.0)
        self.assertIsNone(pos.observe(image * 0, xyz, q, cfg)[1])
        repeated = pos.compare([dict(row, q=pos.TARGET), dict(other, q=q)])
        self.assertLess(repeated[-1]["camera_shift_mm"], 0.2)
        self.assertGreater(repeated[-1]["change_in_residual_mm"], 5.0)

    def test_saved_grid_when_occluded(self):
        cfg, xyz, wrist = wrist_fixture()
        cfg["bar_mm"] = 96
        front = np.zeros((720, 1280, 3), np.uint8)
        board = (xyz, np.zeros((54, 2)))

        def measure(image):
            return ui.measurement(front, image, pos.TARGET, board, cfg)

        _, row, msg = measure(wrist)
        self.assertIsNotNone(row, msg)
        self.assertFalse(row["front"]["live_verified"])
        self.assertIsNone(row["front"]["p95_shift_px"])
        self.assertIsNone(measure(wrist * 0)[1])
        with patch.object(
            ui.arm, "check_board", side_effect=ValueError("Reference mismatch")
        ):
            self.assertIsNone(measure(wrist)[1])
        with patch.object(
            ui.arm,
            "check_board",
            return_value={"visible_corners": 54, "p95_shift_px": 0.1},
        ):
            self.assertTrue(measure(wrist)[1]["front"]["live_verified"])

    def test_stability_and_capture(self):
        h = pos.History()
        for i in range(10):
            self.assertFalse(h.add(i / 10, [2] * 6))
        self.assertTrue(h.add(1, [2] * 6))
        self.assertFalse(h.add(1.05, [2, 6, 2, 2, 2, 2]))
        self.assertFalse(h.add(3, [2] * 6))
        self.assertTrue(ui.eligible(None, 1))
        self.assertTrue(ui.eligible((0, pos.TARGET, [], True), 1))
        self.assertTrue(ui.eligible((1, pos.TARGET, [], False), 1))
        self.assertFalse(ui.eligible((1, pos.TARGET, [], True), 1))
        with self.assertRaises(ValueError):
            ui.fresh({ui.mac.FRONT: (1, None), ui.mac.DEVICE: (0.88, None)}, 1)

    def test_encoder_reader_only_reads(self):
        stop = threading.Event()
        profiles = pos.profiles()["home_right"]

        class Port:
            is_open = True

            def __init__(self, name):
                pass

            def setBaudRate(self, rate):
                return rate == 1000000

            def closePort(self):
                self.is_open = False

        class Packet:
            def __init__(self, mode):
                pass

            def readTxRx(self, port, motor, address, size):
                value = (
                    0
                    if address == 40
                    else profiles[pos.JOINTS[motor - 1]]["position_ticks"]
                )
                return list(value.to_bytes(size, "little")), 0, 0

        events = []

        def publish(sample, error):
            events.append((sample, error))
            stop.set()

        with (
            patch("scservo_sdk.PortHandler", Port),
            patch("scservo_sdk.PacketHandler", Packet),
            patch.object(pos.arm.bus, "verify"),
        ):
            ui.encoder_loop("fake", stop, publish)
        self.assertIsNotNone(events[0][0])
        self.assertEqual(events[0][1], "")
