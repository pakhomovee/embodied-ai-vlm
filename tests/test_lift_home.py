"""No cameras, motor commands or live serial ports."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from scripts import lift_home as home
from scripts.hold_home_pose import check_start
from scripts.lift_reset_path import heights, staged
from scripts.test_live_lift import target


class LiftHome(unittest.TestCase):
    def test_supported_pose_reset_would_lower_both_hinges(self):
        report = home.forearm_descent([2216, 1194, 2779, 2802, 2137, 2380])
        self.assertEqual(report["shoulder_elbow_pairs"], 4692)
        for key in ("console", "fitted"):
            lo, hi = report[key]["minimum_drop_mm"], report[key]["maximum_drop_mm"]
            nominal = report[key]["nominal_drop_mm"]
            self.assertTrue(17 < lo[0] < nominal[0] < hi[0] < 31)
            self.assertTrue(5 < lo[1] < nominal[1] < hi[1] < 24)

    def test_reset_ranges_agree_with_console_through_both_edges(self):
        for i, (lo, hi) in enumerate(home.reset_ranges()):
            for value, expected in ((lo - 1, False), (lo, True), (hi, True), (hi + 1, False)):
                ticks = home.RESET_REST.copy()
                ticks[i] = value
                within, _ = home.classify(home.normalized(home.PROFILE, ticks))
                self.assertEqual(within[i], expected)

    def test_near_stop_overrides_broad_course_acceptance(self):
        ticks = [2216, 1014, 2966, 2803, 2137, 2380]
        self.assertTrue(home.classify(home.normalized(home.PROFILE, ticks))[1].all())
        self.assertIn("upper limit 3 ticks", home.near_limit(ticks))
        with patch.object(home.cv, "polylines", side_effect=AssertionError("near-limit target drawn")):
            self.run_display(ticks=ticks, supported=True)
        ticks[2] = 2949
        self.assertIsNotNone(home.near_limit(ticks))
        ticks[2] -= 1
        self.assertIsNone(home.near_limit(ticks))

    def test_supported_guide_distinguishes_settled_pose(self):
        q = [2220, 1017, 2915, 2789, 2139, 2381]
        self.assertTrue(home.supported_matches(home.RESET_REST).all())
        self.assertEqual(np.flatnonzero(~home.supported_matches(q)).tolist(), [1, 2, 3])
        self.assertEqual(
            home.display(home.normalized(home.PROFILE, q), "TEST", home.SUPPORTED, ticks=q).shape,
            (640, 1160, 3),
        )

    def test_exact_course_and_higher_endpoint(self):
        home.validate()
        for field in ("target_ticks", "staged_ticks"):
            ticks = np.array(home.CONFIG[field])
            q = home.normalized(home.PROFILE, ticks)
            self.assertTrue(home.classify(q)[0].all())
            check_start(ticks)
            # The physical first-move test must remain tied to its supported start.
            with self.assertRaisesRegex(RuntimeError, "Different start"):
                target(ticks, q)

    def test_reject_changed_ticks_and_reference(self):
        with (
            patch.dict(home.CONFIG, staged_ticks=[0] * 6),
            self.assertRaisesRegex(ValueError, "conversion"),
        ):
            home.validate()
        with (
            patch.dict(home.CONFIG, calibration_id="another"),
            self.assertRaisesRegex(ValueError, "reference"),
        ):
            home.validate()

    def test_saved_reading_and_display(self):
        q = home.normalized(home.PROFILE, home.SAVED)
        reset, start = home.classify(q)
        self.assertEqual(reset.sum(), 1)
        self.assertEqual(np.flatnonzero(~start).tolist(), [1, 2])
        self.assertEqual(home.display(q, "TEST").shape, (640, 1160, 3))
        for bad in (q[:5], [np.nan] * 6):
            with self.assertRaises(ValueError):
                home.classify(bad)

    def test_reset_geometry(self):
        import robot_console as console

        start = home.normalized(home.PROFILE, home.SAVED)
        end = home.normalized(home.PROFILE, home.CONFIG["staged_ticks"])
        q = staged(start, end, console.RESET_STEP)
        np.testing.assert_allclose(q[[0, -1]], [start, end])
        self.assertTrue(np.all(abs(np.diff(q, axis=0)) <= console.RESET_STEP + 1e-8))
        self.assertEqual(np.flatnonzero(q[1] - q[0]).tolist(), [1])
        self.assertLess(min(heights(home.GOAL)), 0)
        report = home.rehearsal()
        self.assertEqual(report["physical_commands"], 0)
        self.assertEqual(report["reset_matches"], 6)
        for estimate in report["jaw_clearance"].values():
            self.assertGreater(estimate["min_mm"], 0)
            self.assertGreater(estimate["end_mm"], estimate["min_mm"])
        with (
            patch.object(home, "geometry", return_value={"console": {"min_mm": -2}}),
            self.assertRaisesRegex(ValueError, "contact"),
        ):
            home.rehearsal()

    def run_display(self, torque=0, stale=False, *, ticks=home.SAVED, supported=False):
        port = Mock(is_open=True)
        calls = []

        def read(_, motor, addr, size):
            calls.append((motor, addr))
            value = torque if addr == 40 else ticks[motor - 1]
            return value.to_bytes(size, "little"), 0, 0

        packet = SimpleNamespace(readTxRx=read)  # No write methods.
        sdk = SimpleNamespace(PortHandler=lambda name: port, PacketHandler=lambda version: packet)
        clock = Mock(side_effect=[0, 0, 0, 0.3 if stale else 0.01])
        # Spy on GUI entry points only, leaving the drawing functions real.
        with (
            patch.dict("sys.modules", scservo_sdk=sdk),
            patch.object(home, "verify"),
            patch.object(home.cv, "namedWindow"),
            patch.object(home.cv, "imshow"),
            patch.object(home.cv, "waitKey", return_value=ord("q")),
            patch.object(home.cv, "destroyAllWindows"),
            patch.object(home.time, "monotonic", clock),
        ):
            try:
                home.live({}, supported=supported)
            finally:
                port.closePort.assert_called_once()
        return calls

    def test_out_of_range_guide_is_read_only(self):
        ticks = [2220, 1017, 2970, 2790, 2139, 2381]
        self.assertEqual(home.outside_limits(ticks), "Elbow at 2970 ticks outside 772 to 2969")
        with patch.object(home.cv, "polylines", side_effect=AssertionError("invalid pose drawn")):
            calls = self.run_display(ticks=ticks, supported=True)
        self.assertEqual(calls, [(i, addr) for i in range(1, 7) for addr in (40, 56)])
        with self.assertRaisesRegex(RuntimeError, "Elbow at 2970"):
            self.run_display(ticks=ticks)
        with self.assertRaisesRegex(ValueError, "torque"):
            self.run_display(torque=1, ticks=ticks, supported=True)

    def test_read_only(self):
        self.assertEqual(self.run_display(), [(i, addr) for i in range(1, 7) for addr in (40, 56)])
        with self.assertRaisesRegex(ValueError, "torque"):
            self.run_display(torque=1)
        with self.assertRaisesRegex(RuntimeError, "Stale"):
            self.run_display(stale=True)
