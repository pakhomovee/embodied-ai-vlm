"""The contact report counts missed grips and uses fixed real timestamps."""

import unittest

import numpy as np

from scripts.report_physical_contacts import (
    annotation,
    camera_check,
    compare_hold,
    paired,
)


class ContactReportTest(unittest.TestCase):
    def test_annotations_match_the_recording_clock(self):
        ev = {
            "jaw_start": "3",
            "last_plateau_sample": "9",
            "end_censored": "0",
            "wrist_presence_fraction": ".75",
        }
        ann = annotation(ev, 12)
        self.assertEqual(ann, (2, 9, False))
        self.assertIsNone(annotation(dict(ev, wrist_presence_fraction=".749"), 12))
        self.assertIsNone(annotation(dict(ev, jaw_start=""), 12))
        with self.assertRaises(ValueError):
            annotation(ev, 8)
        m = np.zeros(12, bool)
        missed = compare_hold(m, ann)
        self.assertEqual(missed["overlap"], 0.0)
        self.assertEqual(missed["matched"], 0)
        self.assertIsNone(missed["release_frames"])
        m[1:8] = True
        scored = compare_hold(m, ann)
        self.assertAlmostEqual(scored["overlap"], 6 / 8)
        self.assertEqual(scored["onset_frames"], -1)
        self.assertEqual(scored["release_frames"], -1)
        self.assertEqual(scored["simulated_start"], 2)
        self.assertEqual(scored["simulated_end"], 8)
        clipped = compare_hold(m, (2, 9, True))
        self.assertIsNone(clipped["release_frames"])
        unseen = compare_hold(m, None)
        self.assertIsNone(unseen["overlap"])
        self.assertEqual(unseen["sustained"], 1)

    def test_short_transient_and_multiple_attempts(self):
        m = np.zeros(34, bool)
        m[:5] = True
        m[8:12] = True
        m[-3:] = True
        ann = (7, 20, False)
        transient = compare_hold(m, ann)
        self.assertEqual(transient["matched"], 0)
        m[14:20] = True
        hit = compare_hold(m, ann)
        self.assertEqual(hit["matched"], 1)
        self.assertEqual(hit["onset_frames"], 7)
        self.assertEqual(hit["release_frames"], 0)
        self.assertAlmostEqual(hit["overlap"], 10 / (13 + 5 + 3))

    def test_endpoint_cannot_disappear_when_simulated_pickup_fails(self):
        # 41 native camera frames for 40 actions, a 40 mm transfer after frame 20.
        xy = np.tile([90.0, 60.0, 1300.0, 34.0, 45.0, 0.8], (41, 1))
        xy[21:, 0] += 40.0
        xyz = np.tile([0.09, 0.06, 0.015], (40, 1))
        eye = np.array([0.0, 0.0, 700.0])
        ann = (10, 20, False)
        missed = camera_check(xyz, xy, eye, ann, True)
        self.assertEqual(missed["moving_samples"], 20)
        self.assertEqual(missed["motion_mm"], 40.0)
        self.assertEqual(missed["release_vector_mm"], 40.0)
        self.assertEqual(missed["final_mm"], 40.0)
        xyz[20:, 0] = 0.13
        hit = camera_check(xyz, xy, eye, ann, True)
        self.assertAlmostEqual(hit["motion_mm"], 0.0)
        self.assertAlmostEqual(hit["release_vector_mm"], 0.0)
        xy[-8:, 2] = 0.0
        self.assertIsNone(camera_check(xyz, xy, eye, ann, True)["final_mm"])
        with self.assertRaises(ValueError):
            camera_check(xyz, xy[1:], eye, ann, True)

    def test_paired_sort_hands_share_the_bootstrap_draw(self):
        rows = []
        for ep in (1, 2):
            for side in ("left", "right"):
                for profile in ("a", "b"):
                    rows.append(
                        {
                            "split": "val",
                            "task": "sort",
                            "episode": ep,
                            "side": side,
                            "profile": profile,
                            "overlap": 0.5
                            if profile == "a"
                            else float((side == "left") == (ep == 1)),
                            "onset_abs_frames": None
                            if ep == 1 and profile == "a"
                            else 0.0,
                        }
                    )
        summary = {r["measure"]: r for r in paired(rows, ("a", "b"), draws=256)}
        self.assertEqual(summary["overlap"]["paired_n"], 4)
        self.assertEqual(summary["overlap"]["lower95"], 0.0)
        self.assertEqual(summary["overlap"]["upper95"], 0.0)
        self.assertEqual(summary["onset_abs_frames"]["paired_n"], 2)
        self.assertEqual(summary["onset_abs_frames"]["episodes"], 1)
        with self.assertRaises(ValueError):
            list(paired(rows[:-1], ("a", "b")))


if __name__ == "__main__":
    unittest.main()
