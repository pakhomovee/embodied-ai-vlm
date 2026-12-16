"""The fixed pad changes torsional contact only on the left distal shape."""
import unittest

import numpy as np

from scripts.audit_ta_impact import box_hull_gap
from scripts.audit_ta_rotation import angle, green_mask, overlap
from scripts.replay_ta_fixed import replay_env
from scripts.report_ta_rotation import summarize
from so101.simulator import fingers


class RotationTests(unittest.TestCase):
    def test_signed_gap(self):
        vertices = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0], [0., 0, 1]])
        faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 2, 3]])
        for shift in (.75, 1., 1.25):
            gap = box_hull_gap(vertices + [shift, 0, 0], faces, np.ones(3))
            self.assertAlmostEqual(gap, shift - 1.)

    def test_silhouette_visibility(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        empty = green_mask(image)
        image[20:80, 5:55, 1] = 90
        solid = green_mask(image)
        self.assertEqual(solid.sum(), 3000)
        self.assertEqual(overlap(empty, solid), 0.)
        self.assertTrue(np.isnan(overlap(empty, empty)))
        self.assertEqual(overlap(solid, solid), 1.)
        self.assertEqual(angle(1.00001), 0.)
        self.assertEqual(angle(0), 90.)

    def test_same_reference_required(self):
        rows = [dict(episode=2, relative=0, frame=10, real_pixels=40, sim_pixels=0,
                     iou=0., tilt_deg=1., step_deg=2., travel_mm=3., model=m)
                for m in ("baseline", "patch")]
        sample = summarize(rows, 2)
        self.assertEqual(sample["patch_mismatch"], 1)
        self.assertEqual(sample["baseline_close_iou"], 0.)
        rows[1]["real_pixels"] = 0
        with self.assertRaises(ValueError):
            summarize(rows, 2)

    def test_patch_scope(self):
        for model in ("baseline", "patch"):
            env = replay_env("sort", 28, "ta_contact")
            try:
                fingers.configure(env, model)
                env.capture_images = False
                env.reset(seed=9000000)
                count = 0
                for side, links in env.jaws_by_arm.items():
                    self.assertEqual(len(env.drives[side].arm.get_active_joints()), 6)
                    for link in links:
                        for shape in link.get_collision_shapes():
                            self.assertAlmostEqual(shape.rest_offset, 0)
                            self.assertAlmostEqual(shape.contact_offset, .01)
                            if shape.patch_radius:
                                count += 1
                                self.assertEqual(side, "left")
                                self.assertEqual(link.name, "gripper_link")
                                self.assertAlmostEqual(shape.patch_radius, .003)
                                self.assertAlmostEqual(shape.min_patch_radius, .001)
                                vertices = shape.vertices * shape.scale
                                world = shape.local_pose.to_transformation_matrix()
                                local = vertices @ world[:3, :3].T + world[:3, 3]
                                self.assertLess(local[:, 2].min(), -.09)
                                self.assertLessEqual(local[:, 2].max(), -.038)
                            else:
                                self.assertEqual(shape.min_patch_radius, 0.)
                self.assertEqual(count, int(model == "patch"))
            finally:
                env.close()
