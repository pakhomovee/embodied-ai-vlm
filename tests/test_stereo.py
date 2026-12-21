import unittest

import numpy as np

from scripts.stereo.report import segments
from scripts.stereo.solver import boundary, r, sequence


class TestStereo(unittest.TestCase):
    def test_projected_edge_jacobian(self):
        p = np.array([[4.0, 7.0, 130.0]])
        R = r.rot(np.array([[0.4, 0.15, 0.25]]))
        c = (np.zeros_like(p), np.eye(3)[None], 490.0)
        uv = np.array([[[61.0, 12.0], [20.0, -45.0], [-23.0, 105.0]]])
        d, J = boundary(p, R, c, uv)
        for k, step in enumerate(np.eye(6) * 1e-5):
            d1, _ = boundary(p + step[:3], r.rot(0.04 * step[3:]) @ R, c, uv)
            np.testing.assert_allclose((d1 - d) / 1e-5, J[:, :, k], atol=1e-5)

    def test_missing_contour_cannot_support_edges(self):
        poly = [[10, 10], [100, 10], [100, 100], [10, 100]]
        assert not list(segments(poly, [], 3))
        assert list(segments(poly, poly, 3))

    def test_rotation_path_respects_symmetry(self):
        poses = r.rot(np.array([[0, 0, t] for t in (0, 0, 0.4, np.pi / 2)]))
        zeros = np.zeros((4, 3))
        result = sequence(
            np.array([2, 3]), np.array([0.0, 2.0, 0.0, 1.0]), zeros, poses, zeros, 2
        )
        assert result.tolist() == [0, 3]
