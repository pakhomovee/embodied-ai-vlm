import unittest

import numpy as np

from scripts.occlusion.fusion import edge_support, hide, linearize, refine
from scripts.occlusion.masks import contour, get
from scripts.occlusion.report import NEW
from scripts.phase4b.track import TRACK, keys, r, roles


class TestOcclusion(unittest.TestCase):
    def test_patch(self):
        im = np.full((150, 200, 3), 140, np.uint8)
        im[50:120, 50:130] = [4, 41, 9]
        self.assertGreater(
            contour(tuple(im[:, :, i] for i in range(3)), True, False)[0], 5000
        )
        self.assertIsNone(contour((im[:, :, 1],) * 3, True, False))

    def test_support(self):
        n = 6
        p = np.tile([8.0, 5.0, 159.0], (n, 1))
        A = r.rot(np.tile([0.31, 0.28, -0.43], (n, 1)))
        c = (np.zeros((n, 3)), np.tile(np.eye(3), (n, 1, 1)), 870.0, np.zeros((n, 16)))
        d, J = linearize(p, A, c)
        np.testing.assert_allclose(d, r.predict(p, A, c, 30), atol=1e-8)
        for j, h in enumerate(np.eye(6) * 1e-5):
            moved = linearize(p + h[:3], r.rot(h[3:] * 0.04) @ A, c)[0]
            np.testing.assert_allclose((moved - d) * 1e5, J[:, :, j], atol=2e-5)

    @unittest.skipUnless((NEW / "sort-8.npz").exists(), "local archive")
    def test_no_hidden_edges(self):
        cams, arms = r.cameras("sort", 8, "unified")
        raw = [get("sort", 8, c[0]) for c in cams]
        obs = [r.observation(c, a, "green") for c, a in zip(cams, raw, strict=True)]
        blocked = np.arange(len(raw[0])) % 13 < 3
        used = [hide(o, None, blocked) for o in obs]
        full = [
            None if not j else edge_support(c, raw[j], "green")
            for j, c in enumerate(cams)
        ]
        blank = [
            None
            if not j
            else edge_support(
                c,
                [
                    row if not blocked[i] else [True, None, None]
                    for i, row in enumerate(raw[j])
                ],
                "green",
            )
            for j, c in enumerate(cams)
        ]
        a = refine("sort", used, arms, edges=full)
        b = refine("sort", used, arms, edges=blank)
        for x, y in zip(a, b, strict=True):
            np.testing.assert_allclose(x, y, equal_nan=True)
        self.assertFalse((a[2][blocked] < 2).any())

    @unittest.skipUnless((NEW / "stack-99.npz").exists(), "local archive")
    def test_archive(self):
        count = 0
        for t, e in keys():
            with (
                np.load(NEW / f"{t}-{e}.npz") as raw,
                np.load(TRACK / f"{t}-{e}.npz") as old,
            ):
                for k in roles(t):
                    x = raw[k]
                    count += len(x)
                    self.assertEqual(len(x), len(old[k]))
                    m = x[:, 7] < 2
                    self.assertTrue(np.isfinite(x[m]).all())
                    self.assertTrue(raw[k + "_visible"][m].any(1).all())
                    self.assertTrue(
                        (raw[k + "_visible"][x[:, 7] == 0].sum(1) >= 2).all()
                    )
                    np.testing.assert_allclose(
                        np.linalg.norm(x[m, 3:7], axis=1), 1, atol=1e-6
                    )
                    self.assertGreaterEqual(
                        (x[m, 2] - 0.015 * abs(r.matrix(x[m, 3:7])[:, 2]).sum(1)).min(
                            initial=1
                        ),
                        -1e-6,
                    )
        self.assertEqual(count, 125752)
