"""Exercise the camera-only launcher on projected images of the supplied sheet."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from console.mt06_b import stationary as s


def fixtures(root, setup):
    camera = s.Front(setup, "lift")
    w, h = camera.size
    uv = np.indices((h, w))[::-1].reshape(2, -1).T
    pose = camera.prior.copy()
    pose[:3] += [3, -5, 2]
    xy = s.c.intersect(camera.rays(uv), pose)
    x, y = np.abs(xy - [250, 121]).T
    tape = (x < 100) & (y < 101) & ((x > 82) | (y > 83))
    files = [root / "empty.png"]
    cv2.imwrite(str(files[0]), np.where(tape.reshape(h, w), 25, 210).astype("uint8"))
    raw = subprocess.check_output(
        ["pdftoppm", "-singlefile", "-gray", "-r", "127", str(s.HERE / "target.pdf")]
    )
    pdf = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    for i, offset in enumerate(([5, -3], [-3, 2])):
        pixels = (xy - [250, 121] - offset) * [5 / 0.96, -5 / 0.96] + [742.5, 525]
        frame = cv2.remap(
            pdf,
            pixels.reshape(h, w, 2).astype("float32"),
            None,
            cv2.INTER_LINEAR,
            borderValue=195,
        )
        files.append(root / f"board{i}.png")
        cv2.imwrite(str(files[-1]), cv2.GaussianBlur(frame, (5, 5), 0.75))
    return files


class StationaryTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("pdftoppm"), "Requires Poppler to render the PDF")
    def test_both_modes(self):
        for setup in ("home", "ta"):
            with self.subTest(setup=setup), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                frames = fixtures(root, setup)
                result = subprocess.run(
                    [
                        str(s.HERE / "calibrate.sh"),
                        "--setup",
                        setup,
                        "--images",
                        *map(str, frames),
                        "--no-preview",
                        "--bar-mm",
                        "96",
                        "--out",
                        tmp,
                    ],
                    env={**os.environ, "SO101_PYTHON": sys.executable},
                    capture_output=True,
                    check=False,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("Finished 2 fit(s)", result.stdout)
                files = list(root.glob("*-*/board-*/*calibration.json"))
                self.assertEqual(len(files), 2)
                for file in files:
                    data = json.loads(file.read_text())
                    self.assertLess(data["checker_fit"]["p95_mm"], 1.0)
                    self.assertAlmostEqual(data["checker_fit"]["square_mm"], 21.12)
                    if setup == "home":
                        np.testing.assert_allclose(
                            data["delta_from_saved_mm"], [3, -5, 2], atol=6
                        )


if __name__ == "__main__":
    unittest.main()
