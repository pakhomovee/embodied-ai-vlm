import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.flight import Flight
from scripts.render_flight import pose, resample
from scripts.view_ta import Camera
from so101.config import compose_run


class FlightTests(unittest.TestCase):
    def test_roundtrip(self):
        camera = Camera(compose_run("sort_env").operator_view, overview=True)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "take.jsonl"
            flight = Flight(path, {"task": "sort"})
            with patch("scripts.flight.time.monotonic", side_effect=[10, 11]):
                flight.begin(camera)
                camera.move("w")
                flight.sample(camera, 10.5)
                flight.finish(camera)
            header, *rows = map(json.loads, path.read_text().splitlines())
            self.assertEqual(header["scene"], {"task": "sort"})
            track = resample(rows, 24, 0)
            self.assertEqual(len(track), 24)
            np.testing.assert_allclose(pose(track[12]).to_transformation_matrix(),
                                       camera.pose().to_transformation_matrix(), atol=1e-6)
            with self.assertRaises(FileExistsError):
                flight.begin(camera)

    def test_wrap_and_hold(self):
        rows = [[0, 0, 0, 1, 3.1, 0], [1, 0, 0, 1, -3.1, 0]]
        track = resample(rows, 24, 0.075)
        self.assertAlmostEqual(track[12, 3], np.pi)
        np.testing.assert_allclose(track[:, 2], 1)
