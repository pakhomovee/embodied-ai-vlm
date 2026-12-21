import importlib.util
import json
import unittest

import cv2
import numpy as np

from scripts import replay_ta_fixed as replay
from scripts.reconstruct_station import ROOT, STATIONS
from scripts.validate_station_scan import fit_similarity
from scripts.verify_ta_cameras import target
from so101.config import compose_run
from so101.simulator.setup import station_from


class WalkthroughTests(unittest.TestCase):
    def test_metric_similarity_recovers_camera_frame(self):
        points = np.array([[0, 0, 1.0], [0.2, 0.3, 0.1], [0.7, 0, 2.0], [0, 2.0, 0.5]])
        r = cv2.Rodrigues(np.array([0.3, -0.4, 0.2]))[0]
        t = np.array([0.5, 0.9, 0.1])
        scale, rotation, shift = fit_similarity(points, 1.4 * points @ r.T + t)
        np.testing.assert_allclose(scale, 1.4)
        np.testing.assert_allclose(rotation, r)
        np.testing.assert_allclose(shift, t)

    def test_walkthrough_assets_and_contact_parent(self):
        for profile in replay.WALKTHROUGHS:
            self.assertEqual(replay.cases(profile), replay.cases("ta_contact"))
            for task in replay.ENVS:
                cfg = compose_run(task + "_env", [f"setup={profile}"])
                baseline = compose_run(task + "_env", ["setup=ta_contact"])
                self.assertEqual(cfg.setup.arm, baseline.setup.arm)
                station = station_from(cfg.setup)
                path = ROOT / station.layout.table_asset
                self.assertTrue(path.is_file())
                # A one-channel PNG is sampled as red by Vulkan.
                self.assertEqual(
                    cv2.imread(
                        str(path.with_suffix(".png")), cv2.IMREAD_UNCHANGED
                    ).shape,
                    (960, 1920, 3),
                )
                self.assertTrue((ROOT / station.cameras.wrist_board_texture).is_file())
                for filename in (
                    "whole-scan.obj",
                    "surroundings.obj",
                    "scan-color.jpg",
                ):
                    self.assertTrue(path.with_name(filename).is_file())

    def test_texture_and_geometry_fits_exclude_reserved_phone_frames(self):
        annotations = ROOT / "configs/reconstruction"
        table = json.loads((annotations / "table_landmarks.json").read_text())
        board = json.loads((annotations / "held_out_landmarks.json").read_text())
        cube = json.loads((annotations / "cube_faces.json").read_text())
        for name, run in STATIONS.items():
            first, last = run["holdout_seconds"]
            frames = [v["frame"] for v in table[name]]
            frames.extend(map(int, board[name]["board_fit"]))
            for material in cube[name].values():
                frames.extend(frame for frame, _ in material["views"])
            self.assertTrue(all(not first <= frame / 30 < last for frame in frames))
            self.assertTrue(
                all(first <= int(frame) / 30 < last for frame in board[name]["views"])
            )

    @unittest.skipUnless(
        importlib.util.find_spec("duckdb")
        and (ROOT / "dataset/lerobot-v3/real/sort/data").is_dir(),
        "requires the local Sort archive and duckdb",
    )
    def test_green_face_visible_during_recorded_transport(self):
        for profile in replay.WALKTHROUGHS:
            with self.subTest(profile=profile):
                env = replay.replay_env("sort", 28, profile)
                try:
                    row = replay.cases(profile)["sort", 28]
                    path, requests = replay.initialize(env, row)
                    steps = replay.replay_frames(
                        env, path, requests, stop_at_terminal=False
                    )
                    for _ in range(360):
                        next(steps)
                    bgr = env.world.images(dual_arm=True)["left_wrist"][:, :, ::-1]
                    *_, area = target(bgr, green=True, front=False)
                    self.assertGreater(area, 1200)
                finally:
                    env.close()
