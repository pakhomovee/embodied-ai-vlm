"""Small deterministic tests for simulated wrist adaptation. No GPU or robot."""

import importlib.util
import json
import tempfile
import unittest
from collections import deque
from pathlib import Path

import numpy as np
import torch

from scripts import mt01_wrist_rollout as rollout

if importlib.util.find_spec("safetensors"):
    from scripts import finetune_mt01_wrist as tuning
    from scripts import mt01_wrist_home as home


class Rollout(unittest.TestCase):
    def test_stack_trace_distinguishes_contact_and_close_intent(self):
        obs = {
            "center_offset_m": 0.015,
            "grasped": False,
            "released": True,
            "red_supported_by_green": False,
            "centered": False,
            "stable": True,
            "object_centers_m": {"red": [0.25, 0.02, 0.0145], "green": [0.25, 0.005, 0.0145]},
            "bottom_heights_m": {"red": 0.0003, "green": 0.0},
        }
        row = rollout.stack_sample(101, True, obs)
        self.assertTrue(row["close_intent"])
        self.assertFalse(row["grasped"])
        self.assertTrue(row["released"])
        self.assertEqual(row["red_bottom_mm"], 0.3)
        self.assertEqual(row["green_y_mm"], 5)
        self.assertEqual(row["offset_mm"], 15)

    def test_basis_changes_side_without_mirroring_pixels(self):
        pose = np.eye(4)
        pose[:3, 3] = 0.0, -0.0383, -0.068
        m = rollout.mounts(pose)
        self.assertAlmostEqual(m["alternate"][1, 3], 0.0383)
        self.assertGreater(m["bracket"][1, 3], 0.06)
        for t in m.values():
            self.assertAlmostEqual(np.linalg.det(t[:3, :3]), 1.0)

    def test_window(self):
        w = deque([3], maxlen=4)
        np.testing.assert_array_equal(rollout.history(w), [3, 3, 3, 3])
        w.extend([8, 13])
        np.testing.assert_array_equal(rollout.history(w), [3, 3, 8, 13])


@unittest.skipUnless(importlib.util.find_spec("safetensors"), "Requires scripts/h0 environment")
class Tuning(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_home_layouts(self):
        # The home board is 166 x 164 mm around (250, 2). A 29 mm block
        # needs 14.5 mm between its center and every tape edge.
        for seed in [*range(2456, 2464), *range(3000, 3018)]:
            for task in ("lift", "stack"):
                xy = home.placements(seed, task)
                self.assertEqual(xy, home.placements(seed, task))
                for x, y in xy.values():
                    self.assertLessEqual(abs(x - 250), 82 - 14.5)
                    self.assertLessEqual(abs(y - 2), 83 - 14.5)
                    self.assertTrue(x >= 236 or abs(y) >= 36)
                if task == "stack":
                    self.assertGreater(np.linalg.norm(np.subtract(xy["red"], xy["green"])), 55)
                else:
                    self.assertEqual(list(xy), ["red"])

    def test_episode_split_and_history(self):
        class Base:
            def images(self, x):
                return x.float()

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for i in [3, 4]:
                x = np.arange(6, dtype="uint8")[:, None] + i * 10
                np.savez(
                    root / f"lift-{i}.npz", front=x, wrist=x, bracket=x, state=np.ones((6, 7)), teacher=x
                )
            data, _ = tuning.encode(Base(), root, "bracket", 4)
            self.assertEqual(data["val"].sum(), 6)
            self.assertEqual(data["history"][6].tolist(), [6, 6, 6, 6])
            self.assertEqual(data["history"][8].tolist(), [6, 6, 7, 8])
            self.assertEqual(data["history"][11].tolist(), [8, 9, 10, 11])

    def test_corrections_split(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            extra = root / "extra"
            extra.mkdir()
            (root / "run.json").write_text(json.dumps({"camera_fit": 1}))
            (extra / "run.json").write_text(json.dumps({"camera_fit": 1, "correct": True}))
            (extra / "stack-15.npz").touch()
            with self.assertRaises(ValueError):
                tuning.episode_files(root, extra, 15)

    def test_adapter_only_uses_wrist(self):
        class Base(torch.nn.Module):
            def images(self, x):
                return x

            def decode(self, features, states, task):
                return features

        torch.manual_seed(11)
        a = tuning.WristAdapter()
        inf = tuning.Adapted(Base(), a)
        f = torch.randn(2, 4, 2, 108, 192)
        s = torch.zeros(2, 4, 1, 7)
        t = torch.tensor([0, 1])
        torch.testing.assert_close(inf(f, s, t), f)
        with torch.no_grad():
            a.bias.fill_(1)
        out = inf(f, s, t)
        torch.testing.assert_close(out[:, :, 0], f[:, :, 0])
        torch.testing.assert_close(out[:, :, 1], f[:, :, 1] + 1)
        with self.assertRaises(ValueError):
            inf(torch.zeros(1, 4, 3, 108, 192), s, t)


if __name__ == "__main__":
    unittest.main()
