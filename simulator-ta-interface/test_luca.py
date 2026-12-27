"""Offline TA file-loader checks with projected RGB cubes. No renderer or devices."""
import unittest

import cv2
import numpy as np

import run


class LucaInterfaceTest(unittest.TestCase):
    def setUp(self):
        self.loader = run.console.PolicyFileAdapter(run.LUCA_POLICY)

    def observation(self, name):
        task = run.console.TASKS[name]
        self.loader.reset(name)
        module = self.loader.module
        cfg = run.compose_run(name + "_env", ["setup=" + run.STATION])
        camera = module.CameraWorld(cfg).camera
        rgb = np.full((480, 640, 3), 130, np.uint8)
        positions = [(0.23, 0.12), (0.26, 0.19)] if name != "sort" else [(0.23, 0.26), (0.26, 0.34)]
        for (x, y), color in zip(positions, [(240, 0, 0), (0, 230, 0)]):
            corners = [[x + dx, y + dy, .03] for dx in (-.015, .015) for dy in (-.015, .015)]
            hull = cv2.convexHull(np.rint(camera.to_pixel(corners)).astype(np.int32))
            cv2.fillConvexPoly(rgb, hull, color)
            if name == "lift":
                break
        return dict(task=dict(prompt=task.prompt), images={"front": rgb},
                    state={side: np.array(q) for side, q in task.homes.items()})

    def test_degree_and_normalized_actions(self):
        for name in ("lift", "stack", "sort"):
            with self.subTest(task=name):
                obs = self.observation(name)
                sides = ("left_arm", "right_arm") if name == "sort" else ("right_arm",)
                home = np.concatenate([obs["state"][s] for s in sides])
                degrees = self.loader.get_action(obs)
                self.assertEqual(degrees.shape, home.shape)
                np.testing.assert_allclose(degrees, home, atol=6)
                expert = self.loader.policy.expert
                self.assertFalse(expert.world.privileged)
                self.loader.reset(name, normalized=True)
                scales = {s: np.array([1.2, 1.1, 1.05, 1.15, 1.8, 1]) for s in sides}
                if name == "sort":
                    scales["left_arm"][:5] *= .97
                self.loader.set_normalized_scales(scales)
                obs["state"] = {s: obs["state"][s] / scales[s] for s in reversed(sides)}
                action = self.loader.get_action(obs)
                np.testing.assert_allclose(action * np.concatenate([scales[s] for s in sides]),
                                           degrees, atol=1e-4)
                self.assertIsNot(self.loader.policy.expert, expert)

    def test_readiness(self):
        obs = self.observation("stack")
        obs["images"]["front"][:] = 0
        with self.assertRaisesRegex(LookupError, "red"):
            self.loader.get_action(obs)
        self.loader.reset("sort")
        with self.assertRaisesRegex(ValueError, "arm configuration"):
            self.loader.get_action(obs)


if __name__ == "__main__":
    unittest.main()
