import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from scripts import home_cpu_lift as cpu


class CpuLiftTest(unittest.TestCase):
    def test_far_edge_stack_readiness(self):
        policy = cpu.DummyPolicy(cpu.DummyPolicyConfig("single_arm"))
        policy.camera_center = np.array([262.0, 196.0, 502.0])
        policy.limits = np.array(
            [
                [-100.74, -101.34, -103.56, -95.74, -158.0],
                [119.26, 98.66, 90.44, 94.26, 163.0],
            ]
        )
        q = np.array([9.13, -92.07, 85.18, 67.04, 7.60, 22.64])
        with patch.object(
            cpu,
            "cube_pose",
            side_effect=[(0.93, 296.1, 39.0, 0.0), (0.94, 296.9, -55.2, 2.0)],
        ):
            policy.initialize(None, q, stack=True)
        hover = next(goal for name, goal in policy.plan if name == "hover")
        self.assertAlmostEqual(hover[1:4].sum(), 90.0, delta=0.35)
        np.testing.assert_allclose(
            cpu.tool_pose(np.r_[hover[:5], 17.0])[0], [296.9, -55.2, 47.5], atol=0.4
        )

    def test_stack_releases_level_at_measured_hover_then_withdraws(self):
        image = np.zeros((480, 640, 3), np.uint8)
        camera = np.array([262.0, 196.0, 502.0])
        for xy, color in [
            ([250.0, 45.0], (180, 20, 20)),
            ([250.0, -45.0], (20, 180, 20)),
        ]:
            corners = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]]) * 14.5 + xy
            outlines = np.vstack(
                [
                    camera[:2]
                    + (corners - camera[:2]) * (15 - camera[2]) / (z - camera[2])
                    for z in (0, 29)
                ]
            )
            world = np.c_[outlines, np.full(8, 15.0)] + cpu.front.HOME_ORIGIN
            uv = cpu.calibration.project(world, cpu.calibration.reference_pose("single"))
            cv.fillConvexPoly(image, cv.convexHull(uv.round().astype(np.int32)), color)
        policy = cpu.DummyPolicy(cpu.DummyPolicyConfig("single_arm"))
        policy.camera_center = camera
        policy.limits = np.array(
            [[-101, -101, -103, -95, -158], [119, 99, 90, 94, 163]]
        )
        q = np.array([8.72, -92.23, 85.21, 67.30, 7.87, 22.37])
        release_pose = None
        for tick in range(900):
            before = policy.plan[policy.phase][0] if policy.plan else None
            with patch.object(cpu.time, "monotonic", return_value=tick / 26):
                try:
                    goal = policy.get_action(
                        dict(
                            prompt=cpu.STACK_PROMPT,
                            images=dict(front=image),
                            state=dict(right_arm=q),
                        )
                    )
                except cpu.HoldComplete:
                    break
            if before == "hover" and policy.plan[policy.phase][0] == "release":
                wrist = cpu.gripper(q)
                center = wrist[:3, :3] @ policy.local_center + wrist[:3, 3]
                axes = wrist[:3, :3] @ policy.local_axes
                gap = center[2] - 14.5 * abs(axes[2]).sum() - 29.0
                self.assertTrue(3.0 <= gap <= 4.0, gap)
                self.assertGreaterEqual(axes[2, 2], np.cos(np.deg2rad(2)))
                np.testing.assert_allclose(center[:2], [250.0, -45.0], atol=3.0)
                release_pose = q.copy()
            q += 0.65 * (goal - q)
            q[5] = max(17.0, q[5])
        else:
            self.fail("Stack did not finish")
        self.assertIsNotNone(release_pose)
        self.assertEqual(policy.plan[policy.phase][0], "withdraw")
        self.assertGreater(q[5], 42.0)
        self.assertGreater(
            cpu.tool_pose(q)[0][2], cpu.tool_pose(release_pose)[0][2] + 30.0
        )

    def test_streams_past_logged_elbow_lag(self):
        # Last measured and requested poses at the intermediate departure timeout.
        goal = np.array([8.3, -91.4, 73.1, 67.8, 7.6, 22.7])
        measured = np.array([8.2, -91.8, 75.7, 67.9, 7.6, 22.7])
        previous = goal.copy()
        previous[2] += 5.3
        following = goal + [0.0, 5.0, -7.0, 0.0, 0.0, 0.0]
        p = cpu.DummyPolicy(cpu.DummyPolicyConfig("single_arm"))
        p.plan = [
            ("demonstrated departure", g) for g in [goal, following, following.copy()]
        ]
        p.command = previous
        p.departure_end = 2
        p.last_tick = 0.0
        p.upward_lead = {}
        for tick in range(1, 5):
            with patch.object(cpu.time, "monotonic", return_value=tick * 0.04):
                command = p.get_action(
                    dict(prompt="lift the cube", state=dict(right_arm=measured))
                )
        self.assertLess(command[2], goal[2])
        self.assertGreater(command[1], goal[1])

    def test_departure_clearance_with_recorded_settling_errors(self):
        # Both December 17 runs settled 2.12 degrees short at the elbow.
        offsets = np.array([9.258372, -1.342384, -6.560022, -0.735716, 0, 0])
        for start, pan, error in [
            (
                [-0.395604, -90.46154, 92.08791, 68.83517, 8.30769, 22.71035],
                6,
                [-0.373626, -0.173624, 2.124172, -0.099998, 0, 0],
            ),
            (
                [-1.186813, -90.54945, 91.91209, 68.39561, 8.21978, 22.78481],
                -8,
                [0.615385, -0.173622, 2.124176, -0.012093, 0.087913, 0],
            ),
        ]:
            q = np.array(start) + offsets
            nominal = q + [pan, 61.8, -50.3, 0.1, 0, 0]
            cube = cpu.tool_pose(nominal)[0][:2]
            policy = cpu.DummyPolicy(cpu.DummyPolicyConfig("single_arm"))
            policy.camera_center = np.array([262.0, 196.0, 502.0])
            policy.limits = (
                np.array([[-110, -100, -97, -95, -158], [110, 100, 97, 95, 163]])
                + offsets[:5]
            )
            with patch.object(cpu, "cube_pose", return_value=(1, *cube, 0)):
                policy.initialize(None, q)
            index = policy.departure_end
            np.testing.assert_allclose(policy.plan[index][1], nominal)
            policy.phase = index
            policy.command = nominal.copy()
            measured = nominal + error
            self.assertLess(cpu.tool_pose(measured)[0][2], 65.0)
            for tick in range(120):
                with patch.object(cpu.time, "monotonic", return_value=tick * 0.039):
                    target = policy.get_action(
                        dict(prompt="lift the cube", state=dict(right_arm=measured))
                    )
                if policy.phase != index:
                    break
                # Initially stuck, then respond with the same steady-state bias.
                if tick >= 20:
                    measured += 0.35 * (target + error - measured)
            self.assertGreater(tick, 20)
            self.assertEqual(policy.plan[policy.phase][0], "above")
            self.assertGreaterEqual(cpu.tool_pose(measured)[0][2], 65.0)

    def test_rotated_cube_through_release(self):
        image = np.zeros((480, 640, 3), np.uint8)
        center = np.array([258.0, -29.0])
        camera = np.array([262.0, 196.0, 502.0])
        angle = np.deg2rad(28.0)
        rotation = np.array(
            [[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]
        )
        corners = (
            np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]]) @ rotation * 14.5 + center
        )
        outline = np.vstack(
            [
                camera[:2] + (corners - camera[:2]) * (15 - camera[2]) / (z - camera[2])
                for z in (0, 29)
            ]
        )
        world = np.c_[outline, np.full(8, 15.0)] + cpu.front.HOME_ORIGIN
        pixels = cpu.calibration.project(world, cpu.calibration.reference_pose("single"))
        cv.fillConvexPoly(
            image, cv.convexHull(pixels.round().astype(np.int32)), (200, 20, 20)
        )
        with self.assertRaises(ValueError):
            cpu.cube_pose(np.zeros_like(image), camera)
        _, x, y, yaw = cpu.cube_pose(image, camera)
        np.testing.assert_allclose([x, y], center, atol=2)
        self.assertLess(abs((yaw - 28 + 45) % 90 - 45), 4)
        policy = cpu.DummyPolicy(cpu.DummyPolicyConfig("single_arm"))
        policy.camera_center = camera
        policy.limits = np.array(
            [[-101, -101, -103, -95, -158], [119, 99, 90, 94, 163]]
        )
        q = np.array([8.72, -92.23, 85.21, 67.30, 7.87, 22.37])
        hold = []
        for tick in range(600):
            if policy.plan and policy.plan[policy.phase][0] == "hold":
                hold.append(tick / 30)
            with patch.object(cpu.time, "monotonic", return_value=tick / 30):
                try:
                    q = policy.get_action(
                        dict(
                            prompt="lift the cube",
                            images=dict(front=image),
                            state=dict(right_arm=q),
                        )
                    )
                    # A cube stops the physical jaw before the squeeze target.
                    q[5] = max(q[5], 17.4)
                except cpu.HoldComplete:
                    break
        else:
            self.fail("Did not complete release")
        previous = np.array([8.72, -92.23, 85.21, 67.30, 7.87, 22.37])
        stroke = np.array(
            [g for name, g in policy.plan if name == "demonstrated departure"]
        )
        np.testing.assert_allclose(
            stroke[:, 1:4] - previous[1:4], cpu.DEMO_STROKE[:, 1:4]
        )
        self.assertGreaterEqual(cpu.tool_pose(stroke[-1])[0][2], 65)
        np.testing.assert_allclose(stroke[:, 5], previous[5])
        for name, goal in policy.plan:
            if name in ("grip", "lift", "hold"):
                self.assertEqual(goal[5], 10)
        lift = [goal for name, goal in policy.plan if name == "lift"]
        lifted = cpu.tool_pose(np.r_[lift[-1][:5], 17.0])[0]
        self.assertAlmostEqual(lifted[2], 135.0, delta=0.5)
        self.assertEqual(policy.plan[-1][1][5], 46.0)
        self.assertGreaterEqual(hold[-1] - hold[0], 3.0)
        self.assertGreater(q[5], 42.0)
