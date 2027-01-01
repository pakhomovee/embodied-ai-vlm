"""Home Wall task, perception and repair controller, entirely offline. SAPIEN requires a Vulkan device."""
import unittest

import numpy as np
import sapien

from scripts.evaluate_home_wall import episode
from so101.policy.scripted.home_copy import FOLD, READ_TALL, home_kinematics
from so101.policy.scripted.home_vision import CUBE, SPOT, Seen
from so101.policy.scripted.home_wall import PITCH, HomeWallPolicy, QuickArm, hand
from so101.policy.scripted.home_wall_vision import WallPhone, WallWrist, label_image
from so101.policy.scripted.kinematics import grasp_frame
from so101.simulator.home_copy_task import COLOURS
from so101.simulator.home_wall_task import EDGE, HomeWallTask, layout

AWAY = np.r_[85, FOLD[1:], 30]   # clear of the copy


def put(task, i, xy, level, yaw=0.0):
    cube = task.sim.cubes[i]
    cube.pose = sapien.Pose([*xy, (level + .5) * EDGE / 1000], [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    body = task._body(i)
    body.linear_velocity = body.angular_velocity = np.zeros(3)


def build(task, pitch=EDGE / 1000, skip=()):
    """Place loose cubes as the wanted wall, except the (column, level) in ``skip``."""
    used, piles, n = [], [], len(task.target)
    for c, pile in enumerate(task.target):
        piles.append([])
        for level, colour in enumerate(pile):
            if (c, level) in skip:
                continue
            i = next(i for i in range(8) if task.colours[i] == colour and i not in used)
            used.append(i)
            put(task, i, SPOT + [0, ((n - 1) / 2 - c) * pitch], level)
            piles[-1].append(i)
    return piles


def hold_still(task, steps=30):
    for _ in range(steps):
        if not task.reason:
            _, info = task.step(AWAY)
    return info


class HomeWallTests(unittest.TestCase):
    def test_walls_use_sixteen_cubes_at_most(self):
        for seed in range(200):
            blocks, _, target = layout(seed)
            self.assertIn(len(target), (2, 3, 4))
            self.assertTrue(all(1 <= len(p) <= 4 for p in target))
            self.assertLessEqual(len(blocks), 16)
            self.assertEqual(sorted(b[0] for b in blocks[:8]), sorted(2 * COLOURS))
            flat = sum(target, [])
            self.assertLessEqual(max(map(flat.count, COLOURS)), 2)

    def test_only_a_tidy_wall_counts(self):
        task = HomeWallTask(5, visuals=False)
        task.sim.place_arm(AWAY)
        build(task)
        hold_still(task)
        self.assertEqual(task.reason, "success")
        for xy, yaw in ((np.array([.009, 0]), 0.0), (np.zeros(2), np.radians(14))):   # off the cube below, turned
            task = HomeWallTask(5, visuals=False)
            task.sim.place_arm(AWAY)
            i = build(task, pitch=.031)[-1][-1]
            pose = task.sim.cubes[i].pose
            put(task, i, pose.p[:2] + xy, len(task.target[-1]) - 1, yaw)
            hold_still(task)
            self.assertIsNone(task.reason)
        task = HomeWallTask(5, visuals=False)
        task.sim.place_arm(AWAY)
        build(task, pitch=.036)   # wide gaps
        hold_still(task)
        self.assertIsNone(task.reason)

    def test_disturbances_happen_once(self):
        for kind in ("nudge", "knock"):
            task = HomeWallTask(5, disturb=kind, visuals=False)
            task.sim.place_arm(AWAY)
            build(task, skip={(len(task.target) - 1, len(task.target[-1]) - 1)})
            hold_still(task, 40)
            self.assertEqual(task.disturbed["kind"], kind)
            self.assertIsNone(task.reason)

    def test_reads_walls(self):
        for seed in range(6):
            task = HomeWallTask(seed)
            task.sim.place_arm(np.r_[-22, READ_TALL[1:], 47])
            task.sim.step(ticks=60)
            report = WallWrist(home_kinematics(task.sim), task.sim.wrist_mount).read_wall(
                task.sim.render("wrist"), task.sim.state[:5])
            self.assertFalse(report["uncertain"])
            self.assertEqual(report["columns"], task.target)

    def test_overhead_view_measures_crooked_and_fallen_cubes(self):
        task = HomeWallTask(1)   # leaves two cubes over
        task.sim.place_arm(AWAY)
        piles = build(task, pitch=PITCH)
        crooked, fallen = piles[-1][-1], next(i for i in range(8) if i not in sum(piles, []))
        level = len(piles[-1]) - 1
        xy = task.sim.cubes[crooked].pose.p[:2] + [.006, 0]
        put(task, crooked, xy, level, np.radians(15))
        put(task, fallen, [.192, .01], 0, .4)   # right in front of the wall
        task.sim.step(ticks=60)
        n, labels, phone = len(piles), label_image(task.observe()["phone"]), WallPhone()
        seen = phone.follow(labels, [[Seen(task.colours[i], SPOT + [0, ((n - 1) / 2 - c) * PITCH], 0., 1.) for i in p]
                                     for c, p in enumerate(piles)])
        self.assertEqual([len(p) for p in seen], [len(p) for p in piles])
        self.assertLess(np.linalg.norm(seen[-1][-1].xy - xy), .0015)
        self.assertAlmostEqual(np.degrees(seen[-1][-1].yaw), 15, delta=3)
        loose = phone.scattered(labels, seen)
        self.assertTrue(any(c.colour == task.colours[fallen] and np.linalg.norm(c.xy - [.192, .01]) < .002 for c in loose))

    def test_a_missing_cube_is_noticed(self):
        task = HomeWallTask(5)
        task.sim.place_arm(AWAY)
        last = len(task.target) - 1, len(task.target[-1]) - 1
        build(task, pitch=PITCH, skip={last})
        task.sim.step(ticks=60)
        n = len(task.target)
        seen = WallPhone().follow(label_image(task.observe()["phone"]),
                                  [[Seen(c, SPOT + [0, ((n - 1) / 2 - i) * PITCH], 0., 1.) for c in p]
                                   for i, p in enumerate(task.target)])
        self.assertEqual(len(seen[-1]), last[1])

    def test_quick_arm_is_the_same_arm(self):
        slow = home_kinematics(HomeWallTask(0, visuals=False).sim)
        quick = QuickArm(slow)
        joints = np.random.default_rng(0).uniform(slow.limits[:, 0], slow.limits[:, 1], (50, 5))
        rotations, grasps = quick.poses(joints)
        for q, rotation, grasp in zip(joints, rotations, grasps):
            np.testing.assert_allclose(quick._matrix(q), slow._matrix(q), atol=1e-12)
            np.testing.assert_allclose(rotation, slow._matrix(q)[:3, :3], atol=1e-12)
            np.testing.assert_allclose(grasp, slow.grasp_center(q), atol=1e-12)

    def test_hand_outline_covers_the_gripper(self):
        """Every corner of the fingers' collision meshes has a point of the planner's outline close by."""
        task = HomeWallTask(0, visuals=False)
        kin, q = home_kinematics(task.sim), np.array([0, -20, 25, 85, 0.])
        for percent in (16, 32, 60, 85):
            task.sim.place_arm(np.r_[q, percent])
            rotation, grasp, outline = kin._matrix(q)[:3, :3], kin.grasp_center(q), 1000 * hand(percent)
            for link in task.sim.arm.links:
                if link.name not in ("gripper_link", "moving_jaw_so101_v1_link"):
                    continue
                for shape in link.collision_shapes:
                    frame = (link.entity_pose * shape.local_pose).to_transformation_matrix()
                    points = (np.asarray(shape.vertices) * np.asarray(shape.scale)) @ frame[:3, :3].T + frame[:3, 3]
                    points = 1000 * (points - grasp) @ rotation
                    for p in points[points[:, 2] > -55]:   # the part that gets between cubes
                        self.assertLess(np.min(np.linalg.norm(outline - p, axis=1)), 9.0)

    def test_planner_keeps_off_known_cubes(self):
        task = HomeWallTask(0, visuals=False)
        policy = HomeWallPolicy(home_kinematics(task.sim))
        cube = [(np.array(SPOT), 0.0, 0)]
        inside = policy.kin.ik(grasp_frame([*SPOT, CUBE / 2], np.pi), np.array([0, 0, 0, 60, 0.]))
        self.assertFalse(policy.clear([inside], 16, [(SPOT - [.03, 0], 0.0, 0)]))
        self.assertTrue(policy.clear([np.r_[85, FOLD[1:]]], 16, cube))

    def test_builds_and_repairs(self):
        for seed, kind in ((3, "none"), (47, "nudge"), (74, "knock")):
            result = episode(seed, disturb=kind)
            self.assertTrue(result["success"], result)
            self.assertEqual(result["read"], result["target"])
            self.assertEqual(result["disturbed"] is not None, kind != "none")


if __name__ == "__main__":
    unittest.main()
