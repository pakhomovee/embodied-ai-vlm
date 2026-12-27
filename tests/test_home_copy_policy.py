"""Home Copy task and controller, entirely offline. SAPIEN requires a Vulkan device."""
import unittest

import numpy as np
import sapien

from scripts.evaluate_home_copy import episode
from scripts.home_copy_plan import plan
from so101.policy.scripted.home_copy import FOLD, READ_TALL, HomeCopyPolicy, home_kinematics
from so101.policy.scripted.home_vision import CUBE, SPOT, Phone, Seen, Wrist
from so101.simulator.home_copy import REFINED
from so101.simulator.home_copy_task import COLOURS, HomeCopyTask, layout, solid_contacts


def put(task, i, xy, level, yaw=0.0):
    cube = task.sim.cubes[i]
    cube.pose = sapien.Pose([*xy, (level + .5) * CUBE], [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    body = cube.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
    body.linear_velocity = body.angular_velocity = np.zeros(3)


def build(task, order):
    """Stack loose cubes of the given colours at the copy site."""
    used = []
    for level, colour in enumerate(order):
        i = next(i for i in range(8) if task.colours[i] == colour and i not in used)
        used.append(i)
        put(task, i, SPOT, level)
    return used


class HomeCopyPolicyTests(unittest.TestCase):
    def test_layout(self):
        for seed in range(20):
            blocks, yaws, pole = layout(seed, 6)
            self.assertEqual(len(blocks), 14)
            self.assertEqual(sorted(b[0] for b in blocks[:8]), sorted(2 * COLOURS))
            self.assertLessEqual(max(pole.count(c) for c in COLOURS), 2)
        self.assertEqual(layout(3, 4)[0], layout(3, 4)[0])

    def test_kinematics_match_the_simulated_arm(self):
        task = HomeCopyTask(0, 1, visuals=False)
        kin = home_kinematics(task.sim)
        tool = next(l for l in task.sim.arm.links if l.name == "gripper_frame_link")
        for q in ([0, -40, 40, 60, 90, 20], [30, 10, -20, 70, -90, 20]):
            task.sim.place_arm(q)
            np.testing.assert_allclose(kin.fk(task.sim.state[:5]).p, tool.entity_pose.p, atol=1e-5)

    def test_newest_arm_calibration_is_the_default(self):
        task = HomeCopyTask(0, 1, visuals=False)
        self.assertIs(task.sim.cfg, REFINED)
        self.assertIsNotNone(task.sim.servo)

    def test_success_needs_the_order_and_rest(self):
        task = HomeCopyTask(1, 4, visuals=False)
        still = np.r_[85, FOLD[1:], 30]   # clear of the copy site
        task.sim.place_arm(still)
        build(task, task.target[::-1])
        for _ in range(30):
            _, info = task.step(still)
        self.assertNotEqual(task.reason, "success")
        task = HomeCopyTask(1, 4, visuals=False)
        task.sim.place_arm(still)
        build(task, task.target)
        for _ in range(30):
            if not task.reason:
                _, info = task.step(still)
        self.assertEqual(task.reason, "success")
        self.assertEqual(info["stack"], task.target)

    def test_reads_the_reference(self):
        for seed, levels in ((0, 6), (1, 4), (5, 5), (7, 2)):
            task = HomeCopyTask(seed, levels)
            task.sim.place_arm(np.r_[READ_TALL, 47])
            task.sim.step(ticks=60)
            report = Wrist(home_kinematics(task.sim), task.sim.wrist_mount).read(task.sim.render("wrist"), task.sim.state[:5])
            self.assertEqual(report, {"columns": [task.target], "uncertain": False})
            self.assertEqual(len(plan(report, COLOURS)), levels)

    def test_locates_cubes_and_the_top_of_the_copy(self):
        task = HomeCopyTask(6, 4)   # its two top cubes share a colour
        self.assertEqual(task.target[2], task.target[3])
        phone = Phone()
        task.sim.place_arm(np.r_[85, FOLD[1:], 30])
        task.sim.step(ticks=30)
        seen = phone.loose(task.observe()["phone"])
        self.assertEqual(len(seen), 8)
        for cube in seen:
            error = min(np.linalg.norm(task.sim.cubes[i].pose.p[:2] - cube.xy)
                        for i in range(8) if task.colours[i] == cube.colour)
            self.assertLess(error, .0015)
        stack = []
        for level in range(3):   # look after each cube, as the higher ones hide the lower
            build(task, task.target[:level + 1])
            task.sim.step(ticks=30)
            image = task.observe()["phone"]
            stack.append(phone.on_copy(image, task.target[level], level, stack))
        self.assertLess(np.linalg.norm(stack[2].xy - SPOT), .002)
        self.assertIsNone(phone.on_copy(image, task.target[3], 3, stack))   # not there yet

    def test_policy_never_receives_the_reference(self):
        task = HomeCopyTask(0, 4)
        observation = task.observe()
        self.assertEqual(set(observation), {"state", "t"})
        self.assertEqual(observation["phone"][355, 730].max(), 0)
        with self.assertRaises(KeyError):
            observation["overview"]
        self.assertEqual(HomeCopyPolicy(home_kinematics(task.sim)).act(observation).shape, (6,))

    def test_scenes_are_built_without_contact_manifolds(self):
        before = sapien.physx.get_scene_config().enable_pcm
        with solid_contacts():
            self.assertFalse(sapien.physx.get_scene_config().enable_pcm)
        self.assertEqual(sapien.physx.get_scene_config().enable_pcm, before)

    def test_turning_a_cube_stays_clear_of_the_reference(self):
        task = HomeCopyTask(0, 1, visuals=False)
        policy = HomeCopyPolicy(home_kinematics(task.sim))
        policy.q = FOLD
        for y in (-.095, .095):
            cube = Seen("green", np.array([.255, y]), 0.0, 1.0)
            turn = policy.plan_turn(cube, SPOT, 5 * CUBE, 5, [])
            self.assertIsNotNone(turn)
            side = [np.sign(y) * policy.kin.grasp_center(q)[1] for q in turn["carry"]]
            self.assertGreater(min(side), min(side[0], side[-1]) - .01)

    def test_copies_a_tower(self):
        row = episode(1, 3)
        self.assertTrue(row["success"], row)


if __name__ == "__main__":
    unittest.main()
