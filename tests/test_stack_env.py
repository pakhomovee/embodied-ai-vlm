import unittest

import numpy as np
import sapien

from so101.config import compose_run
from so101.data.teleop_recorder import reference_actions
from so101.simulator.cube_env import collision_pose, footprint, placements, separated
from so101.simulator.stack_env import StackEnv


class StackResetTest(unittest.TestCase):
    def test_seeded_pair_footprints(self):
        env = StackEnv()
        zone = env.station.layout.right_zone
        half = np.full(3, .015)
        faces = {"red": set(), "green": set()}
        for seed in range(1000):
            rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
            _, pair = next(placements(rng, env.roles, zone, half, .005))
            polygons = []
            for role, (pose, face, _) in pair.items():
                polygon = footprint(collision_pose(pose, half), half)
                self.assertTrue(np.all(polygon >= np.array(zone[0]) - 1e-6))
                self.assertTrue(np.all(polygon <= np.array(zone[1]) + 1e-6))
                faces[role].add(face)
                polygons.append(polygon)
            self.assertTrue(separated(*polygons, .005))
        self.assertTrue(all(len(seen) == 6 for seen in faces.values()))

    def test_course_and_augmented_have_repeatable_settled_pair(self):
        manifests = []
        for profile in ("course", "augmented"):
            env = StackEnv(compose_run("stack_env", [f"reset_profile={profile}"]))
            self.addCleanup(env.close)
            obs, first = env.reset(seed=887)
            env.reset(seed=1)
            _, again = env.reset(seed=887)
            self.assertEqual(first, again)
            self.assertEqual(set(obs["state"]), {"right_arm"})
            self.assertEqual(set(obs["images"]), {"front", "wrist"})
            for image in obs["images"].values():
                self.assertEqual(image.shape, (480, 640, 3))
            self.assertFalse(env.had_grasp)
            self.assertEqual(env.stable_ticks, 0)
            manifests.append(first["spawn"]["objects"])
            env.close()
        for role in StackEnv.roles:
            self.assertEqual(manifests[0][role]["pose"], manifests[1][role]["pose"])


class StackScoringTest(unittest.TestCase):
    def setUp(self):
        self.env = StackEnv()
        self.addCleanup(self.env.close)
        self.obs, _ = self.env.reset(seed=3)

    def test_physical_pick_transfer_release_and_dwell(self):
        env = self.env
        held_aloft = False
        longest_dwell = 0
        for action in reference_actions(env, compose_run("stack_reference")):
            _, reward, terminated, truncated, info = env.step(action)
            longest_dwell = max(longest_dwell, info["stable_ticks"])
            if info["grasped"] and info["bottom_heights_m"]["red"] > .03:
                held_aloft = True
                self.assertFalse(info["released"])
                self.assertEqual(info["stable_ticks"], 0)
            if terminated or truncated:
                break
        diagnosis = (
            f"Stack reference at step {info['step']}, red clearance {1000 * info['bottom_heights_m']['red']:.2f} mm, "
            f"offset {1000 * info['center_offset_m']:.2f} mm, grasped={info['grasped']}, "
            f"released={info['released']}, red on green={info['red_supported_by_green']}, "
            f"green on table={info['green_supported_by_table']}, stable={info['stable']}, "
            f"best sampled dwell {longest_dwell}/{info['required_ticks']} ticks"
        )
        self.assertTrue(held_aloft, diagnosis)
        self.assertEqual((reward, terminated, truncated, info["reason"]), (1, True, False, "success"), diagnosis)
        for key in ("had_red_grasp", "red_supported_by_green", "green_supported_by_table",
                    "released", "stable"):
            self.assertTrue(info[key], key)
        self.assertEqual(info["stable_ticks"], 120)

    def test_off_center_support_completes_dwell(self):
        env = self.env
        env.capture_images = False
        for role, xyz in (("red", [.307, .14, .03]), ("green", [.30, .14, 0])):
            body = env.cubes[role].body
            body.entity.pose = sapien.Pose(xyz)
            body.linear_velocity = np.zeros(3)
            body.angular_velocity = np.zeros(3)
        env.had_grasp = True
        for _ in range(20):
            _, reward, done, truncated, info = env.step(self.obs["state"]["right_arm"])
            if done or truncated:
                break
        self.assertEqual((reward, done, truncated, info["reason"]), (1, True, False, "success"))
        self.assertFalse(info["centered"])
        self.assertGreater(info["center_offset_m"], .005)
        self.assertEqual(info["stable_ticks"], 120)

    def test_incomplete_placements_and_interrupted_dwell(self):
        # Pose fixtures isolate the scorer. The reference test establishes real grasp history.
        env = self.env
        hold = self.obs["state"]["right_arm"]

        def place(red, green):
            for role, xyz in (("red", red), ("green", green)):
                body = env.cubes[role].body
                body.entity.pose = sapien.Pose(xyz)
                body.linear_velocity = np.zeros(3)
                body.angular_velocity = np.zeros(3)

        def advance(count):
            for _ in range(count):
                _, _, terminated, truncated, info = env.step(hold)
                self.assertFalse(terminated or truncated, info)
            return info

        base = [.30, .14, 0]
        top = [.30, .14, .03]
        place(top, base)
        info = advance(20)
        self.assertTrue(info["red_supported_by_green"])
        self.assertEqual(info["stable_ticks"], 0)  # no prior grasp
        env.had_grasp = True
        place(base, top)
        self.assertFalse(advance(20)["red_supported_by_green"])  # reversed
        place([.33, .14, 0], base)
        self.assertFalse(advance(20)["red_supported_by_green"])  # side contact
        place(top, base)
        ticks = advance(8)["stable_ticks"]
        self.assertGreater(ticks, 0)
        for _ in range(120):
            self.assertEqual(env.measure()[0]["stable_ticks"], ticks)
        env.cubes["red"].body.linear_velocity = np.array([.5, 0, .1])
        self.assertEqual(advance(1)["stable_ticks"], 0)
        place([.70, .14, -.05], base)
        _, reward, term, trunc, info = env.step(hold)
        self.assertEqual((reward, term, trunc, info["reason"]), (0, True, False, "fall"))


class ContactTest(unittest.TestCase):
    def test_predictive_contacts_block_release_in_both_tasks(self):
        from types import SimpleNamespace
        from so101.simulator.sort_env import SortEnv

        for cls in (StackEnv, SortEnv):
            env = cls()
            self.addCleanup(env.close)
            env.arm_links = {"a", "b"}
            env.jaws_by_arm = {"right": {"a": "gripper_link", "b": "moving_jaw_so101_v1_link"}}
            contacts = [(key, [SimpleNamespace(normal=np.array([1., 0, 0]), impulse=np.array([.01, 0, 0]),
                                               separation=.0001)], sign) for key, sign in (("a", 1), ("b", -1))]
            self.assertTrue(env.grasp(contacts)[1])
            self.assertFalse(env.released(contacts))
            for _, points, _ in contacts:
                points[0].impulse[:] = 0
            self.assertTrue(env.released(contacts))
            contacts[0][1][0].separation = 0
            self.assertFalse(env.released(contacts))

    def test_green_motion_uses_collision_center(self):
        from so101.simulator.pickup import PickupTracker

        row = {"bottom_heights_m": {"red": 0.}, "grasped": False, "contact_jaws": [],
               "object_poses": {"green": [.015, 0]}, "object_centers_m": {"green": [0., 0., .015]}}
        tracker = PickupTracker(240, row)
        row["object_poses"]["green"] = [0., .015]
        tracker.observe(row, 1)
        self.assertEqual(tracker.green_displacement_m, 0)
        row["object_centers_m"]["green"] = [.003, .004, .015]
        tracker.observe(row, 2)
        self.assertAlmostEqual(tracker.green_displacement_m, .005)
