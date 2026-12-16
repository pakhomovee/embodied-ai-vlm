import unittest

import numpy as np

from so101.config import compose_run
from so101.policy.scripted.expert import EXPERTS
from so101.policy.scripted.kinematics import ArmKinematics
from so101.policy.scripted.perception import FrontCamera, detect
from so101.policy.scripted.world import CameraWorld
from so101.simulator.lift_env import LiftEnv
from so101.simulator.sort_env import SortEnv
from so101.simulator.stack_env import StackEnv

# The reference Lift grasp for seed 887 (console order, degrees).
REFERENCE_GRASP = [15.85268, -28.85972, 57.93160, 60.92841, 13.80551]


def rollout(env, task, seed):
    obs, _ = env.reset(seed=seed)
    expert = EXPERTS[task]()
    expert.reset(env)
    while True:
        obs, _, terminated, truncated, info = env.step(expert.act(obs))
        if terminated or truncated:
            return info


class ScriptedExpertTest(unittest.TestCase):
    def test_grasp_offset_matches_reference_grasp(self):
        env = LiftEnv(compose_run("lift_env"))
        env.capture_images = False
        env.reset(seed=887)
        kin = ArmKinematics.for_follower(env.world.right, env.drives["right"])
        centre = kin.grasp_center(REFERENCE_GRASP)
        np.testing.assert_allclose(centre, env.cubes["red"].pose.p, atol=2e-3)
        joints = kin.ik(kin.fk(REFERENCE_GRASP), env.drives["right"].read())
        np.testing.assert_allclose(kin.fk(joints).p, kin.fk(REFERENCE_GRASP).p, atol=2e-3)

    def test_kinematics_follow_ta_fixed_offsets(self):
        """With setup=ta_fixed (shifted bases, fitted joint zeros) FK still matches the simulator."""
        env = LiftEnv(compose_run("lift_env", ["setup=ta_fixed"]))
        env.capture_images = False
        env.reset(seed=500000)
        kin = ArmKinematics.for_follower(env.world.right, env.drives["right"])
        self.assertTrue(np.any(kin.offset_deg))
        state = env.drives["right"].read()
        link = next(l for l in env.world.right.get_links() if l.name == "gripper_frame_link")
        np.testing.assert_allclose(kin.fk(state).p, link.entity_pose.p, atol=1e-3)
        world = CameraWorld(compose_run("lift_env", ["setup=ta_fixed"]), roles=("red",))
        np.testing.assert_allclose(world.root("right").p, env.world.right.root_pose.p, atol=1e-6)
        np.testing.assert_allclose(world.offsets["right"], env.drives["right"].offset_deg)
        np.testing.assert_allclose(world.limits["right"], env.drives["right"].limits[:5], atol=0.05)
        self.assertEqual(rollout(env, "lift", 500001)["reason"], "success")

    def test_lift_hold_and_stack_succeed(self):
        lift = LiftEnv(compose_run("lift_hold_env"))
        stack = StackEnv(compose_run("stack_env"))
        # The expert reads simulator poses, so skip camera rendering to keep the test fast.
        lift.capture_images = stack.capture_images = False
        for seed in (500001, 500002):
            self.assertEqual(rollout(lift, "lift", seed)["reason"], "success")
            info = rollout(stack, "stack", seed)
            self.assertEqual(info["reason"], "success")
            self.assertLessEqual(info["center_offset_m"], 0.005)


    def test_sort_succeeds(self):
        env = SortEnv(compose_run("sort_env"))
        env.capture_images = False
        for seed in (500001, 500004):
            self.assertEqual(rollout(env, "sort", seed)["reason"], "success")


    def test_front_camera_finds_cubes(self):
        """Detection from the rendered front frame matches the simulator within 6 mm."""
        env = StackEnv(compose_run("stack_env"))
        camera = FrontCamera(env.station)
        for seed in (400000, 400001, 400002):
            obs, _ = env.reset(seed=seed)
            for role, cube in env.cubes.items():
                found = detect(obs["images"]["front"], camera, role)
                self.assertIsNotNone(found)
                self.assertLess(np.linalg.norm(found.xy - cube.pose.p[:2]), 0.006)

    def test_camera_policy_lifts(self):
        """The deployable variant: only front images, joint state and station calibration."""
        env = LiftEnv(compose_run("lift_hold_env"))
        obs, _ = env.reset(seed=500001)
        expert = EXPERTS["lift"]()
        expert.reset(CameraWorld(env.config, roles=("red",)))
        while True:
            obs, _, terminated, truncated, info = env.step(expert.act(obs))
            if terminated or truncated:
                break
        self.assertEqual(info["reason"], "success")


if __name__ == "__main__":
    unittest.main()
