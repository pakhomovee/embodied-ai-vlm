"""Transfer fixture, isolated from the official cube tasks."""
import unittest

import numpy as np
import sapien

from so101.actuator.targets import JointTargets
from so101.config import compose_run
from so101.data.cap_expert import cap_actions
from so101.data.supervision import center
from so101.simulator.lift_env import LiftEnv
from so101.simulator.pickup import PickupTracker
from so101.simulator.shampoo_cap import cap_pose, cap_vertices
from so101.simulator.stack_env import StackEnv


def cap_config(*overrides):
    return compose_run("lift_hold_env", ["+lift_object=shampoo_cap", *overrides])


class CapLiftTest(unittest.TestCase):
    def test_seeded_footprint_and_invalid_placements(self):
        cfg = cap_config().lift_object
        zone = ([.168, .038], [.332, .204])
        vertices = cap_vertices(cfg.size_mm)
        np.testing.assert_allclose(np.ptp(vertices, axis=0), [48, 32, 18])
        for seed in range(100):
            pose, yaw = cap_pose(np.random.default_rng(seed), zone, cfg)
            self.assertEqual(yaw, cap_pose(np.random.default_rng(seed), zone, cfg)[1])
            xy = vertices @ pose.to_transformation_matrix()[:2, :3].T / 1000 + pose.p[:2]
            self.assertTrue(np.all((xy >= zone[0]) & (xy <= zone[1])))
        cfg.xy_m = [.17, .04]
        with self.assertRaisesRegex(ValueError, "footprint"):
            cap_pose(np.random.default_rng(42), zone, cfg)
        with self.assertRaises(ValueError):
            cap_vertices([10, -5, 0])
        with self.assertRaisesRegex(ValueError, "only supported for Lift"):
            StackEnv(compose_run("stack_env", ["+lift_object=shampoo_cap"]))
        self.assertNotIn("lift_object", LiftEnv().config)

    def test_measured_mass_geometry_and_console_observations(self):
        env = LiftEnv(cap_config("lift_object.xy_m=[0.25,0.12]", "lift_object.yaw_deg=0"))
        self.addCleanup(env.close)
        obs, reset = env.reset(seed=7)
        self.assertEqual(set(obs), {"prompt", "images", "state"})
        self.assertEqual(set(obs["state"]), {"right_arm"})
        self.assertEqual(set(obs["images"]), {"front", "wrist"})
        for frame in obs["images"].values():
            self.assertEqual(frame.shape, (480, 640, 3))
        spawn = reset["spawn"]
        self.assertEqual(spawn["specimen"], "shampoo_cap")
        self.assertAlmostEqual(env.body.mass, .0054, places=7)
        self.assertIsInstance(env.shape, sapien.physx.PhysxCollisionShapeConvexMesh)
        jaw = next(link for link in env.jaws if link.name == "gripper_link")
        self.assertAlmostEqual(jaw.mass, .087, places=6)
        # A combined camera-mount hull bridges empty space behind the pad.
        # Only the finger may extend below -90 mm in the gripper frame.
        hulls = []
        for shape in jaw.collision_shapes:
            transform = shape.local_pose.to_transformation_matrix()
            points = shape.vertices * shape.scale @ transform[:3, :3].T + transform[:3, 3]
            if points[:, 2].min() < -.09:
                hulls.append(points)
        self.assertEqual(len(hulls), 1)
        self.assertAlmostEqual(hulls[0][:, 0].max(), -.0079, delta=.0002)
        low, high = env.bounds()
        np.testing.assert_allclose(high - low, [.048, .032, .018], atol=.0001)
        self.assertAlmostEqual(low[2], 0, places=5)
        np.testing.assert_allclose(center(spawn["settled_pose"], .018), env.cubes["red"].pose.p, atol=1e-6)
        # A tilted envelope clears the table by its lowest hull vertex. Elevation alone cannot score.
        pose = sapien.Pose([.25, .12, .09], [np.cos(.4), 0, np.sin(.4), 0])
        env.body.entity.pose = pose
        vertices = np.array([(env.cubes["red"].pose * sapien.Pose(p)).p for p in env.shape.vertices * .001])
        metrics, reason = env.measure()
        self.assertAlmostEqual(metrics["bottom_height_m"], float(vertices[:, 2].min()), places=6)
        self.assertGreater(metrics["bottom_height_m"], .05)
        self.assertFalse(metrics["grasped"])
        self.assertIsNone(reason)

    def test_scripted_grasp_uses_executable_commands_and_full_hold(self):
        env = LiftEnv(cap_config())
        self.addCleanup(env.close)
        env.capture_images = False
        obs, _ = env.reset(seed=0)
        previous = obs["state"]["right_arm"]
        targets = JointTargets(**compose_run("training").targets)
        pickup = PickupTracker(env.station.scene.physics_hz, env.measure()[0])
        for action in cap_actions(env, targets):
            np.testing.assert_array_equal(targets.command(targets.label(action), previous), action)
            _, reward, terminated, truncated, info = env.step(action, observe_tick=pickup.observe)
            previous = info["applied_action"]
        self.assertEqual((reward, terminated, truncated, info["reason"]), (1., True, False, "success"))
        self.assertGreaterEqual(info["bottom_height_m"], .05)
        self.assertTrue(info["grasped"])
        self.assertEqual(info["hold_ticks"], 720)
        self.assertLessEqual(pickup.first_pickup_tick, 300 * env.substeps)
