import importlib.util
import tempfile
import unittest
from unittest.mock import Mock

import cv2
import numpy as np
import sapien

from so101.actuator.leader import LeaderReader
from so101.actuator.teleop import Operator
from so101.config import compose_run
from so101.data.recording import EpisodeRecorder, replay
from so101.simulator.lift_env import LiftEnv, sample_pose


class LiftEpisodeTest(unittest.TestCase):
    def test_seeded_faces_and_footprint(self):
        lower, upper = [0.168, 0.038], [0.332, 0.204]
        half = np.full(3, 0.015)
        faces = set()
        for seed in range(1000):
            pose, face, _ = sample_pose(np.random.default_rng(seed), (lower, upper), half)
            matrix = pose.to_transformation_matrix()[:3, :3]
            normal = np.eye(3)["xyz".index(face[1])] * (1 if face[0] == "+" else -1)
            np.testing.assert_allclose(matrix @ normal, [0, 0, -1], atol=1e-6)
            center = (pose * sapien.Pose([0, 0, half[2]])).p
            extent = np.abs(matrix) @ half
            self.assertTrue(np.all((center - extent)[:2] >= lower))
            self.assertTrue(np.all((center + extent)[:2] <= upper))
            self.assertAlmostEqual((center - extent)[2], 0, places=6)
            faces.add(face)
        self.assertEqual(len(faces), 6)

    def test_repeated_reset_timeout_bounds_and_replay(self):
        env = LiftEnv(compose_run("lift_env", ["max_steps=1", "reset_profile=augmented"]))
        self.addCleanup(env.close)
        _, first = env.reset(seed=7)
        _, other = env.reset(seed=8)
        obs, reset = env.reset(seed=7)
        self.assertNotEqual(first["spawn"]["pose"], other["spawn"]["pose"])
        self.assertEqual(first["spawn"]["pose"], reset["spawn"]["pose"])
        self.assertEqual(first["spawn"]["symbols"], reset["spawn"]["symbols"])
        for rgb in obs["images"].values():
            self.assertEqual(rgb.shape, (480, 640, 3))
            self.assertEqual(rgb.dtype, np.uint8)
        with self.assertRaises(ValueError):
            env.step([np.nan] * 6)
        with self.assertRaises(ValueError):
            env.step([1] * 12)
        self.assertEqual(env.steps, 0)
        with tempfile.TemporaryDirectory() as tmp:
            writer = EpisodeRecorder(tmp, env, "keyboard", reset)
            self.addCleanup(writer.close)
            next_obs, reward, terminated, truncated, info = env.step([1000] * 6)
            self.assertEqual((reward, terminated, truncated, info["reason"]), (0, False, True, "timeout"))
            np.testing.assert_allclose(info["applied_action"], env.drives["right"].limits[:, 1])
            writer.transition(obs, reward, terminated, truncated, info)
            path = writer.finish(next_obs, info["reason"])
            env.close()
            self.assertEqual(replay(path, LiftEnv), {"steps": 1, "outcome": "timeout"})
            for i, observation in enumerate((obs, next_obs)):
                for role, rgb in observation["images"].items():
                    saved = cv2.imread(str(path / role / f"{i:06}.png"))
                    np.testing.assert_array_equal(saved[:, :, ::-1], rgb)
        with self.assertRaises(RuntimeError):
            env.step([0] * 6)

    def test_physical_grasp_and_lift(self):
        from scripts.record_lift import reference_actions

        env = LiftEnv()
        self.addCleanup(env.close)
        reference = compose_run("lift_reference")
        env.reset(seed=reference.seed)
        grasped_below = False
        for action in reference_actions(env, reference):
            _, reward, terminated, truncated, info = env.step(action)
            if info["grasped"] and info["bottom_height_m"] < env.config.height_m:
                self.assertFalse(terminated)
                grasped_below = True
            if terminated or truncated:
                break
        self.assertTrue(grasped_below)
        self.assertEqual((reward, terminated, truncated, info["reason"]), (1, True, False, "success"))
        self.assertGreaterEqual(info["bottom_height_m"], 0.05)
        # An elevated but released cube fails on the next physics measurement.
        env.body.entity.pose = sapien.Pose([0.3, 0.18, 0.09])
        env.world.scene.step()
        metrics, reason = env.measure()
        self.assertGreater(metrics["bottom_height_m"], 0.05)
        self.assertFalse(metrics["grasped"])
        self.assertIsNone(reason)


class TeleopTest(unittest.TestCase):
    def setUp(self):
        self.drive = Mock()
        arm = compose_run("lift_env").setup.arm
        self.drive.names = [*arm.joints, arm.gripper_joint]
        self.drive.read.return_value = np.zeros(6)
        self.drive.limits = np.array([[-90, 90]] * 5 + [[0, 100]])

    def test_keyboard_mouse_and_clutch(self):
        controller = Operator(self.drive)
        controller.key(ord("6"))
        controller.key(ord("d"))
        self.assertEqual(controller.action()[-1], 0)
        controller.key(ord(" "))
        controller.key(ord("d"))
        controller.mouse(cv2.EVENT_LBUTTONDOWN, 2, 0, 0, None)
        controller.mouse(cv2.EVENT_MOUSEMOVE, 12, 0, 0, None)
        controller.mouse(cv2.EVENT_LBUTTONUP, 12, 0, 0, None)
        np.testing.assert_array_equal(controller.action(), [0, 0, 0, 0, 0, 5])
        controller.key(ord("f"))
        controller.key(ord("a"))
        self.assertEqual(controller.action()[-1], 4.75)

    def test_leader_reengages_without_jump_or_wrist_wrap(self):
        leader = Mock()
        sample = dict.fromkeys((n + ".pos" for n in self.drive.names), 0.)
        controller = Operator(self.drive, leader)
        controller.toggle()
        sample["wrist_roll.pos"] = 179.
        leader.get_action.return_value = sample
        np.testing.assert_array_equal(controller.action(), np.zeros(6))
        sample.update({"wrist_roll.pos": -179., "shoulder_pan.pos": 11.})
        np.testing.assert_array_equal(controller.action(), [11, 0, 0, 0, 2, 0])
        controller.toggle()
        sample["shoulder_pan.pos"] = 49.
        controller.toggle()
        np.testing.assert_array_equal(controller.action(), [11, 0, 0, 0, 2, 0])

    @unittest.skipUnless(importlib.util.find_spec("scservo_sdk"), "install the leader extra for serial test")
    def test_sdk_sync_read_and_incomplete_packet(self):
        from scservo_sdk import PacketHandler, PortHandler

        names = self.drive.names
        calibration = {name: {"id": i, "range_min": 1000, "range_max": 3000, "drive_mode": 0}
                       for i, name in enumerate(names, 1)}
        calibration["shoulder_pan"]["drive_mode"] = 1
        port = PortHandler("test")
        port.is_open = True
        port.ser = Mock()
        reply = bytearray()

        def respond(packet):
            self.assertEqual(list(packet)[4:-1], [0x82, 56, 2, 1, 2, 3, 4, 5, 6])
            # First request loses ID 1. The next replies arrive in reverse order.
            ids = range(6, 1, -1) if port.ser.write.call_count == 1 else range(6, 0, -1)
            for i in ids:
                word = (3000 if i == 6 else 2100).to_bytes(2, "little")
                body = bytes([i, 4, 0]) + word
                reply.extend(b"\xff\xff" + body + bytes([~sum(body) & 255]))
            return len(packet)

        def read(n):
            data = bytes(reply[:n])
            del reply[:n]
            return data

        port.ser.reset_input_buffer.side_effect = reply.clear
        port.ser.write.side_effect = respond
        port.ser.read.side_effect = read
        reader = LeaderReader(port, PacketHandler(0), calibration, names)
        values = reader.get_action()
        self.assertEqual(port.ser.write.call_count, 2)
        self.assertEqual(values["gripper.pos"], 100)
        self.assertAlmostEqual(values["shoulder_pan.pos"], -100 * 360 / 4095)
        self.assertAlmostEqual(values["elbow_flex.pos"], 100 * 360 / 4095)
        port.ser.read.side_effect = lambda _: b""
        with self.assertRaises(OSError):
            reader.get_action()
        self.assertEqual(port.ser.write.call_count, 5)
        self.assertFalse(port.is_open)
