import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import sapien

from so101.actuator.teleop import Operator
from so101.config import compose_run
from so101.data.recording import EpisodeRecorder, replay
from so101.data.teleop_recorder import OperatorView, desktop_actions, sort_reference_actions
from so101.simulator.cube_env import collision_pose, footprint, placements, separated
from so101.simulator.sort_env import SortEnv


class SortTest(unittest.TestCase):
    def test_middle_zone_sampling(self):
        env = SortEnv()
        zone = env.zones["middle"]
        faces = {role: set() for role in env.roles}
        half = np.full(3, .015)
        for seed in range(1000):
            rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
            _, pair = next(placements(rng, env.roles, zone, half, env.config.clearance_m))
            polygons = []
            for role, (pose, face, _) in pair.items():
                polygon = footprint(collision_pose(pose, half), half)
                self.assertTrue(np.all(polygon >= zone[0]) and np.all(polygon <= zone[1]))
                polygons.append(polygon)
                faces[role].add(face)
            self.assertTrue(separated(*polygons, env.config.clearance_m))
        self.assertTrue(all(len(f) == 6 for f in faces.values()))

    def test_joint_order_handover_and_ui(self):
        env = SortEnv()
        self.addCleanup(env.close)
        obs, reset = env.reset(seed=37)
        self.assertEqual(list(obs["state"]), ["left_arm", "right_arm"])
        self.assertEqual(set(obs["images"]), {"front", "left_wrist", "right_wrist"})
        for rgb in obs["images"].values():
            self.assertEqual((rgb.shape, rgb.dtype), ((480, 640, 3), np.uint8))
        _, again = env.reset(seed=37)
        self.assertEqual(reset, again)
        raw = dict.fromkeys((n + ".pos" for n in env.drives["right"].names), 0.)
        leader = Mock()
        leader.get_action.return_value = raw
        ctrl = Operator(env.drives["right"], leader, left_drive=env.drives["left"])
        initial = ctrl.action()
        ctrl.toggle()
        np.testing.assert_array_equal(ctrl.action(), initial)
        raw["shoulder_pan.pos"] = 15
        right = ctrl.action()
        np.testing.assert_allclose(right - initial, [0] * 6 + [15, 0, 0, 0, 0, 0], atol=1e-5)
        ctrl.key(9)
        self.assertFalse(ctrl.engaged)
        raw["shoulder_pan.pos"] = -80
        ctrl.toggle()
        np.testing.assert_array_equal(ctrl.action(), right)
        raw["shoulder_pan.pos"] = -68
        both = ctrl.action()
        np.testing.assert_allclose(both - right, [12] + [0] * 11, atol=1e-5)
        obs, _, _, _, info = env.step(both)
        np.testing.assert_allclose(info["applied_action"], both)
        with self.assertRaises(ValueError):
            env.step(both[:6])

        events = []
        view = OperatorView(env)
        # Tab pauses and switches back, then Space encounters a disconnected leader.
        leader.get_action.side_effect = OSError("disconnected")
        with patch("cv2.waitKeyEx", side_effect=[9, ord(" "), 27]), patch("cv2.imshow") as show, \
                patch("cv2.getWindowProperty", return_value=1):
            self.assertEqual(list(desktop_actions(env, ctrl, view, "Sort", [obs, info], events)), [])
        self.assertEqual([e["event"] for e in events], ["switch_arm", "engage", "input_loss"])
        self.assertTrue(all(e["arm"] == "right" for e in events))
        self.assertFalse(ctrl.engaged)
        self.assertEqual((env.steps, env.physics_ticks), (1, 8))
        self.assertEqual(show.call_args.args[1].shape, (550, 1344, 3))

    def test_reject_incomplete_or_displaced_sort(self):
        env = SortEnv()
        self.addCleanup(env.close)
        env.reset(seed=37)
        hold = np.concatenate([d.read() for d in env.drives.values()])
        # Place fixtures in the outer zones to isolate each final-state requirement.
        def place(role, xy, yaw=0, z=0):
            c = env.cubes[role]
            c.body.entity.pose = sapien.Pose([*xy, z], [np.cos(yaw/2), 0, 0, np.sin(yaw/2)])
            c.body.linear_velocity = c.body.angular_velocity = np.zeros(3)

        def advance(n):
            for _ in range(n):
                _, _, term, trunc, info = env.step(hold)
                self.assertFalse(term or trunc)
            return info

        left = np.mean(env.zones["left"], axis=0)
        right = np.mean(env.zones["right"], axis=0)
        place("green", left)
        place("red", right)
        env.carried["right"].update(env.roles)
        info = advance(8)
        self.assertTrue(all(v["placed"] for v in info["objects"].values()))
        self.assertFalse(info["both_carried"])
        self.assertGreater(info["stable_ticks"], 0)
        # The center is inside, but a rotated corner crosses the tape.
        place("red", [right[0], env.zones["right"][1][1] - .018], np.pi/4)
        info = advance(2)
        self.assertFalse(info["objects"]["red"]["inside"])
        self.assertTrue(info["objects"]["green"]["placed"])
        self.assertEqual(info["stable_ticks"], 0)
        place("red", left)
        place("green", right)
        self.assertFalse(any(v["inside"] for v in advance(20)["objects"].values()))
        place("red", right)
        place("green", left)
        info = advance(6)
        self.assertGreater(info["stable_ticks"], 0)
        env.cubes["green"].body.linear_velocity = np.array([0, .4, .1])
        self.assertEqual(advance(1)["stable_ticks"], 0)
        place("red", [.70, .12], z=-.05)
        _, reward, term, trunc, info = env.step(hold)
        self.assertEqual((reward, term, trunc, info["reason"]), (0, True, False, "fall"))

    def test_placement_without_separate_arm_credit(self):
        env = SortEnv()
        self.addCleanup(env.close)
        env.capture_images = False
        env.reset(seed=37)
        self.assertEqual(env.config.max_steps / env.config.control_hz, 45)
        hold = np.concatenate([d.read() for d in env.drives.values()])
        for role, cube in env.cubes.items():
            xy = np.mean(env.zones[env.destinations[role]], axis=0)
            cube.body.entity.pose = sapien.Pose([*xy, 0])
            cube.body.linear_velocity = np.zeros(3)
            cube.body.angular_velocity = np.zeros(3)
        for _ in range(20):
            _, reward, done, truncated, info = env.step(hold)
            if done or truncated:
                break
        self.assertEqual((reward, done, truncated, info["reason"]), (1, True, False, "success"))
        self.assertEqual(info["stable_ticks"], 120)
        self.assertFalse(info["both_carried"])

    def test_record_and_replay_both_arm_orders(self):
        for first in ("right", "left"):
            with self.subTest(first=first), tempfile.TemporaryDirectory() as output:
                overrides = [] if first == "right" else ["destinations.red=left", "destinations.green=right"]
                env = SortEnv(compose_run("sort_env", overrides))
                try:
                    ref = compose_run("sort_reference")
                    obs, reset = env.reset(seed=ref.seed)
                    writer = EpisodeRecorder(output, env, "reference", reset)
                    try:
                        for action in sort_reference_actions(env, ref, first):
                            following, reward, term, trunc, info = env.step(action)
                            writer.transition(obs, reward, term, trunc, info)
                            obs = following
                            if term or trunc:
                                break
                        self.assertEqual((reward, term, trunc, info["reason"]), (1, True, False, "success"))
                        self.assertEqual(info["stable_ticks"], 120)
                        self.assertEqual(info["carried"], {s: [r] for r, s in env.destinations.items()})
                        path = writer.finish(obs, info["reason"])
                    finally:
                        writer.close()
                    meta = json.loads((path / "episode.json").read_text())
                    self.assertEqual(meta["arm_order"], ["left", "right"])
                    self.assertEqual(len(meta["joint_order"]), 12)
                    for role in obs["images"]:
                        self.assertEqual(len(list((path / role).glob("*.png"))), env.steps + 1)
                        rgb = cv2.imread(str(path / role / f"{env.steps:06}.png"))[:, :, ::-1]
                        np.testing.assert_array_equal(rgb, obs["images"][role])
                finally:
                    env.close()
                self.assertEqual(replay(path, SortEnv), {"steps": meta["steps"], "outcome": "success"})
