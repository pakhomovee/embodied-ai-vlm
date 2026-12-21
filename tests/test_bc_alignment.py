from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from so101.actuator.targets import JointTargets
from so101.config import compose_run


class CommandTest(unittest.TestCase):
    def test_collection_commands_round_trip_with_history(self):
        targets = JointTargets(**compose_run("training").targets)
        previous = np.array([3, -94, 92, 71, 4, 23], dtype=np.float32)
        rng = np.random.default_rng(42)
        for desired in [targets.upper] * 120 + [targets.lower] * 120 + list(
                rng.uniform(targets.lower, targets.upper, (300, 6))):
            actual = targets.demonstration(desired, previous)
            self.assertTrue(np.all(np.abs(actual - previous) <= targets.slew + 1e-5))
            np.testing.assert_array_equal(targets.command(targets.label(actual), previous), actual)
            previous = actual

    def test_isolated_wheel_device_default(self):
        from so101.utils.device import pick_device

        with TemporaryDirectory() as folder, patch("so101.utils.device.CONFIGS", Path(folder)):
            self.assertIn(pick_device(), ("cuda", "mps", "cpu"))

    @unittest.skipUnless(find_spec("torchvision"), "install the policy extra")
    def test_explicit_missing_manifest_and_overlap(self):
        from scripts.evaluate_policy import seed_exclusions
        from so101.evaluation.rollouts import seed_sequence

        with TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "best.pt"
            manifest = checkpoint.with_name("dataset.json")
            with self.assertRaises(FileNotFoundError):
                seed_exclusions(checkpoint, manifest)
            with self.assertWarnsRegex(UserWarning, "unverified"):
                self.assertFalse(seed_exclusions(checkpoint)[1]["verified"])
            manifest.write_text(json.dumps({"episodes": [{"seed": 42}, {"seed": 43}]}))
            exclude, status = seed_exclusions(checkpoint)
            self.assertTrue(status["verified"])
            self.assertEqual(seed_sequence(41, 3, exclude), [41, 44, 45])


@unittest.skipUnless(find_spec("torch"), "install the training extra")
class AlignmentTest(unittest.TestCase):
    def test_prepared_stack_corrections_excluded_after_split(self):
        from so101.data.alignment import prepare_split
        from so101.data.demonstrations import Demonstration, manifest

        targets = JointTargets(**compose_run("training").targets)
        states = np.zeros((2, 6), np.float32)
        command = targets.demonstration(states[0], states[0])
        meta = dict(reset={"seed": 42}, source="bc_replay", prepared=True, source_digest="parent",
                    config={"control_hz": 30}, original_steps=5, criterion="stack", outcome="success",
                    first_pickup_tick=None, recovery={"kind": "corrected"})
        demo = Demonstration(Path("stack-42-example"), meta, states, np.stack([command, command]), "digest")
        entry, = manifest([], [demo])["episodes"]
        entries = {demo.directory.name: entry}
        self.assertEqual(prepare_split([demo], entries, targets, None, (32, 32), None, False), [])
        self.assertEqual(entry["split"], "validation")
        self.assertEqual(entry["excluded_reason"], "generated_continuation")
        self.assertEqual(entry["used_steps"], 0)
        self.assertEqual(entry["recovery"], meta["recovery"])

    def test_new_recording_preserves_pickup_tick_without_replay(self):
        from types import SimpleNamespace
        from omegaconf import OmegaConf
        from so101.actuator.targets import JOINTS
        from so101.data.alignment import prepare_split
        from so101.data.demonstrations import Demonstration
        from so101.data.recording import EpisodeRecorder

        targets = JointTargets(**compose_run("training").targets)
        cfg = OmegaConf.create({"control_hz": 30, "setup": {"scene": {"physics_hz": 240}}})
        env = SimpleNamespace(task="stack", arms=["right"], config=cfg,
                              drives={"right": SimpleNamespace(names=JOINTS)})
        command = targets.demonstration([0.] * 6, [0.] * 6)
        obs = {"prompt": "stack the red cube on the green cube", "images": {},
               "state": {"right_arm": command}}
        with TemporaryDirectory() as tmp:
            recorder = EpisodeRecorder(tmp, env, "leader", {"seed": 42})
            try:
                for step in range(1, 18):
                    info = {"applied_action": command.tolist(), "grasp_start_tick": 2,
                            "first_pickup_tick": 121 if step >= 16 else None}
                    recorder.transition(obs, float(step == 17), step == 17, False, info)
                path = recorder.finish(obs, "success")
            finally:
                recorder.close()
            meta = json.loads((path / "episode.json").read_text())
            self.assertEqual((meta["pickup_grasp_tick"], meta["first_pickup_tick"]), (2, 121))
            arr = np.tile(command, (17, 1))
            demo = Demonstration(path, meta, arr, arr, "test")
            entries = {path.name: {"split": "train", "seed": 42}}
            with patch("so101.data.alignment.replay_demo") as replay:
                prefix, = prepare_split([demo], entries, targets, 300, (32, 32), Path(tmp))
                replay.assert_not_called()
            self.assertEqual(len(prefix.actions), 16)

    def test_replay_failure_excluded_without_reassigning_seed(self):
        from so101.data.alignment import prepare_split
        from so101.data.demonstrations import Demonstration

        arr = np.zeros((2, 6), dtype=np.float32)
        demo = Demonstration(Path("legacy"), {"reset": {"seed": 42}}, arr, arr, "test")
        entries = {"legacy": {"split": "train", "seed": 42}}
        with patch("so101.data.alignment.replay_demo", return_value=None) as replay:
            self.assertEqual(prepare_split([demo], entries, None, 300, (32, 32), Path(".")), [])
            replay.assert_called_once()
        self.assertEqual(entries["legacy"]["used_steps"], 0)
        self.assertEqual(entries["legacy"]["seed"], 42)

    def test_regenerated_frames_and_previous_issued_target(self):
        from so101.data.demonstrations import Demonstration, DemonstrationDataset

        targets = JointTargets(**compose_run("training").targets)
        states = np.zeros((2, 6), np.float32)
        actions = np.array([[1.] * 6, [2.] * 6], np.float32)
        with TemporaryDirectory() as tmp:
            archive = Path(tmp) / "frames.npz"
            rgb = np.arange(2*2*3*32*32, dtype=np.uint8).reshape(2, 2, 3, 32, 32)
            rgb[1] = 45
            np.savez_compressed(archive, rgb=rgb)
            demo = Demonstration(Path(tmp), {}, states, actions, "test", replay_frames=archive)
            data = DemonstrationDataset([demo], targets, (32, 32))
            inputs, label = data[1]
            np.testing.assert_array_equal(inputs["rgb"], rgb)
            np.testing.assert_array_equal(inputs["joints"][-1], targets.norm(actions[0]))
            np.testing.assert_array_equal(label, targets.label(actions[1]))

    def test_legacy_replay_regenerates_matching_history(self):
        from types import SimpleNamespace
        from so101.data.alignment import prepare_split
        from so101.data.demonstrations import Demonstration, DemonstrationDataset

        targets = JointTargets(**compose_run("training").targets)
        cfg = {"control_hz": 30, "max_steps": 30, "setup": {"scene": {"physics_hz": 240}}}
        reset = {"seed": 42, "spawn": {"pose": [0., 0., 0., 1., 0., 0., 0.]}}
        meta = {"task": "stack", "reset": reset, "config": cfg}
        old = np.full((30, 6), 50, dtype=np.float32)
        demo = Demonstration(Path("legacy"), meta, old, old, "test")
        entries = {"legacy": {"split": "train", "seed": 42}}

        class Replay:
            drives = {"right": SimpleNamespace(names=list(compose_run("lift_env").setup.arm.joints) + ["gripper"],
                                               limits=np.stack((targets.lower, targets.upper), axis=1))}

            def observe(self):
                frame = np.full((480, 640, 3), self.i, np.uint8) if self.capture_images else None
                return {"state": {"right_arm": np.full(6, self.i, dtype=np.float32)},
                        "images": {"front": frame, "wrist": frame}}

            def reset(self, seed):
                self.i = 0
                self.pickup = SimpleNamespace(first_pickup_tick=None, grasp_start_tick=1)
                return self.observe(), meta["reset"]

            def step(self, action):
                self.i += 1
                if self.i == 16:
                    self.pickup.first_pickup_tick = 121
                return self.observe(), 0., False, False, {
                    "first_pickup_tick": self.pickup.first_pickup_tick, "applied_action": action.tolist()}

            def close(self):
                pass

        with TemporaryDirectory() as tmp, patch("so101.simulator.stack_env.StackEnv", return_value=Replay()):
            kept = prepare_split([demo], entries, targets, 30, (32, 32), Path(tmp))
            self.assertEqual(entries["legacy"]["pickup_prefix_steps"], 16)
            data = DemonstrationDataset(kept, targets, (32, 32))
            previous = kept[0].states[0]
            for i in range(len(data)):
                inputs, label = data[i]
                np.testing.assert_array_equal(inputs["joints"][-1], targets.norm(previous))
                self.assertTrue(np.all(inputs["rgb"][1] == i))
                previous = targets.command(label, previous)
                np.testing.assert_array_equal(previous, kept[0].actions[i])

    @unittest.skipUnless(find_spec("torchvision"), "install the policy extra")
    def test_legacy_lift_prompt_is_canonicalized_without_mutating_input(self):
        from scripts.dummy_eval import DummyPolicy, DummyPolicyConfig
        from unittest.mock import Mock

        policy = DummyPolicy(DummyPolicyConfig())
        with self.assertRaisesRegex(ValueError, "--no-normalized"):
            policy.enable_normalized()
        policy.policy = Mock(task="lift")
        observation = {"prompt": "lift up the red cube"}
        policy.get_actions(observation)
        policy.policy.get_actions.assert_called_once_with({"prompt": "lift the cube"})
        self.assertEqual(observation["prompt"], "lift up the red cube")
