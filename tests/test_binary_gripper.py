"""The binary decoder receives the same inputs during replay and deployment."""

import unittest
from unittest.mock import patch

import numpy as np

from scripts.check_expert_restarts import EXPERTS, reset, scene, step
from scripts.check_expert_robustness import rollout
from so101.actuator.gripper import BinaryGripper, LiftGripper
from so101.actuator.targets import JointTargets
from so101.config import compose_run


class BinaryGripperTests(unittest.TestCase):
    def test_close_feedback_and_open_reversal(self):
        decoder = BinaryGripper()
        previous = 46.0
        for i, expected in enumerate([43, 40, 37, 34, 31, 28, 25, 17]):
            previous = decoder.target(previous, 28.0, close=True, step=i)
            self.assertEqual(previous, expected)
        self.assertFalse(decoder.building_pressure(previous))
        self.assertEqual(decoder.target(17.0, 28.0, close=True, step=8), 17.0)
        self.assertEqual(decoder.target(17.0, 28.0, close=True, step=9), 18.5)
        self.assertEqual(decoder.target(24.0, 45.0, close=True, step=9), 24.0)
        self.assertEqual(decoder.target(24.0, 18.0, close=True, step=9), 17.0)
        self.assertEqual(decoder.target(17.0, 28.0, close=False, step=9), 27.0)
        self.assertEqual(decoder.target(27.0, 28.0, close=True, step=10), 17.0)

    def test_parked_hand_leaves_room_for_first_pickup(self):
        targets = JointTargets(**compose_run("training").targets)
        env = scene("sort")
        self.addCleanup(env.close)
        # An open waiting hand could block the right gripper indefinitely.
        result = rollout(
            env, 2800042, 2.3, 0.0, targets, binary_gripper=True, verify=True
        )
        self.assertEqual(result["reason"], "success", result)
        self.assertLessEqual(result["steps"], 360)
        right = {phase: i for i, phase in result["phases"]["right"]}
        left = {phase: i for i, phase in result["phases"]["left"]}
        self.assertLess(right["approach"], left["approach"])
        self.assertLess(left["approach"], right["release"])

    def test_reconstruct_every_jaw_command_from_one_bit_and_encoder(self):
        targets = JointTargets(**compose_run("training").targets)
        for task, expert_type in EXPERTS.items():
            with (
                self.subTest(task=task),
                patch.object(
                    LiftGripper, "target", side_effect=AssertionError("legacy feedback")
                ),
            ):
                env = scene(task)
                try:
                    previous = reset(env, 2900000)
                    seen = {side: set() for side in env.arms}
                    while not env.done:
                        if env.steps % 5 == 0:
                            teacher = expert_type(targets, binary_gripper=True)
                        measured = {
                            side: env.drives[side].read()[5] for side in env.arms
                        }
                        action = teacher.act(env, previous)
                        for i, side in enumerate(env.arms):
                            close = teacher.close_intents[side]
                            self.assertIs(type(close), bool)
                            phase = (
                                teacher.phase
                                if task == "lift"
                                else teacher.phases[side]
                            )
                            seen[side].add(phase)
                            self.assertEqual(
                                close,
                                phase
                                in {
                                    "park",
                                    "close",
                                    "lift",
                                    "hold",
                                    "raise",
                                    "carry",
                                    "lower",
                                },
                            )
                            # Rebuild on every tick. No object, task or phase is passed in.
                            prior = previous.reshape(-1, 6)[i]
                            opening = BinaryGripper().target(
                                prior[5], measured[side], close=close, step=env.steps
                            )
                            expected = targets.demonstration(
                                np.r_[prior[:5], opening], prior
                            )
                            self.assertEqual(action[6 * i + 5], expected[5])
                        previous, info = step(env, action)
                    self.assertEqual(info["reason"], "success")
                    for phases in seen.values():
                        self.assertIn("close", phases)
                        if task != "lift":
                            self.assertTrue({"park", "release"} <= phases)
                finally:
                    env.close()
