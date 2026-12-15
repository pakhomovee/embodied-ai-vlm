"""Sampling tests for the streamed student collector."""

import itertools
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from so101.expert.sampling import (
    ARMS,
    BUDGET,
    QUOTAS,
    choose,
    recovery_kind,
    recovery_signals,
)


class PhaseSamplingTest(unittest.TestCase):
    def test_recovery_priority_uses_only_queried_branches(self):
        blocks = np.full((40, 5, 1), "approach")
        tags = np.full((40, 1), "", dtype="U8")
        tags[0] = "miss"
        tags[1:9] = "realign"
        available = np.arange(40) != 0
        ids = choose(
            blocks, np.random.default_rng(4), task="stack", recovery=tags,
            budget=8, available=available,
        )
        np.testing.assert_array_equal(ids, np.arange(1, 9))

    def test_sort_reserves_four_recoveries_for_each_arm(self):
        blocks = np.full((40, 5, 2), "approach")
        tags = np.full((40, 2), "", dtype="U8")
        tags[:10, 0] = "drop"
        tags[10:20, 1] = "miss"
        ids = choose(
            blocks, np.random.default_rng(7), task="sort", recovery=tags, budget=8
        )
        np.testing.assert_array_equal((tags[ids] != "").sum(axis=0), [4, 4])

    def test_short_transition_inside_replan_and_late_forecast(self):
        chunks = np.full((64, 30, 1), "approach")
        chunks[20, :5, 0] = ["lower", "release", "release", "release", "retreat"]
        chunks[40, 5:, 0] = "release"
        # A release from action six onward should not qualify for the only slot.
        for seed in range(10):
            ids = choose(chunks, np.random.default_rng(seed), task="stack", budget=1)
            np.testing.assert_array_equal(ids, [20])

    def test_prioritize_entry_even_if_recovery_already_covers_phase(self):
        blocks = np.full((60, 5, 1), "approach")
        tags = np.full((60, 1), "", dtype="U8")
        tags[9] = "regrasp"
        blocks[9] = "release"
        blocks[32, 4] = "release"
        ids = choose(
            blocks, np.random.default_rng(33), task="stack", recovery=tags, budget=2
        )
        np.testing.assert_array_equal(ids, [9, 32])

    def test_sort_per_arm_coverage_and_shared_decision(self):
        blocks = np.full((90, 5, 2), "approach")
        tags = np.full((90, 2), "", dtype="U8")
        tags[[5, 6], 0] = ["drop", "regrasp"]
        tags[[6, 7], 1] = ["miss", "realign"]
        for i, label in enumerate(QUOTAS["sort"]):
            blocks[12 + i, 2, 0] = label
            blocks[42 + i, 4, 1] = label
        for seed in range(10):

            def draw(seed=seed):
                return choose(
                    blocks, np.random.default_rng(seed), task="sort", recovery=tags
                )

            ids = draw()
            np.testing.assert_array_equal(ids, draw())
            self.assertTrue(np.all(np.diff(ids) > 0))
            self.assertEqual(len(ids), BUDGET)
            self.assertTrue({5, 6, 7}.issubset(ids))
            for a in range(2):
                self.assertTrue(set(QUOTAS["sort"]).issubset(blocks[ids, :, a].flat))

    def test_recovery_in_student_path_and_independent_expert_futures(self):
        student = np.full((17, 2), "approach")
        student[:3, 0] = "close"
        student[5:10, 1] = "carry"
        student[10:, 1] = "descend"
        student[15, 0] = "close"  # no actionable decision after step 16
        windows = np.repeat(student[::5, None], 5, axis=1)
        windows[0, :, 1] = ["approach", "descend", "approach", "approach", "approach"]
        windows[1, -1, 0] = "close"  # step 10 belongs to an independent replay
        windows[2, :, 0] = ["approach", "release", "retreat", "descend", "close"]
        windows[3, 2:] = ""
        tags = recovery_signals(student, windows)
        np.testing.assert_array_equal(
            tags, [["", "realign"], ["miss", ""], ["regrasp", "drop"], ["", ""]]
        )
        with self.assertRaises(ValueError):
            recovery_signals(student[:15], windows)

    def test_normal_transitions_and_corrective_reversals(self):
        for sequence in (
            ["clear", "approach", "descend", "close", "lift", "hold", "lift"],
            [
                "park",
                "approach",
                "descend",
                "close",
                "raise",
                "carry",
                "lower",
                "release",
                "retreat",
                "done",
            ],
        ):
            for before, after in itertools.pairwise(sequence):
                self.assertFalse(recovery_kind(before, after))
        self.assertEqual(recovery_kind("raise", "close"), "reclose")
        self.assertEqual(recovery_kind("lower", "carry"), "realign")
        self.assertEqual(recovery_kind("hold", "clear"), "drop")
        self.assertEqual(recovery_kind("release", "approach"), "regrasp")
        self.assertFalse(recovery_kind("close", "park"))

    def test_repeated_realignment_does_not_drown_out_retries(self):
        windows = np.full((80, 5, 1), "approach")
        tags = np.full((80, 1), "realign")
        tags[5:25] = "drop"
        tags[41] = "miss"
        ids = choose(
            windows, np.random.default_rng(0), task="lift", recovery=tags, budget=4
        )
        self.assertIn(41, ids)
        self.assertEqual(set(tags[ids, 0]), {"miss", "drop"})


@unittest.skipUnless(find_spec("torch"), "install the policy extra")
class StreamedCollectionTest(unittest.TestCase):
    def test_student_only_replay_and_masked_targets_for_every_task(self):
        from so101.evaluation.rollouts import make_env
        from so101.trainer.streamed import (
            gather_policy,
            label_and_save,
            rollout,
            sample_episode,
        )

        class Student:
            device = "cpu"

            def predict_chunk(self, batch):
                self.inputs = set(batch)
                return batch["joints"][:, -1:].repeat(1, 5, 1)

        overrides = ["max_steps=12"]
        for task, arms in ARMS.items():
            with self.subTest(task=task), TemporaryDirectory() as folder:
                student = Student()
                env = make_env(task, overrides)
                try:
                    data = rollout(env, student, 7, binary_gripper=True)
                finally:
                    env.close()
                self.assertEqual(student.inputs, {"rgb", "joints"})
                self.assertFalse(np.array_equal(data["commands"][0], data["refs"][0]))
                path = Path(folder) / "7.npz"
                label_and_save(path, data, overrides=overrides)
                with np.load(path) as f:
                    np.testing.assert_array_equal(f["arms"], arms)
                    np.testing.assert_array_equal(f["steps"], [0, 5, 10])
                    np.testing.assert_array_equal(f["mask"].sum(1), [12, 7, 2])
                    self.assertEqual(f["actions"].shape, (3, 30, 6 * len(arms)))
                    self.assertEqual(f["joints"].shape, (3, 3, 6 * len(arms)))
                    self.assertEqual(f["rgb"].shape, (3, 2, len(arms) + 1, 3, 144, 192))
                    self.assertEqual(f["close_intents"].shape, (3, 30, len(arms)))
                    self.assertFalse(f["close_intents"][~f["mask"]].any())
                    self.assertTrue((f["chunk_phases"][~f["mask"]] == "").all())
                    np.testing.assert_array_equal(
                        f["all_phase_windows"], f["chunk_phases"][:, :5]
                    )
                    np.testing.assert_array_equal(
                        f["student_phases"][::5], f["chunk_phases"][:, 0]
                    )
                with self.assertRaisesRegex(ValueError, "Incompatible"):
                    gather_policy(
                        student, folder, [7], 1, task=task, binary_gripper=False
                    )
                data["states"][0, -1] += 1
                with self.assertRaisesRegex(RuntimeError, "replay diverged"):
                    sample_episode(data, overrides=overrides)
