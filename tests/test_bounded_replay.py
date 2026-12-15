"""Regression checks for bounded replay, sparse teacher traces and scorer state."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from so101.expert.sampling import ARMS, BUDGET, CANDIDATE_BUDGET, STRIDE, shortlist


class ShortlistTests(TestCase):
    def test_live_recovery_is_not_backdated(self):
        student = np.full((1348, 2), "approach", dtype="U12")
        student[:13, 0] = "close"
        student[1078, 1] = "release"
        for seed in range(10):
            ids = shortlist(student, seed, "sort")
            np.testing.assert_array_equal(ids, shortlist(student, seed, "sort"))
            self.assertEqual(len(ids), CANDIDATE_BUDGET)
            self.assertTrue((np.diff(ids) > 0).all())
            # Miss at tick 13 belongs to decision 3. Preserve the brief release
            # at decision 215 and the return to pickup at decision 216.
            self.assertTrue({3, 215, 216}.issubset(ids))
        self.assertEqual(len(shortlist(student, 10, "sort", None)), 270)
        with self.assertRaises(ValueError):
            shortlist(student, 10, "sort", BUDGET - 1)


@skipUnless(find_spec("torch"), "install the policy extra")
class ReplayTests(TestCase):
    def test_long_episode_keeps_absolute_indices_and_transfers_only_candidates(self):
        from so101.trainer import streamed as s

        steps = np.arange(0, 1350, STRIDE)
        student = np.full((1350, 2), "approach", dtype="U12")
        student[444:450, 0] = "release"
        data = {
            "task": "sort",
            "seed": 47,
            "binary_gripper": True,
            "steps": steps,
            "commands": np.zeros((1350, 12)),
            "refs": np.zeros((len(steps), 12)),
            "states": np.arange(len(steps)),
            "reason": "timeout",
            "student_phases": student,
            "rgb": steps,
            "joints": steps + 1,
        }
        pending = s._prepare_replay(data, CANDIDATE_BUDGET)
        self.assertEqual(len(pending["rgb"]), CANDIDATE_BUDGET)
        expected = s.JointTargets(**s.TARGET_CFG).label(np.zeros(6))

        def labels(*args, candidates, **kwargs):
            n = len(candidates)
            self.assertEqual(n, CANDIDATE_BUDGET)
            phases = np.repeat(student[steps[candidates], None], s.HORIZON, axis=1)
            phases[3, 2:, 1] = "close"
            a = np.tile(expected, (n, s.HORIZON, 2))
            a[:, 1, 0] = candidates
            return a, np.ones((n, s.HORIZON), bool), phases, phases == "close"

        with patch.object(s, "label_episode", side_effect=labels):
            saved = s.sample_episode(pending)
        ids = saved["steps"] // STRIDE
        self.assertEqual(len(ids), BUDGET)
        self.assertIn(pending["candidate_ids"][3], ids)
        self.assertTrue(saved["replayed"][ids].all())
        self.assertTrue((saved["all_phase_windows"][~saved["replayed"]] == "").all())
        np.testing.assert_array_equal(saved["rgb"], saved["steps"])
        np.testing.assert_array_equal(saved["joints"], saved["steps"] + 1)
        np.testing.assert_array_equal(saved["actions"][:, 1, 0], ids)
        np.testing.assert_array_equal(
            saved["close_intents"], saved["chunk_phases"] == "close"
        )

    def test_exact_labels_around_contact_and_terminal_dwell(self):
        for task, arms in ARMS.items():
            with self.subTest(task=task):
                self._check_task(task, arms)

    def _check_task(self, task, arms):
        from so101.trainer import streamed as s

        seed = 3100001
        env = s.make_env(task)
        env.capture_images = False
        commands, states, steps = [], [], []
        try:
            obs, _ = env.reset(seed=seed)
            previous = np.concatenate([obs["state"][side + "_arm"] for side in arms])
            expert = s.EXPERTS[task](
                s.JointTargets(**s.TARGET_CFG), binary_gripper=True
            )
            while not env.done:
                if env.steps % STRIDE == 0:
                    steps.append(env.steps)
                    states.append(s.branch_state(env))
                previous = expert.act(env, previous)
                commands.append(previous)
                info = env.step(previous)[-1]
            self.assertEqual(info["reason"], "success")
        finally:
            env.close()
        ids = np.array([0, len(steps) // 2, len(steps) - 2, len(steps) - 1])
        steps, states = np.array(steps), np.array(states)

        def label(queries, candidates=None):
            return s.label_episode(
                seed,
                commands,
                steps[queries],
                states[queries],
                s.HORIZON,
                s.TARGET_CFG,
                (),
                task=task,
                trace=True,
                binary_gripper=True,
                candidates=candidates,
            )

        exhaustive = label(ids)
        fast = label(slice(None), ids)
        for a, b in zip(exhaustive, fast, strict=True):
            np.testing.assert_array_equal(a, b)
        self.assertLess(fast[1][-1].sum(), s.HORIZON)
        # Even a skipped student boundary is verified on the scoring pass.
        states[1, 0] += 1
        with self.assertRaisesRegex(RuntimeError, "replay diverged"):
            label(slice(None), ids)
