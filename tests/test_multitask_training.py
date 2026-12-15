"""Check that speedups preserve clocks, causal histories and labels."""

import json
from collections import Counter
from importlib.util import find_spec
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from so101.data.multitask_windows import TASKS, prepare_bc


class TestWindows(TestCase):
    @skipUnless(find_spec("torch"), "install policy extra")
    def test_failure_and_recovery_weighting_only_for_corrections(self):
        from so101.trainer.multitask import WindowPool

        with TemporaryDirectory() as folder:
            paths = []
            for i, reason in enumerate(("success", "timeout", "fall")):
                p = Path(folder) / f"{reason}.npy"
                paths.append(p)
                np.save(p, np.arange(2 * i, 2 * i + 2))
                np.savez(
                    p.with_suffix(".npz"),
                    row=json.dumps({"reason": reason}),
                    recovery=[["", ""], ["drop", "regrasp"]],
                )

            def draws(priority, count):
                pool = WindowPool(paths, prioritize_corrections=priority)
                stream = pool.draw(np.random.default_rng(42))
                return [int(row) for _, row in islice(stream, count)]

            self.assertEqual(sorted(draws(False, 6)), list(range(6)))
            expected = dict(enumerate([1, 2, 2, 3, 2, 3]))
            weighted = draws(True, sum(expected.values()))
            self.assertEqual(weighted, draws(True, sum(expected.values())))
            self.assertEqual(Counter(weighted), expected)

    def test_history_masks_and_storage(self):
        t = np.arange(18, dtype=np.float32)
        mask = np.ones((18, 2, 1), bool)
        data = {
            "states": np.broadcast_to(t[:, None, None], (18, 1, 6)),
            "previous_close": (t[:, None] % 2 == 1),
            "close_intents": (t[:, None] % 2 == 0),
            "actions": np.broadcast_to(t[:, None, None], (18, 1, 6)),
            "grasp": np.zeros((18, 1, 1), bool),
            "visible": mask,
            "xy": np.zeros((18, 2, 1, 2)),
            "rgb": np.broadcast_to(
                t.astype(np.uint8)[:, None, None, None, None], (18, 2, 3, 144, 192)
            ),
        }
        meta = {
            "reason": "success",
            "split": "train",
            "binary_gripper": True,
            "task": "lift",
            "steps": 18,
        }
        with (
            TemporaryDirectory() as folder,
            patch(
                "so101.data.multitask_windows.load_episode", return_value=(meta, data)
            ),
        ):
            path = prepare_bc((None, Path(folder) / "bc.npy"))
            rows = np.load(path)
            np.testing.assert_array_equal(rows["frame"][6], [0, 0, 1, 6])
            np.testing.assert_array_equal(rows["states"][17, :, 0, 0], [2, 7, 12, 17])
            np.testing.assert_array_equal(rows["states"][17, :, 0, -1], [0, 1, 0, 1])
            np.testing.assert_array_equal(rows["mask"].sum(1), 18 - t)
            self.assertFalse(rows["visible"][:, :, 1].any())
            self.assertTrue(rows["visible"][:, :, 0].all())
            self.assertEqual(rows["target"][7, 5, 0, 0], 12)
            self.assertEqual(rows["target"][7, 5, 0, 5], 1)
            if find_spec("torch"):
                from so101.trainer.multitask import _load

                batch = _load([(path.with_suffix(".rgb"), rows[6])], 1, False)
                np.testing.assert_array_equal(
                    batch["rgb"][0, :, 0, 0, 0, 0], [0, 0, 1, 6]
                )

    def test_full_rollout_schedule(self):
        from scripts.train_multitask import options

        args = options(["--output", "unused"])
        self.assertFalse(args.smoke)
        self.assertEqual((args.bc_per_task, args.student_per_task), (1000, 200))
        self.assertEqual((args.rounds, args.updates), (10, 750))
        self.assertEqual(args.updates // (args.student_per_task // args.block), 150)
        override = options(["--output", "unused", "--student-per-task", "40"])
        self.assertEqual((override.bc_per_task, override.student_per_task), (1000, 40))

    def test_full_task_deadlines_and_randomization(self):
        from so101.trainer.fast_env import _nominal, setup

        for i, task in enumerate(TASKS):
            first = 5_080_000 + i * 10_000
            for physics, training in ((False, True), (True, True), (False, False)):
                env, *_ = setup(task, first, physics=physics, training=training)
                self.assertEqual(env.config.max_steps, 1350)
            flags = _nominal(first // 200)
            self.assertEqual(flags.shape, (200, 2))
            np.testing.assert_array_equal(flags.sum(0), [50, 50])

    def test_scorers_match_on_expert_trajectory(self):
        from so101.trainer.fast_env import setup
        from so101.trainer.parallel import (
            EXPERTS,
            _targets,
            branch_state,
            feasible_command,
        )

        for task in ("stack", "sort"):
            seed = 3100001
            native, a, b, _ = setup(task, seed, physics=True, training=False)
            fast, *_ = setup(task, seed, physics=True)
            try:
                obs, _ = native.reset(seed=seed)
                fast.reset(seed=seed)
                previous = np.stack(list(obs["state"].values()))
                expert = EXPERTS[task](_targets(), binary_gripper=True)
                while not native.done:
                    action = expert.act(native, previous.ravel()).reshape(-1, 6)
                    previous = feasible_command(action, previous, _targets(), a, b)
                    info = native.step(previous.ravel())[-1]
                    other = fast.step(previous.ravel())[-1]
                    self.assertEqual(info["reason"], other["reason"])
                    np.testing.assert_array_equal(
                        branch_state(native), branch_state(fast)
                    )
                self.assertEqual(info["reason"], "success")
            finally:
                native.close()
                fast.close()


@skipUnless(find_spec("torch"), "install policy extra")
class TestActor(TestCase):
    def test_cached_history_matches_complete_forward(self):
        import torch

        from so101.policy.multitask import MultitaskPolicy
        from so101.trainer.multitask import BatchPolicy

        torch.set_num_threads(1)
        model = MultitaskPolicy(False).eval()
        rng = np.random.default_rng(22)
        policy = BatchPolicy(model)
        with torch.inference_mode():
            for arms in (1, 2):
                frames, states = [], []
                for step in (0, 5, 10, 15, 20, 0):
                    frame = rng.integers(0, 256, (arms + 1, 144, 192, 3), np.uint8)
                    state = rng.normal(size=(arms, 7)).astype(np.float32)
                    frames = frames[-3:] + [frame] if step else [frame] * 4
                    states = states[-3:] + [state] if step else [state] * 4
                    got = policy([(0, arms, step, frame, state)])
                    pred, xy, grasp = model(
                        torch.from_numpy(np.stack(frames)[None]),
                        torch.from_numpy(np.stack(states)[None]),
                        torch.tensor([arms]),
                    )
                    self.assertEqual(tuple(pred.shape), (1, 30, arms, 6))
                    self.assertEqual(tuple(xy.shape), (1, arms + 1, 2, 2))
                    self.assertEqual(tuple(grasp.shape), (1, arms, 2))
                    np.testing.assert_allclose(got, pred[:, :5], atol=2e-5)

    def test_task_and_source_balance(self):
        from so101.trainer.multitask import batches

        class Pool:
            def __init__(self, label):
                self.label = label

            def draw(self, rng):
                while True:
                    yield self.label

        mix = [
            (n, {t: Pool((s, t)) for t in TASKS}) for s, n in enumerate((32, 16, 16))
        ]
        counts = {t: 0 for t in TASKS}
        for single, dual in batches(mix, 3, 44):
            batch = single + dual
            self.assertTrue(all(t == "sort" for _, t in dual))
            self.assertEqual(np.bincount([s for s, _ in batch]).tolist(), [32, 16, 16])
            for _, t in batch:
                counts[t] += 1
        self.assertEqual(list(counts.values()), [64] * 3)

    def test_masks_and_first_five_weight(self):
        import torch

        from so101.policy.multitask import MultitaskPolicy

        model = MultitaskPolicy(False)
        pred = torch.zeros(2, 30, 1, 6)
        pred[:, :5, 0, :5] = model.scale[:5]
        mask = torch.ones(2, 30, dtype=torch.bool)
        mask[1, 5:] = False
        batch = {
            "mask": mask,
            "target": torch.zeros_like(pred),
            "visible": torch.zeros(2, 2, 2, dtype=torch.bool),
            "xy": torch.ones(2, 2, 2, 2),
            "grasp": torch.zeros(2, 1, 2),
            "object_mask": torch.tensor([[True, False]] * 2),
            "rgb": None,
            "states": None,
            "task": None,
        }
        batch["target"][1, 5:] = 100
        grasp = torch.tensor([[[0.0, 100.0]]] * 2)
        with patch.object(
            model, "forward", return_value=(pred, torch.zeros_like(batch["xy"]), grasp)
        ):
            got = model.losses(batch)
        np.testing.assert_allclose(got[:, 0], [0.4, 1.0], atol=1e-6)
        np.testing.assert_allclose(got[:, [1, 3]], np.log(2), atol=1e-6)
        self.assertTrue((got[:, 2] == 0).all())

    def test_graph_uses_new_snapshot(self):
        import torch

        from so101.policy.multitask import MultitaskPolicy
        from so101.trainer.multitask import BatchPolicy

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            self.skipTest("requires BF16 CUDA")
        model = (
            MultitaskPolicy(False)
            .to(device="cuda", memory_format=torch.channels_last)
            .eval()
        )
        policy = BatchPolicy(model)

        def get(arms, count):
            for step in (0, 5):
                out = policy(
                    [
                        (
                            i,
                            arms,
                            step,
                            np.zeros((arms + 1, 144, 192, 3), np.uint8),
                            np.zeros((arms, 7), np.float32),
                        )
                        for i in range(count)
                    ]
                )
            return out[..., 5]

        sizes = [(1, 1), (1, 3), (2, 1), (2, 2)]
        initial = [get(*s) for s in sizes]
        with torch.no_grad():
            model.actions.bias[5].add_(2.0)
        torch.cuda.synchronize()
        for size, first in zip(sizes, initial, strict=True):
            np.testing.assert_allclose(get(*size) - first, 2, atol=0.02)
