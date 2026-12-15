"""Left-mounted sensors, independent shuffles and shared five-step rollouts."""
from importlib.util import find_spec
from unittest import TestCase, skipUnless

import numpy as np

from so101.trainer.fast_env import setup


class MountTest(TestCase):
    def test_side_and_pinch_direction(self):
        for profile, sign in (("legacy", -1), ("course", -1), ("sim2real", 1), ("visual_dr", 1), ("stress", 1)):
            env, *_ = setup("sort", 5440002, profile=profile, physics=True)
            try:
                env.reset(seed=5440002)
                for side in env.arms:
                    links = {link.name: link.entity for link in getattr(env.world, side).links}
                    local = links["gripper_link"].pose.inv() * links["camera_link"].pose
                    np.testing.assert_allclose(local.p, [0, sign*.0383, -.068], atol=1e-6)
                    axis = local.to_transformation_matrix()[:3, 0]
                    self.assertLess(axis[1]*sign, 0)
                    if sign == 1:
                        target = [.018, 0, -.105] - local.p
                        self.assertGreater(axis @ target / np.linalg.norm(target), .98)
            finally:
                env.close()


@skipUnless(find_spec("torch"), "install policy extra")
class EnsembleTest(TestCase):
    def test_actual_history_and_one_member_for_both_arms(self):
        import torch
        from so101.trainer.ensemble import EnsemblePolicy

        class Member(torch.nn.Module):
            def __init__(self, index):
                super().__init__()
                self.register_parameter("index", torch.nn.Parameter(torch.tensor(float(index))))

            def images(self, frames):
                return frames[:, :, 0, 0, 0, 0]

            def decode(self, features, states, task, aux):
                result = torch.zeros(1, 30, 2, 6)
                result[:, :, :, 0] = self.index
                result[:, :4, :, 1] = features[:, :, None]
                result[:, :4, :, 2] = states[..., 6]
                return result

        policy = EnsemblePolicy([Member(i) for i in range(3)], 42)
        traces = []
        for slot in (0, 1):
            policy.start_episode(slot, 123)
            # Reuse one mutable slot just like the worker's shared buffer.
            frame = np.zeros((3, 1, 1, 3), np.uint8)
            for i in range(16):
                frame.fill(i)
                state = np.zeros((2, 7), np.float32)
                state[:, 6] = [i % 2, 1 - i % 2]
                out = policy([(slot, 2, i*5, frame, state)])[0]
                self.assertEqual(out.shape, (5, 2, 6))
                self.assertTrue((out[:, :, 0] == policy.choices[slot][-1]).all())
                history = np.arange(i-3, i+1).clip(0)
                np.testing.assert_array_equal(out[:4, 0, 1], history)
                np.testing.assert_array_equal(out[:4, 0, 2], history % 2)
                np.testing.assert_array_equal(out[:4, 1, 2], 1-history % 2)
            traces.append(policy.choices[slot])
        self.assertEqual(traces[0], traces[1])
        self.assertEqual(set(traces[0]), {0, 1, 2})

    def test_shuffle_resume(self):
        from so101.trainer.multitask import interleaved_batches

        class Pool:
            def draw(self, rng):
                while True:
                    yield from rng.permutation(101)

        sources = [(64, {task: Pool() for task in ("lift", "stack", "sort")})]
        seeds = [42, 10000042, 20000042]
        full = list(interleaved_batches(sources, seeds, 5))
        self.assertEqual(len(full), 15)
        self.assertNotEqual(full[0], full[1])
        self.assertNotEqual(full[1], full[2])
        self.assertEqual(full[6:], list(interleaved_batches(sources, seeds, 5, 2)))
