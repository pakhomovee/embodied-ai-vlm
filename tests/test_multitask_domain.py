import unittest

import numpy as np

from so101.data import domain
from so101.data.expert_bc import feasible_command, initial_command
from so101.expert.branches import _replay_physics, _score_snapshot, branch_state
from so101.trainer.fast_env import setup
from so101.trainer.parallel import _targets


class DomainTests(unittest.TestCase):
    def test_seeded_profiles(self):
        seed = 5440003
        env, a, b, offsets = setup("sort", seed, profile="sim2real")
        first = env.domain
        self.assertEqual(first["latency"], 1)
        self.assertEqual(len(first["cameras"]), 3)
        legacy, x, y, old_offsets = setup("sort", seed, profile="legacy")
        np.testing.assert_allclose(a - 1, 2*(x - 1))
        np.testing.assert_allclose(b, 2*y)
        self.assertEqual(offsets, old_offsets)
        self.assertFalse(legacy.domain["physics"])
        self.assertEqual(first, setup("sort", seed, physics=True)[0].domain)
        env, a, b, offsets = setup("sort", seed, profile="course")
        self.assertTrue((a == 1).all() and (b == 0).all())
        self.assertFalse(any(any(x) for x in offsets.values()))
        self.assertFalse(env.domain["cameras"] or env.domain["physics"])

    def test_sensor_streams(self):
        rgb = np.full((3, 30, 40, 3), 120, np.uint8)
        effects = domain.camera_effects(5, 3)
        frame = domain.corrupt(rgb, effects, 5, 30)
        np.testing.assert_array_equal(frame, domain.corrupt(rgb, effects, 5, 30))
        self.assertFalse(np.array_equal(frame, domain.corrupt(rgb, effects, 5, 31)))
        self.assertTrue((rgb == 120).all())

    def test_contact_at_reset(self):
        env, a, b, _ = setup("stack", 5490061, physics=True)
        try:
            obs, _ = env.reset(seed=5490061)
            measured = np.stack(list(obs["state"].values()))
            q = initial_command(measured, _targets(), a, b)
            np.testing.assert_allclose(q, feasible_command(q, q, _targets(), a, b))
        finally:
            env.close()

    def test_pending_command_replay(self):
        seed = 5440003
        env, *_ = setup("sort", seed, physics=True)
        try:
            obs, _ = env.reset(seed=seed)
            initial = env.pending_target.copy()
            self.assertIsNotNone(initial)
            commands = []
            for step in range(4):
                action = initial.copy()
                action[0] += step + 1
                info = env.step(action)[-1]
                np.testing.assert_array_equal(info["executed_action"], commands[-1] if commands else initial)
                commands.append(info["applied_action"])
            state, score = branch_state(env), _score_snapshot(env)
            env.reset(seed=seed)
            _replay_physics(env, np.array(commands), score)
            np.testing.assert_array_equal(branch_state(env), state)
        finally:
            env.close()
