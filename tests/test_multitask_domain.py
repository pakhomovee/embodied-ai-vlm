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
        self.assertEqual(first["latency"], 2)
        self.assertEqual(len(first["cameras"]), 3)
        legacy, x, y, old_offsets = setup("sort", seed, profile="legacy")
        np.testing.assert_allclose(a - 1, 3*(x - 1))
        np.testing.assert_allclose(b, 3*y)
        np.testing.assert_allclose(legacy.station.layout.table_rgb, [.735704855, .747797015, .715902072])
        for view, values in old_offsets.items():
            ratios = (15/8, 5/2) if view == "front" else (5/2, 10/1.5)
            np.testing.assert_allclose(offsets[view], np.array(values) * np.repeat(ratios, 3))
        self.assertNotEqual(offsets["left_wrist"], offsets["right_wrist"])
        self.assertFalse(legacy.domain["physics"])
        self.assertEqual(first, setup("sort", seed, physics=True)[0].domain)
        env, a, b, offsets = setup("sort", seed, profile="course")
        self.assertTrue((a == 1).all() and (b == 0).all())
        self.assertFalse(any(any(x) for x in offsets.values()))
        self.assertFalse(env.domain["cameras"] or env.domain["physics"])

    def test_wide_profiles(self):
        seed = 5440003
        env, a, b, offsets = setup("sort", seed, profile="sim2real")
        params = env.domain
        visual, x, y, mounts = setup("sort", seed, profile="visual_dr")
        self.assertEqual(mounts, offsets)
        self.assertTrue((x == 1).all() and (y == 0).all())
        self.assertFalse(visual.domain["physics"])
        self.assertEqual(visual.domain["cameras"], params["cameras"])
        stress, x, y, mounts = setup("sort", seed, profile="stress")
        self.assertEqual(mounts, offsets)
        np.testing.assert_allclose(x - 1, 4/3*(a - 1))
        np.testing.assert_allclose(y, 4/3*b)
        for key in ("mass", "stiffness", "damping", "cube_friction", "jaw_friction", "table_friction", "focal"):
            np.testing.assert_allclose(np.array(stress.domain[key])-1, 1.5*(np.array(params[key])-1))
        self.assertEqual(stress.domain["cameras"], domain.camera_effects(seed, 3, "stress"))

    def test_randomized_block(self):
        samples = []
        for seed in range(5440000, 5440200):
            env, a, b, offsets = setup("sort", seed)
            samples.append((a, b, offsets, env.domain))
        self.assertEqual(sum(not d["physics"] for _, _, _, d in samples), 50)
        self.assertEqual(sum(not d["cameras"] for _, _, _, d in samples), 50)
        self.assertEqual(sum(not b.any() for _, b, _, _ in samples), 50)
        for view in ("front", "left_wrist", "right_wrist"):
            values = np.array([o[view] for _, _, o, _ in samples])
            bounds = np.repeat((.015, 5) if view == "front" else (.005, 10), 3)
            self.assertTrue((abs(values) <= bounds).all())
            self.assertTrue((values.max(0) > .9*bounds).all())
            self.assertTrue((values.min(0) < -.9*bounds).all())
        physics = [d for _, _, _, d in samples if d["physics"]]
        self.assertEqual({d["latency"] for d in physics}, {0, 1, 2})
        for key, span in (("mass", .3), ("jaw_friction", .3), ("table_friction", .3),
                          ("cube_friction", .3), ("stiffness", .2), ("damping", .2)):
            values = np.array([d[key] for d in physics])
            self.assertTrue((abs(values-1) <= span).all())
            self.assertLess(values.min(), 1-.9*span)
            self.assertGreater(values.max(), 1+.9*span)

    def test_sensor_streams(self):
        rgb = np.full((3, 30, 40, 3), 120, np.uint8)
        effects = domain.camera_effects(5, 3)
        frame = domain.corrupt(rgb, effects, 5, 30)
        np.testing.assert_array_equal(frame, domain.corrupt(rgb, effects, 5, 30))
        self.assertFalse(np.array_equal(frame, domain.corrupt(rgb, effects, 5, 31)))
        self.assertTrue((rgb == 120).all())

    def test_exposure_lut_matches_float32_pipeline(self):
        levels = np.arange(256, dtype=np.uint8).reshape(1, 16, 16, 1)
        rgb = np.repeat(levels, 3, axis=-1)
        for exposure in (.65, 1., 1.35):
            settings = dict(balance=[.82, 1., 1.18], exposure=exposure, blur=0., sigma=0., jpeg=0)
            gain = np.array(settings["balance"], np.float32)*exposure
            values = rgb*gain
            values /= 1 + np.maximum(gain-1, 0)*(rgb.astype(np.float32)/255)
            expected = np.clip(np.rint(values), 0, 255).astype(np.uint8)
            np.testing.assert_array_equal(domain.corrupt(rgb, [settings], 25, 2), expected)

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
        for seed, profile, delay in ((5440001, "sim2real", 1), (5440003, "sim2real", 2),
                                     (5440009, "stress", 3)):
            with self.subTest(delay=delay):
                env, *_ = setup("sort", seed, physics=True, profile=profile)
                try:
                    env.reset(seed=seed)
                    self.assertEqual(env.domain["latency"], delay)
                    initial = env.pending_targets[0].copy()
                    commands, snapshots = [], {}
                    for step in range(5):
                        action = initial.copy()
                        action[0] += step + 1
                        info = env.step(action)[-1]
                        expected = commands[step-delay] if step >= delay else initial
                        np.testing.assert_array_equal(info["executed_action"], expected)
                        commands.append(info["applied_action"])
                        snapshots[step+1] = branch_state(env), _score_snapshot(env)
                    for n, (state, score) in snapshots.items():
                        env.reset(seed=seed)
                        _replay_physics(env, np.array(commands[:n]), score)
                        np.testing.assert_array_equal(branch_state(env), state)
                finally:
                    env.close()
