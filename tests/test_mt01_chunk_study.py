"""Numerical execution tests only. No robot, camera, or renderer."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from scripts.mt01_action_chunks import LiftChunks
from scripts.mt01_chunk_study import ChunkExecution, history_steps, rephase
from scripts.mt01_course_policy import DummyPolicy, DummyPolicyConfig
from scripts.mt01_grasp_study import events


def schedule(n):
    sent = np.arange(n) * .045
    costs = np.where(np.arange(n) % 5 == 0, .026, .001)
    ages = np.column_stack((np.arange(n) * .001, np.full(n, .015)))
    return SimpleNamespace(times=np.column_stack((sent - costs, sent)), stride=5,
                           command_ages=ages, ages=ages[::5])


def observation(i):
    image = np.full((480, 640, 3), i, dtype=np.uint8)
    q = np.array([3, -6, 31, 65, 5, 40 + i / 10], np.float32)
    return dict(state={"right_arm": q}, prompt="lift the cube", images={"front": image, "wrist": image})


class ChunkStudy(unittest.TestCase):
    def test_streaming_21_matches_simulation_and_preserves_history(self):
        source = DummyPolicy(DummyPolicyConfig())
        stream = LiftChunks(source, 21)
        sim = ChunkExecution(21)
        sim.prepare(source, schedule(45))
        samples = []
        seen = []
        def capture(_model, args):
            seen.append(args[0][0, :, 0, 0, 0, 0].tolist())

        hook = source.model.register_forward_pre_hook(capture)
        self.addCleanup(hook.remove)
        for i in range(45):
            obs = observation(i)
            if stream.needs_frame():
                samples.append(i)
            np.testing.assert_array_equal(stream.get_action(obs), sim.get_action(obs))
            self.assertEqual(stream.close, sim.close)
        self.assertEqual(samples, [0, 6, 11, 16, 21, 27, 32, 37, 42])
        self.assertEqual(seen[::2], [[0] * 4, [6, 11, 16, 21], [27, 32, 37, 42]])
        self.assertEqual(source.stride, 5)

    def test_five_commands_reproduce_original_model_and_decoder(self):
        source = DummyPolicy(DummyPolicyConfig())
        runner = ChunkExecution(5)
        run = schedule(24)
        samples = runner.prepare(source, run)
        self.assertEqual(events(run, "recorded", 0), events(run, "recorded", 0, sample_steps=samples))
        for i in range(len(run.times)):
            obs = observation(i)
            expected = source.get_action(obs)
            np.testing.assert_array_equal(runner.get_action(obs), expected)
            self.assertEqual(source.close, runner.close)
        self.assertEqual(runner.plans, 5)
        self.assertEqual(source.stride, 5)

    def test_eighth_action_and_original_lookback(self):
        plan = torch.zeros(1, 30, 1, 6)
        plan[..., 5] = -1
        plan[:, 7, :, 5] = 1
        source = SimpleNamespace(model=Mock(return_value=(plan,)), stride=5, tasks=["lift"],
                                 bounds=(np.full(6, -100), np.full(6, 100), np.full(6, 100)),
                                 grip=Mock())
        source.grip.target.side_effect = lambda prev, q, *, close, step: 20 if close else 46
        runner = ChunkExecution(8)
        run = schedule(25)
        indices = runner.prepare(source, run)
        self.assertIn(3, indices)
        self.assertNotIn(4, indices)
        used = [runner.get_action(observation(i))[5] for i in range(25)]
        np.testing.assert_array_equal(np.flatnonzero(np.array(used) == 20), [7, 15, 23])
        self.assertEqual(source.grip.target.call_count, 25)
        self.assertEqual(source.model.call_count, 4)
        for j, call in enumerate(source.model.call_args_list):
            image, state, _ = call.args
            idx = np.array(history_steps(j * 8, 5))
            np.testing.assert_array_equal(image[0, :, 0, 0, 0, 0], idx)
            np.testing.assert_allclose(state[0, :, 0, 5], 40 + idx / 10)
            np.testing.assert_array_equal(state[0, :, 0, 6], (idx > 0) & (idx % 8 == 0))
        self.assertEqual(history_steps(16, 5), (1, 6, 11, 16))
        self.assertEqual(history_steps(8, 5), (0, 0, 3, 8))
        timeline = events(run, "recorded", 0, sample_steps=indices)
        tick = next(t for t, kind, v, i in timeline if kind == 0 and v == 0 and i == 16)
        self.assertEqual(tick, round(240 * run.times[16, 0]) - round(240 * .016))

    def test_timing_control_preserves_post_send_wait(self):
        times = schedule(38).times
        np.testing.assert_array_equal(rephase(times, 5, 5), times)
        changed = rephase(times, 5, 8)
        np.testing.assert_allclose(changed[1:, 0] - changed[:-1, 1], times[1:, 0] - times[:-1, 1])
        np.testing.assert_allclose(changed[:, 1] - changed[:, 0], np.where(np.arange(38) % 8, .001, .026))
        slower = rephase(times, 5, 8, plan_ms=40)
        np.testing.assert_allclose(slower[0], times[0])
        np.testing.assert_allclose(slower[8::8, 1] - slower[8::8, 0], .04)
        for k in (4, 31):
            with self.assertRaises(ValueError):
                ChunkExecution(k)
