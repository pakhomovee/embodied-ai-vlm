"""Checks for the optional TA motor model. No demonstration files needed."""

import unittest
from importlib.util import find_spec

import numpy as np

if find_spec("torch"):
    import torch

    from scripts.replay_ta_fixed import replay_env
    from so101.simulator.motor_response import SimDriver, _CausalActuator


@unittest.skipUnless(find_spec("torch"), "requires the policy extra")
class MotorResponseTest(unittest.TestCase):
    def test_calibration_and_independent_history(self):
        # Predictions from the original streaming driver for a fixed command ramp.
        cases = (
            [4.79451, -58.76464, 61.01558, 46.10510, -3.52290, 36.25],
            [
                4.89143,
                -58.86127,
                61.25547,
                46.31347,
                -3.56100,
                36.25,
                7.57756,
                -55.35339,
                64.40755,
                49.50907,
                0.26678,
                43.75,
            ],
        )
        for n, expected in enumerate(cases, 1):
            initial = np.tile([5.0, -60, 60, 45, -5, 30], (n, 1))
            rng = torch.random.get_rng_state()
            first = _CausalActuator(initial)
            other = _CausalActuator(initial)
            self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
            for i in range(1, 6):
                target = initial + np.arange(6 * n).reshape(n, 6) * i / 4
                pred = first.predict(target)
                if i == 1:
                    start = pred
                    first_target = target
            np.testing.assert_allclose(pred.ravel(), expected, atol=2e-5)
            np.testing.assert_array_equal(other.predict(first_target), start)

    def test_tasks_and_clock(self):
        for task in ("lift", "stack", "sort"):
            with self.subTest(task=task):
                env = replay_env(task, None, "station_8490", wrist_fit=True)
                self.addCleanup(env.close)
                env.capture_images = False
                env.config.max_steps = 1
                with self.assertRaises(RuntimeError):
                    SimDriver(env)
                obs, _ = env.reset(seed=42)
                action = np.concatenate(list(obs["state"].values()))
                driver = SimDriver(env)
                for invalid in (action[:-1], action * np.nan):
                    with self.assertRaises(ValueError):
                        driver.step(invalid)
                self.assertEqual(env.steps, 0)
                ticks = []
                obs, reward, done, timeout, info = driver.step(
                    action,
                    observe_tick=lambda metrics, tick, log=ticks: log.append(tick),
                )
                self.assertEqual(ticks, list(range(1, 9)))
                self.assertEqual(
                    (reward, done, timeout, info["reason"]), (0, False, True, "timeout")
                )
                self.assertEqual(len(info["applied_action"]), len(action))
                self.assertEqual(len(obs["state"]), len(env.arms))
                with self.assertRaises(RuntimeError):
                    driver.step(action)
                env.close()

    def test_reject_stale_driver_and_incompatible_timing(self):
        env = replay_env("lift", None, "station_8490", wrist_fit=True)
        self.addCleanup(env.close)
        env.capture_images = False
        env.reset(seed=42)
        stale = SimDriver(env)
        obs, _ = env.reset(seed=42)
        target = obs["state"]["right_arm"]
        with self.assertRaises(RuntimeError):
            stale.step(target)
        env.camera_buffer = object()
        with self.assertRaises(ValueError):
            SimDriver(env)
        env.camera_buffer = None
        driver = SimDriver(env)
        env.step(target)
        with self.assertRaises(RuntimeError):
            driver.step(target)
