"""Tracking regressions that do not depend on access to TA recordings."""

import json
import unittest
from importlib.util import find_spec

import numpy as np

if find_spec("torch"):
    import torch

    from scripts import replay_ta_fixed as replay
    from scripts.fit_motor_tracking import SPLIT, sequence
    from so101.simulator.motor_response import SimDriver, _CausalActuator


@unittest.skipUnless(find_spec("torch"), "requires the policy extra")
class TrackingTest(unittest.TestCase):
    def test_split_excludes_all_evaluation_episodes(self):
        manifest = json.loads(SPLIT.read_text())
        for task, count in (("lift", 50), ("stack", 100), ("sort", 100)):
            rows = manifest[task]
            self.assertEqual(
                sorted(ep for ids in rows.values() for ep in ids), list(range(count))
            )
            self.assertEqual(len(rows["train"]), count * 4 // 5)
        for group in ("val", "test"):
            self.assertEqual(sum(len(rows[group]) for rows in manifest.values()), 24)

    def test_streaming_and_training_inputs_agree(self):
        rng = np.random.default_rng(405)
        for count in (1, 2):
            start = np.tile([5.0, -60.0, 60.0, 45.0, -5.0, 30.0], (count, 1))
            commands = start + np.cumsum(rng.normal(size=(20, count, 6)), axis=0)
            measurements = start + rng.normal(size=(20, count, 6))
            raw_rng = torch.random.get_rng_state()
            driver = _CausalActuator(measurements[0], tracking=True)
            self.assertTrue(torch.equal(raw_rng, torch.random.get_rng_state()))
            rows = []
            for i in range(count):
                side = 0 if count == 1 else i + 1
                x, _, _ = sequence(commands[:, i], measurements[:, i], side)
                # Perturb every later observed position. Features cannot change.
                changed = measurements[:, i].copy()
                changed[1:] += 555
                altered, _, _ = sequence(commands[:, i], changed, side)
                np.testing.assert_array_equal(x, altered)
                rows.append(x)
            features = torch.tensor(np.stack(rows), dtype=torch.float32)
            with torch.no_grad():
                learned = np.mean(
                    [net(features, None)[0].numpy() for net in driver.nets], axis=0
                )
            for t, a in enumerate(commands[:-1]):
                anchor = commands[t - 3] if t >= 3 else measurements[0]
                result = driver.predict(a)
                np.testing.assert_allclose(
                    result[:, :5], anchor[:, :5] + learned[:, t], atol=2e-5, rtol=0
                )

    def test_calibration_and_jaw_timing(self):
        for count, expected in enumerate(
            (
                [4.908299, -58.964821, 61.497457, 46.617640, -3.052868, 34.3],
                [
                    4.974705,
                    -58.986166,
                    61.355725,
                    46.519420,
                    -3.102001,
                    34.3,
                    8.018778,
                    -55.806180,
                    64.038912,
                    49.841914,
                    0.365346,
                    40.3,
                ],
            ),
            1,
        ):
            start = np.tile([5.0, -60.0, 60.0, 45.0, -5.0, 30.0], (count, 1))
            a = _CausalActuator(start, tracking=True)
            b = _CausalActuator(start, tracking=True)
            for k in range(1, 6):
                command = start + np.arange(6 * count).reshape(count, 6) * k / 4
                out = a.predict(command)
                if k == 1:
                    np.testing.assert_array_equal(out[:, 5], start[:, 5])
                    first = out.copy()
                    original = command.copy()
            np.testing.assert_allclose(out.ravel(), expected, atol=2e-5, rtol=0)
            np.testing.assert_array_equal(first, b.predict(original))

    def test_feedback_clock_limits_and_reset(self):
        for task in ("lift", "stack", "sort"):
            with self.subTest(task=task):
                env = replay.replay_env(task, None, "station_8490", wrist_fit=True)
                self.addCleanup(env.close)
                env.capture_images = False
                env.config.max_steps = 2
                obs, _ = env.reset(seed=42)
                action = np.concatenate(list(obs["state"].values()))
                d = env.drives["right"]
                before = d.limits.copy()
                pose = d.arm.qpos.copy()
                jaw = (d.joints[5].stiffness, d.joints[5].force_limit)
                with self.assertRaises(ValueError):
                    SimDriver(env, profile="unknown")
                driver = SimDriver(env, profile="tracking")
                with self.assertRaises(RuntimeError):
                    SimDriver(env, profile="tracking")
                np.testing.assert_array_equal(d.arm.qpos, pose)
                self.assertEqual(d.arm.solver_position_iterations, 16)
                self.assertEqual(jaw, (d.joints[5].stiffness, d.joints[5].force_limit))
                before[1, 0] -= 4.5
                before[3, 1] += 8
                np.testing.assert_allclose(d.limits, before)
                for invalid in (action[:-1], action * np.nan):
                    with self.assertRaises(ValueError):
                        driver.step(invalid)
                ticks = []
                command = action.copy()
                command[5::6] += 15
                obs, reward, done, timeout, info = driver.step(
                    command, observe_tick=lambda _, t, log=ticks: log.append(t)
                )
                self.assertEqual(ticks, list(range(1, 9)))
                self.assertEqual((reward, done, timeout), (0, False, False))
                np.testing.assert_allclose(
                    np.asarray(info["applied_action"])[5::6],
                    np.clip(
                        action[5::6],
                        [d.limits[5, 0] for d in driver.drives],
                        [d.limits[5, 1] for d in driver.drives],
                    ),
                    atol=1e-5,
                )
                for side, drive in env.drives.items():
                    np.testing.assert_array_equal(
                        obs["state"][side + "_arm"], drive.read()
                    )
                _, _, _, timeout, info = driver.step(command)
                self.assertTrue(timeout)
                self.assertEqual(info["physics_ticks"], 16)
                self.assertEqual(info["reason"], "timeout")
                env.reset(seed=42)
                self.assertEqual(env.drives["right"].arm.solver_position_iterations, 10)
                with self.assertRaises(RuntimeError):
                    driver.step(command)
                env.close()


class PairedReportTest(unittest.TestCase):
    def test_common_prefix_and_end_effector_units(self):
        from scripts.report_motor_tracking import measures

        truth = np.zeros((3, 12))
        actual = truth.copy()
        actual[0, 3] = -2
        actual[0, 11] = 9
        actual[2, 9] = 10
        distance = np.zeros((3, 2, 3))
        distance[1, 1] = [3, 4, 0]
        near = np.zeros((3, 2), dtype=bool)
        near[1, 1] = True
        held = np.zeros_like(near)
        held[0, 0] = True
        trace = {
            "measured": truth,
            "simulated": actual,
            "setpoint": actual,
            "tool_mm": distance,
            "reference_mm": np.zeros_like(distance),
            "near": near,
        }
        r = measures(trace, 2, held)
        self.assertAlmostEqual(r["arm_mae_deg"], 12 / 30)
        self.assertAlmostEqual(r["jaw_mae_pp"], 9 / 6)
        self.assertAlmostEqual(r["common_arm_mae_deg"], 2 / 20)
        self.assertEqual(r["near_rms_mm"], 5)
        self.assertEqual(r["wrist_shared_held_deg"], 2)
        self.assertEqual(r["drive_mae_deg"], 0)

    def test_episode_weights_and_bootstrap(self):
        from scripts.report_motor_tracking import PROFILES, TASKS, grouped, paired

        rows = []
        for episode, task in enumerate(TASKS):
            for j, profile in enumerate(PROFILES):
                base = episode + 1 - 0.5 * j
                rows.append(
                    {
                        "split": "test",
                        "task": task,
                        "episode": episode,
                        "profile": profile,
                        "frames": 2**episode,
                        "common_frames": 2**episode,
                        "near_samples": 1,
                        "shared_held_samples": 1,
                        "success": 1,
                        "arm_mae_deg": base,
                        "jaw_mae_pp": base,
                        "step_mae_deg": base,
                        "tool_rms_mm": base,
                        "near_rms_mm": base,
                    }
                )
        summary = list(grouped(rows, "test"))
        self.assertEqual([r["arm_mae_deg"] for r in summary[:2]], [2, 1.5])
        delta = next(paired(rows, "test"))
        self.assertEqual((delta["lower95"], delta["upper95"]), (-0.5, -0.5))
        self.assertEqual(delta["improved"], 3)
